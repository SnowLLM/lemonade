#include "lemon/backends/snowllm/snowllm_server.h"

#include "lemon/backend_manager.h"
#include "lemon/backends/llamacpp/llamacpp_server.h"
#include "lemon/backends/snowllm/snowllm.h"
#include "lemon/error_types.h"
#include "lemon/gguf_shard_utils.h"
#include "lemon/model_manager.h"
#include "lemon/parallel_requests.h"
#include "lemon/system_info.h"
#include "lemon/utils/custom_args.h"
#include "lemon/utils/path_utils.h"

#include <filesystem>
#include <stdexcept>
#include <string_view>

namespace lemon {
namespace backends {

namespace {

constexpr const char* kBackend = "rocm";

std::vector<std::string> launch_args(const std::string& custom, int requests) {
    auto args = utils::parse_custom_args(custom);
    for (const auto& arg : args) {
        // SnowLLM's argparse accepts unambiguous long-option prefixes.
        const auto flag = std::string_view(arg).substr(0, arg.find('='));
        if (flag.size() <= 2 || flag.substr(0, 2) != "--") continue;
        if (requests > 0 && std::string_view("--max-num-seqs").substr(0, flag.size()) == flag) {
            throw std::invalid_argument("parallel_requests sets --max-num-seqs. Remove it from snowllm_args");
        }
        for (std::string_view managed : {"--host", "--port", "--model", "--dir", "--served-model-name",
                                         "--max-model-len", "--max-ctx-len", "--api-key-file",
                                         "--enable-api-auth", "--no-enable-api-auth", "--managed-worker"}) {
            if (managed.substr(0, flag.size()) == flag) {
                throw std::invalid_argument("Argument '" + std::string(flag) + "' is managed by Lemonade");
            }
        }
    }
    if (requests > 0) {
        args.insert(args.end(), {"--max-num-seqs", std::to_string(requests)});
    }
    return args;
}

class SnowLLMOps : public BackendOps {
public:
#ifdef _WIN32
    std::string resolve_version(const std::string& backend, const std::string& installed) const override {
        const auto user_pin = BackendUtils::get_bin_config_value(snowllm::descriptor.recipe, backend);
        if (installed.empty() || (!user_pin.empty() && user_pin != "builtin" && user_pin != "latest")) {
            return installed;
        }
        const auto version = BackendUtils::get_backend_version(snowllm::descriptor.recipe, backend);
        const auto pin = parse_container_pin(version);
        return pin && installed == "v" + pin->tag ? version : installed;
    }
#endif

    std::string resolve_checkpoint_path(const ModelInfo& info,
                                        const CheckpointResolveContext& ctx) const override {
        return llamacpp::ops()->resolve_checkpoint_path(info, ctx);
    }

    std::string find_imported_checkpoint(const std::string& import_dir) const override {
        return llamacpp::ops()->find_imported_checkpoint(import_dir);
    }

    std::string validate_registration_checkpoint(const std::string& checkpoint) const override {
        return llamacpp::ops()->validate_registration_checkpoint(checkpoint);
    }

    std::string validate_checkpoint_file(const std::string& path) const override {
        return llamacpp::ops()->validate_checkpoint_file(path);
    }
};

#ifdef _WIN32
std::string windows_device() {
    const auto info = SystemInfoCache::get_system_info_with_cache();
    int available = 0;
    bool supported = false;
    for (const auto& gpu : info.at("devices").at("amd_gpu")) {
        if (!gpu.value("available", false)) continue;
        ++available;
        if (!SystemInfo::backend_supports_arch(snowllm::descriptor.recipe, kBackend, gpu.value("family", ""))) {
            continue;
        }
        const int index = gpu.value("hip_index", -1);
        if (index >= 0) return "rocm" + std::to_string(index);
        supported = true;
    }
    if (!supported) throw std::runtime_error("No supported AMD APU found for SnowLLM");
    if (available == 1) return "rocm0";
    throw std::runtime_error("Cannot identify the SnowLLM APU in HIP device order");
}
#endif

}  // namespace

InstallParams SnowLLMServer::get_install_params(const std::string& backend,
                                                const std::string& version) {
#ifdef _WIN32
    if (backend == kBackend) {
        const auto pin = parse_container_pin(version);
        const auto tag = pin ? "v" + pin->tag : version;
        const auto number = tag.rfind("v", 0) == 0 ? tag.substr(1) : tag;
        return {"SnowLLM/SnowLLM", "SnowLLM-" + number + "-windows-x64.7z", tag, "SnowLLM"};
    }
#else
    (void)version;
#endif
    throw std::runtime_error("snowllm:" + backend + " has no release download for this platform");
}

SnowLLMServer::SnowLLMServer(const std::string& log_level, ModelManager* model_manager,
                             BackendManager* backend_manager)
    : WrappedServer(snowllm::descriptor.recipe, log_level, model_manager, backend_manager) {}

void SnowLLMServer::load(const std::string& model_name, const ModelInfo& model_info,
                         const RecipeOptions& options, bool do_not_upgrade) {
    (void)do_not_upgrade;
    chat_context_capacity_ = 0;
    parallel_report_ = json::object();
    const int requests = parallel::requested(options.get_option(parallel::kOption));
    const auto args = launch_args(options.get_option("snowllm_args"), requests);

    backend_manager_->install_backend(snowllm::descriptor.recipe, kBackend);
    port_ = choose_port();

    const std::string checkpoint = model_info.resolved_path();
    const auto draft = model_info.resolved_path("draft");
    const bool mtp = utils::path_from_utf8(draft).filename().u8string().rfind("mtp-", 0) == 0;
    ServerCommand command;
    command.port = port_;
    const auto vision = model_info.resolved_path("mmproj");
    const auto chat_template = model_info.resolved_path("chat_template");
    const auto processor = model_info.resolved_path("preprocessor_config");
    const ProcessOutput output{log_level_ == "info" || is_debug(), true};
#ifdef _WIN32
    command.program = BackendUtils::get_backend_binary_path(*snowllm::spec(), kBackend);
    BackendUtils::apply_accelerator_device_env_vars(command.env, "SnowLLM", kBackend, windows_device());
    auto process = std::make_unique<NativeProcess>(output);
    // On Windows, SnowLLM and lemond share the host's loopback interface.
    command.args = {"-I", "-B", "-m", "snowllm.cli", checkpoint, "--host", "127.0.0.1", "--no-enable-api-auth"};
    if (!processor.empty()) {
        const auto dir = utils::path_from_utf8(processor).parent_path();
        command.args.insert(command.args.end(), {"--processor-dir", utils::path_to_utf8(dir)});
    }
#else
    auto process = std::make_unique<ContainerProcess>(
        output, snowllm::descriptor.recipe, kBackend, model_name, *snowllm::descriptor.container_for(kBackend),
        BackendUtils::get_backend_image(snowllm::descriptor.recipe, kBackend));
    // Bind to all interfaces inside the container so lemond can reach it from the host.
    command.args = {checkpoint, "--host", "0.0.0.0"};
    command.model_files = gguf_files(checkpoint);
    command.model_files.insert(command.model_files.end(),
                               {draft, model_info.resolved_path("draft_config"), vision, chat_template,
                                processor, model_info.resolved_path("video_preprocessor_config")});
#endif
    if (!draft.empty()) command.args.insert(command.args.end(), {mtp ? "--mtp-head" : "--dflash", draft});
    if (!vision.empty()) command.args.insert(command.args.end(), {"--vision-head", vision});
    if (!chat_template.empty()) command.args.insert(command.args.end(), {"--chat-template", chat_template});
    command.args.insert(command.args.end(), {"--port", std::to_string(port_), "--served-model-name", model_name});
    const auto public_name = model_manager_->get_public_model_name(model_name);
    if (public_name != model_name) {
        command.args.insert(command.args.end(), {"--served-model-name", public_name});
    }
    const int ctx_size = options.get_option("ctx_size");
    if (ctx_size > 0) {
        command.args.insert(command.args.end(), {"--max-model-len", std::to_string(ctx_size)});
    }
    command.args.insert(command.args.end(), args.begin(), args.end());
    start_server(std::move(process), command);
    const auto report = parallel::snowllm_report(read_context_metadata("/health"));
    if (requests > 0 && requests != report.requests) {
        stop_server();
        throw ConfigurationException("SnowLLM did not confirm the requested concurrency of " +
                                     std::to_string(requests));
    }
    chat_context_capacity_ = report.context_tokens;
    parallel_report_ = report.to_json();
}

json SnowLLMServer::chat_completion(const json& request) {
    return forward_request("/v1/chat/completions", request);
}

json SnowLLMServer::completion(const json& request) {
    return forward_request("/v1/completions", request);
}

json SnowLLMServer::responses(const json& request) {
    return forward_request("/v1/responses", request);
}

namespace snowllm {

std::unique_ptr<WrappedServer> create(const BackendContext& ctx) {
    return make_server<SnowLLMServer>(ctx);
}

const BackendSpec* spec() {
    return make_spec<SnowLLMServer>(descriptor);
}

const BackendOps* ops() {
    return single_ops<SnowLLMOps>();
}

}  // namespace snowllm
}  // namespace backends
}  // namespace lemon
