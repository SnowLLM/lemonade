#pragma once

#include "lemon/backends/backend_descriptor.h"

namespace lemon {
namespace backends {
namespace snowllm {

inline const BackendDescriptor descriptor = {
    /*recipe*/          "snowllm",
    /*display_name*/    "SnowLLM",
#ifdef _WIN32
    /*binary*/          "python.exe",
#else
    /*binary*/          "",
#endif
    /*config_section*/  "",
    /*default_device*/  DEVICE_GPU,
    /*slot_policy*/     SlotPolicy::Standard,
    /*selectable_backend*/ false,
    /*uses_ctx_size*/   true,
    /*dynamic_models*/  false,
    /*options*/ {
        {"snowllm_args", "--snowllm-args", "", "ARGS",
         "Custom arguments to pass to SnowLLM", "SnowLLM Options"},
        {"parallel_requests", "--parallel-requests", 0, "SIZE",
         "Maximum concurrent requests sharing the KV cache (1-8, 0 keeps the SnowLLM default or custom setting)",
         "SnowLLM Options"},
    },
    /*support*/ {
        {"rocm", BackendTier::Guest, BackendFormat::Container, {"linux"},
         {{"amd_gpu", {"gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153"}}},
         "AMD Ryzen APUs (gfx1103, gfx1150, gfx1151, gfx1152, gfx1153)"},
        {"rocm", BackendTier::Guest, BackendFormat::Python, {"windows"},
         {{"amd_gpu", {"gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153"}}},
         "AMD Ryzen APUs (gfx1103, gfx1150, gfx1151, gfx1152, gfx1153)"},
    },
    /*about*/ {
        {"rocm", {"LLM inference with model-specific kernels for AMD Ryzen APUs.",
                  "SnowLLM", "SnowLLM", "Apache-2.0", "https://github.com/SnowLLM/SnowLLM"}},
    },
    /*supported_modes*/ {"chat"},
    /*required_checkpoints*/ {"main"},
    /*optional_checkpoints*/ {"mmproj", "draft", "draft_config", "chat_template", "preprocessor_config", "video_preprocessor_config"},
    /*default_capabilities*/ {},
    /*web_display_name*/ "SnowLLM",
    /*rocm_channels*/   {},
    /*exposes_prometheus_metrics*/ false,
    /*rocm_requires_cwsr_fix*/ false,
    /*version_policy*/  VersionPolicy::Exact,
    /*self_manages_downloads*/ false,
    /*takes_args*/      true,
    /*arg_variants*/    {},
    /*bin_variants*/    {},
    /*config_extra*/    nlohmann::json::object(),
    /*streams_model_from_storage*/ true,
    /*containers*/ {
#ifndef _WIN32
        {"rocm", {
            /*image*/   "ghcr.io/snowllm/snowllm",
            /*devices*/ {"/dev/dri", "/dev/kfd"},
            /*cap_add*/ {},
        }},
#endif
    },
};

}  // namespace snowllm
}  // namespace backends
}  // namespace lemon
