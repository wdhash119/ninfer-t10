#pragma once

#include "artifact/gguf_catalog.h"
#include "artifact/reader.h"
#include "artifact/schema.h"

namespace ninfer::models::qwen4_exp {

// Qwen4Exp's canonical text config, derived from its own metadata rather than an HF checkpoint.
[[nodiscard]] artifact::Json native_qwen4exp_config(const artifact::GgufCatalog& catalog);

// The two processor resources a self-contained Vision component needs. Pixel normalization and the
// registered resize/video budgets are explicit JSON, not implicit options in an HF checkpoint.
[[nodiscard]] std::vector<artifact::Reader::ResourceBytes>
native_qwen4exp_vision_frontend(const artifact::GgufCatalog& catalog);

} // namespace ninfer::models::qwen4_exp
