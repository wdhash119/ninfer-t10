#pragma once

#include "models/qwen4_exp/load/gguf_native.h"

#include "artifact/reader.h"

namespace ninfer::models::qwen4_exp {

// The text component's parameters, expressed as row selections of the release's objects and computed
// objects for values whose storage convention differs. Optional nextn/PLE component tensors are accounted
// for but left to their own component plans.
[[nodiscard]] artifact::LoadPlan plan_qwen4exp_gguf(const artifact::Reader& reader);

// Give a Qwen4Exp GGUF its text semantics and native frontend. This is deliberately a separate entry
// from Qwen3.5's adopt_gguf_plan: qwen4exp uses its own model loader and executor.
void adopt_qwen4exp_gguf(artifact::Reader& reader, bool include_embedded_ngram = true);

// Component plans for an independent MTP GGUF and an Engram table GGUF. `text_config` is the canonical
// text component config, so rope/expert/hash constants are derived once, not copied from another file.
[[nodiscard]] artifact::LoadPlan plan_qwen4exp_mtp(const artifact::Reader& reader,
                                                   const artifact::Json& text_config);
[[nodiscard]] artifact::LoadPlan plan_qwen4exp_dflash2(const artifact::Reader& reader,
                                                       const artifact::Json& text_config);
[[nodiscard]] artifact::LoadPlan plan_qwen4exp_ngram(const artifact::Reader& reader,
                                                     const artifact::Json& text_config,
                                                     std::string_view table_sha256 = {},
                                                     bool full_sha256 = false);

// CLIP/mmproj as a Vision component, including its two temporal patch slices and the bf16 tower.
[[nodiscard]] artifact::LoadPlan plan_qwen4exp_vision(const artifact::Reader& reader);

} // namespace ninfer::models::qwen4_exp
