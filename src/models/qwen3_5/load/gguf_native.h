#pragma once

#include "artifact/gguf_catalog.h"
#include "artifact/reader.h"
#include "artifact/schema.h"

namespace ninfer::models::qwen3_5::loading {

// The canonical text config a Qwen3.5 release states in its own metadata, in the same schema as the
// checkpoint-normalization path. Missing fields that would change the model's mathematics are refusals,
// not guesses; a caller may still use --gguf-hf-dir to supply a nonstandard release's config.
[[nodiscard]] artifact::Json native_qwen35_config(const artifact::GgufCatalog& catalog);

// The four frontend resources, constructed from the release's tokenizer metadata and held by the Reader
// itself: tokenizer.json, tokenizer_config.json, chat_template.jinja and generation_config.json.
[[nodiscard]] std::vector<artifact::Reader::ResourceBytes>
native_qwen35_frontend(const artifact::GgufCatalog& catalog);

} // namespace ninfer::models::qwen3_5::loading
