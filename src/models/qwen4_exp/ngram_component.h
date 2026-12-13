#pragma once

#include "artifact/reader.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/ngram_profile.h"
#include "models/qwen4_exp/ngram_table.h"
#include "ninfer/ops/ngram_rows.h"

#include <filesystem>
#include <optional>
#include <string>

namespace ninfer::models::qwen4_exp {

struct NgramTableSource {
    NgramTableLayout layout;
    ops::NgramRowFormat format = ops::NgramRowFormat::Bf16;
    bool tiered                = false;
    ops::NgramRowFormat hot_format  = ops::NgramRowFormat::Q8_0;
    ops::NgramRowFormat cold_format = ops::NgramRowFormat::Iq4Nl;
    std::optional<NgramProfile> hot_profile;
    std::string table_format;
    std::string table_digest;
    std::string model_format;
    std::string model_digest;
};

[[nodiscard]] NgramTableSource ngram_table_source(const artifact::Reader& reader,
                                                  const std::filesystem::path& artifact,
                                                  const TextConfig& config,
                                                  const std::filesystem::path& table = {},
                                                  bool read_hot_profile = false,
                                                  std::string_view table_sha256 = {});

[[nodiscard]] bool is_ngram_table_artifact(const artifact::Reader& reader);

} // namespace ninfer::models::qwen4_exp
