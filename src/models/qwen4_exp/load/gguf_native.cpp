#include "models/qwen4_exp/load/gguf_native.h"

#include <algorithm>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_exp {
namespace {

using artifact::ArtifactError;
using artifact::GgufCatalog;
using artifact::Json;

[[noreturn]] void missing(const GgufCatalog& catalog, std::string_view key) {
    throw ArtifactError(catalog.entry().string() + ": GGUF metadata lacks " + std::string(key) +
                        "; use a complete, supported Qwen4Exp release");
}

std::uint64_t count(const GgufCatalog& catalog, std::string_view key) {
    const auto value = catalog.cardinal(key);
    if (!value || *value == 0) { missing(catalog, key); }
    return *value;
}

double real(const GgufCatalog& catalog, std::string_view key, double fallback) {
    const auto value = catalog.real(key);
    return value ? *value : fallback;
}

std::vector<std::uint64_t> integers(const GgufCatalog& catalog, std::string_view key) {
    const auto values = catalog.array(key);
    if (!values) { missing(catalog, key); }
    std::vector<std::uint64_t> out;
    out.reserve(values->size());
    for (const auto& value : *values) {
        const auto number = value.cardinal();
        if (!number) { missing(catalog, key); }
        out.push_back(*number);
    }
    return out;
}

std::vector<bool> flags(const GgufCatalog& catalog, std::string_view key) {
    const auto values = catalog.array(key);
    if (!values) { missing(catalog, key); }
    std::vector<bool> out;
    out.reserve(values->size());
    for (const auto& value : *values) {
        const auto flag = value.flag();
        if (!flag) { missing(catalog, key); }
        out.push_back(*flag);
    }
    return out;
}

std::vector<std::string> strings(const GgufCatalog& catalog, std::string_view key) {
    const auto values = catalog.array(key);
    if (!values) { missing(catalog, key); }
    std::vector<std::string> out;
    out.reserve(values->size());
    for (const auto& value : *values) {
        const auto text = value.text();
        if (!text) { missing(catalog, key); }
        out.emplace_back(*text);
    }
    return out;
}

} // namespace

artifact::Json native_qwen4exp_config(const GgufCatalog& catalog) {
    if (catalog.architecture() != "qwen4exp") {
        throw ArtifactError(catalog.entry().string() +
                            ": native Qwen4Exp config expects general.architecture=qwen4exp, got '" +
                            catalog.architecture() + "'");
    }
    constexpr std::string_view prefix = "qwen4exp.";
    const auto key = [&](std::string_view suffix) { return std::string(prefix) + std::string(suffix); };
    const auto layers = count(catalog, key("block_count"));
    const auto nextn = catalog.cardinal(key("nextn_predict_layers")).value_or(0);
    if (nextn >= layers) { missing(catalog, key("block_count")); }
    const auto stored_layers = layers - nextn;
    const auto head_dim = count(catalog, key("attention.key_length"));
    if (head_dim != count(catalog, key("attention.value_length"))) {
        throw ArtifactError(catalog.entry().string() + ": attention key/value head widths differ");
    }
    const auto heads = count(catalog, key("attention.head_count"));
    const auto kv_heads = count(catalog, key("attention.head_count_kv"));
    if (heads % kv_heads != 0) {
        throw ArtifactError(catalog.entry().string() + ": attention heads are not a multiple of KV heads");
    }
    const auto key_heads = count(catalog, key("ssm.group_count"));
    const auto value_heads = count(catalog, key("ssm.time_step_rank"));
    if (value_heads % key_heads != 0) {
        throw ArtifactError(catalog.entry().string() + ": GDN value heads are not a multiple of key heads");
    }
    const auto rope_sections = integers(catalog, key("rope.dimension_sections"));
    if (rope_sections.size() < 3) { missing(catalog, key("rope.dimension_sections")); }
    const auto compress = integers(catalog, key("attention.compress_ratios"));
    const auto ple_layers = integers(catalog, key("ple.layers"));
    const auto ngram_size = count(catalog, key("ple.ngram_size"));
    const auto ngram_heads = count(catalog, key("ple.heads_per_ngram"));
    if (ngram_size < 2) { missing(catalog, key("ple.ngram_size")); }

    Json types = Json::array();
    if (catalog.array(key("attention.recurrent_layers"))) {
        const auto recurrent = flags(catalog, key("attention.recurrent_layers"));
        if (recurrent.size() < stored_layers) { missing(catalog, key("attention.recurrent_layers")); }
        for (std::uint64_t layer = 0; layer < stored_layers; ++layer) {
            types.push_back(recurrent[layer] ? "linear_attention" : "full_attention");
        }
    } else {
        const auto interval = count(catalog, key("full_attention_interval"));
        for (std::uint64_t layer = 0; layer < stored_layers; ++layer) {
            types.push_back((layer + 1) % interval == 0 ? "full_attention" : "linear_attention");
        }
    }

    Json config{
        {"architectures", Json::array({"Qwen4ExpForCausalLM"})},
        {"model_type", "qwen4_exp_text"},
        {"hidden_size", count(catalog, key("embedding_length"))},
        {"vocab_size", strings(catalog, "tokenizer.ggml.tokens").size()},
        {"num_hidden_layers", stored_layers},
        {"max_position_embeddings", count(catalog, key("context_length"))},
        {"tie_word_embeddings", !catalog.holds("output.weight")},
        {"rms_norm_eps", real(catalog, key("attention.layer_norm_rms_epsilon"), 1e-6)},
        {"eos_token_id", count(catalog, key("ple.eos_token_id"))},
        {"layer_types", std::move(types)},
        {"num_attention_heads", heads},
        {"num_key_value_heads", kv_heads},
        {"head_dim", head_dim},
        {"rope_parameters", {
            {"rope_theta", real(catalog, key("rope.freq_base"), 10000000.0)},
            {"partial_rotary_factor", double(count(catalog, key("rope.dimension_count"))) / head_dim},
            {"mrope_section", Json::array({rope_sections[0], rope_sections[1], rope_sections[2]}),
        }}},
        {"indexer_n_heads", count(catalog, key("attention.indexer.head_count"))},
        {"indexer_head_dim", count(catalog, key("attention.indexer.key_length"))},
        {"indexer_compress_ratio", compress.empty() ? 0 : *std::ranges::max_element(compress)},
        {"indexer_budget", count(catalog, key("attention.indexer.top_k"))},
        {"linear_num_key_heads", key_heads},
        {"linear_key_head_dim", count(catalog, key("ssm.state_size"))},
        {"linear_num_value_heads", value_heads},
        {"linear_value_head_dim", count(catalog, key("ssm.state_size"))},
        {"linear_conv_kernel_dim", count(catalog, key("ssm.conv_kernel"))},
        {"num_experts", count(catalog, key("expert_count"))},
        {"num_experts_per_tok", count(catalog, key("expert_used_count"))},
        {"moe_intermediate_size", count(catalog, key("expert_feed_forward_length"))},
        {"shared_expert_intermediate_size", count(catalog, key("expert_shared_feed_forward_length"))},
        {"hc_count", count(catalog, key("hyper_connection.count"))},
        {"hc_lowrank", count(catalog, key("hyper_connection.low_rank"))},
        {"ple_layers", ple_layers},
        {"ple_embed_dim", count(catalog, key("embedding_length_per_layer_input")) *
                              (ngram_size - 1) * ngram_heads},
        {"ple_conv_kernel_size", count(catalog, key("ple.conv_kernel"))},
        {"ngram_size", ngram_size},
        {"heads_per_ngram", ngram_heads},
        {"ngram_vocab_size_base", 10000000},
        {"make_ngram_vocab_size_divisible_by", 512},
        {"ngram_seed", 1234},
    };
    if (config.at("indexer_compress_ratio").get<std::uint64_t>() == 0) {
        missing(catalog, key("attention.compress_ratios"));
    }
    return config;
}

std::vector<artifact::Reader::ResourceBytes>
native_qwen4exp_vision_frontend(const GgufCatalog& catalog) {
    if (catalog.architecture() != "clip") {
        throw ArtifactError(catalog.entry().string() +
                            ": native Qwen4Exp Vision resources expect general.architecture=clip");
    }
    const auto patch = count(catalog, "clip.vision.patch_size");
    const auto merge = count(catalog, "clip.vision.spatial_merge_size");
    const auto processor = [&](bool video) {
        Json value{{"do_resize", true}, {"do_rescale", true}, {"do_normalize", true},
                   {"do_convert_rgb", true}, {"resample", 3},
                   {"rescale_factor", 1.0 / 255.0},
                   {"image_mean", Json::array({0.5, 0.5, 0.5})},
                   {"image_std", Json::array({0.5, 0.5, 0.5})},
                   {"patch_size", patch}, {"temporal_patch_size", 2}, {"merge_size", merge},
                   {"size", {{"shortest_edge", video ? 4096 : 65536},
                             {"longest_edge", video ? 25165824 : 16777216}}}};
        if (video) {
            value["fps"] = 2.0;
            value["min_frames"] = 4;
            value["max_frames"] = 768;
        }
        return value.dump();
    };
    std::vector<artifact::Reader::ResourceBytes> out;
    for (const auto& [role, text] :
         {std::pair<std::string, std::string>{"preprocessor_config.json", processor(false)},
          {"video_preprocessor_config.json", processor(true)}}) {
        artifact::Bytes bytes(text.size());
        std::copy(text.begin(), text.end(), reinterpret_cast<char*>(bytes.data()));
        out.push_back(artifact::Reader::ResourceBytes{"vision", role, std::move(bytes)});
    }
    return out;
}

} // namespace ninfer::models::qwen4_exp
