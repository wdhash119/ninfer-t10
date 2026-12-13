#include "models/qwen3_5/load/gguf_native.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5::loading {
namespace {

using artifact::ArtifactError;
using artifact::Bytes;
using artifact::GgufCatalog;
using artifact::Json;

[[noreturn]] void missing(const GgufCatalog& catalog, std::string_view key) {
    throw ArtifactError(catalog.entry().string() + ": GGUF metadata lacks " + std::string(key) +
                        "; supply the matching checkpoint with --gguf-hf-dir");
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

std::string text(const GgufCatalog& catalog, std::string_view key) {
    const auto value = catalog.text(key);
    if (!value) { missing(catalog, key); }
    return std::string(*value);
}

Bytes bytes_of(std::string_view text) {
    const auto raw = std::as_bytes(std::span(text));
    return Bytes(raw.begin(), raw.end());
}

std::string token_at(const std::vector<std::string>& tokens, std::uint64_t id) {
    return id < tokens.size() ? tokens[id] : std::string{};
}

} // namespace

artifact::Json native_qwen35_config(const GgufCatalog& catalog) {
    if (catalog.architecture() != "qwen35") {
        throw ArtifactError(catalog.entry().string() +
                            ": native Qwen3.5 config expects general.architecture=qwen35, got '" +
                            catalog.architecture() + "'");
    }
    constexpr std::string_view prefix = "qwen35.";
    const auto key = [&](std::string_view suffix) { return std::string(prefix) + std::string(suffix); };

    const auto layers = count(catalog, key("block_count"));
    const auto nextn = catalog.cardinal(key("nextn_predict_layers")).value_or(0);
    if (nextn >= layers) { missing(catalog, key("block_count")); }
    const auto stored_layers = layers - nextn;
    const auto heads = count(catalog, key("attention.head_count"));
    const auto kv_heads = count(catalog, key("attention.head_count_kv"));
    const auto head_dim = count(catalog, key("attention.key_length"));
    const auto value_dim = count(catalog, key("attention.value_length"));
    if (head_dim != value_dim || heads % kv_heads != 0) {
        throw ArtifactError(catalog.entry().string() + ": inconsistent attention head geometry");
    }
    const auto key_heads = count(catalog, key("ssm.group_count"));
    const auto value_heads = count(catalog, key("ssm.time_step_rank"));
    if (value_heads % key_heads != 0) {
        throw ArtifactError(catalog.entry().string() + ": GDN value heads are not a multiple of key heads");
    }

    Json config{
        {"architectures", Json::array()},
        {"model_type", ""},
        {"hidden_size", count(catalog, key("embedding_length"))},
        {"num_hidden_layers", stored_layers},
        {"max_position_embeddings", count(catalog, key("context_length"))},
        {"tie_word_embeddings", !catalog.holds("output.weight")},
        {"rms_norm_eps", real(catalog, key("attention.layer_norm_rms_epsilon"), 1e-6)},
        {"num_attention_heads", heads},
        {"num_key_value_heads", kv_heads},
        {"head_dim", head_dim},
        {"linear_num_key_heads", key_heads},
        {"linear_num_value_heads", value_heads},
        {"linear_key_head_dim", count(catalog, key("ssm.state_size"))},
        {"linear_value_head_dim", count(catalog, key("ssm.state_size"))},
        {"linear_conv_kernel_dim", count(catalog, key("ssm.conv_kernel"))},
    };
    const bool moe = catalog.cardinal(key("expert_count")).value_or(0) > 0;
    config["architectures"] = Json::array({moe ? "Qwen3_5MoeForCausalLM" : "Qwen3_5ForCausalLM"});
    config["model_type"] = moe ? "qwen3_5_moe_text" : "qwen3_5_text";
    if (moe) {
        config["num_experts"] = count(catalog, key("expert_count"));
        config["num_experts_per_tok"] = count(catalog, key("expert_used_count"));
        config["moe_intermediate_size"] = count(catalog, key("expert_feed_forward_length"));
        config["shared_expert_intermediate_size"] =
            count(catalog, key("expert_shared_feed_forward_length"));
    } else {
        config["intermediate_size"] = count(catalog, key("feed_forward_length"));
    }

    if (const auto declared = catalog.cardinal(key("vocab_size")); declared && *declared != 0) {
        config["vocab_size"] = *declared;
    } else {
        config["vocab_size"] = strings(catalog, "tokenizer.ggml.tokens").size();
    }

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
    config["layer_types"] = std::move(types);

    const auto sections = integers(catalog, key("rope.dimension_sections"));
    if (sections.size() < 3) { missing(catalog, key("rope.dimension_sections")); }
    config["rope_parameters"] = {
        {"rope_theta", real(catalog, key("rope.freq_base"), 10000000.0)},
        {"partial_rotary_factor", double(count(catalog, key("rope.dimension_count"))) / head_dim},
        {"mrope_section", Json::array({sections[0], sections[1], sections[2]}),
    }};
    return config;
}

std::vector<artifact::Reader::ResourceBytes>
native_qwen35_frontend(const GgufCatalog& catalog) {
    const auto tokens = strings(catalog, "tokenizer.ggml.tokens");
    if (tokens.empty()) { missing(catalog, "tokenizer.ggml.tokens"); }
    const auto merges = strings(catalog, "tokenizer.ggml.merges");
    std::vector<std::uint64_t> types;
    if (catalog.array("tokenizer.ggml.token_type")) {
        types = integers(catalog, "tokenizer.ggml.token_type");
        if (types.size() != tokens.size()) {
            throw ArtifactError(catalog.entry().string() +
                                ": tokenizer.ggml.token_type length differs from tokens");
        }
    } else {
        types.assign(tokens.size(), 1);
    }

    Json vocabulary = Json::object();
    Json added = Json::array();
    Json decoder = Json::object();
    for (std::size_t id = 0; id < tokens.size(); ++id) {
        vocabulary[tokens[id]] = id;
        const auto kind = types[id];
        if (kind != 3 && kind != 4 && kind != 5) { continue; }
        const bool special = kind != 4;
        const auto record = [&] {
            return Json{{"content", tokens[id]},
                        {"single_word", false},
                        {"lstrip", false},
                        {"rstrip", false},
                        {"normalized", false},
                        {"special", special}};
        };
        added.push_back([&] {
            auto item = record();
            item["id"] = id;
            return item;
        }());
        decoder[std::to_string(id)] = record();
    }

    Json tokenizer;
    if (const auto embedded = catalog.text("tokenizer.huggingface.json"); embedded && !embedded->empty()) {
        const auto parsed = artifact::parse_json(*embedded, "tokenizer.huggingface.json");
        tokenizer = std::move(parsed);
    } else {
        tokenizer = Json{{"model", {{"type", "BPE"},
                                   {"vocab", std::move(vocabulary)},
                                   {"merges", merges}}},
                         {"added_tokens", std::move(added)}};
    }

    const auto eos = catalog.cardinal("tokenizer.ggml.eos_token_id");
    if (!eos || *eos >= tokens.size()) { missing(catalog, "tokenizer.ggml.eos_token_id"); }
    const auto pad = catalog.cardinal("tokenizer.ggml.padding_token_id").value_or(*eos);
    if (pad >= tokens.size()) { missing(catalog, "tokenizer.ggml.padding_token_id"); }
    Json stop = Json::array();
    const auto ple_key = catalog.architecture() == "qwen4exp" ? "qwen4exp.ple.eos_token_id"
                                                               : "qwen35.ple.eos_token_id";
    const auto ple = catalog.cardinal(ple_key);
    if (ple) {
        // Qwen4: tokenizer.eos first, then the table/pad EOS -- the order generation_config uses.
        stop.push_back(*eos);
        if (pad != *eos) { stop.push_back(pad); }
        if (std::find(stop.begin(), stop.end(), *ple) == stop.end()) { stop.push_back(*ple); }
    } else {
        // The Qwen text fixture and its generation_config: pad first, then tokenizer.eos.
        stop.push_back(pad);
        if (*eos != pad) { stop.push_back(*eos); }
    }

    Json generation{{"do_sample", true},
                    {"temperature", real(catalog, "general.sampling.temp", 1.0)},
                    {"top_k", catalog.cardinal("general.sampling.top_k").value_or(20)},
                    {"top_p", real(catalog, "general.sampling.top_p", 0.95)},
                    {"bos_token_id", pad},
                    {"pad_token_id", pad},
                    {"eos_token_id", std::move(stop)}};
    Json tokenizer_config{{"add_bos_token", catalog.flag("tokenizer.ggml.add_bos_token").value_or(false)},
                          {"add_prefix_space", false},
                          {"bos_token", token_at(tokens, pad)},
                          {"eos_token", token_at(tokens, *eos)},
                          // NInfer's Qwen frontend requires the official pad token, not an exporter alias.
                          {"pad_token", "<|endoftext|>"},
                          {"added_tokens_decoder", std::move(decoder)}};

    const auto chat = text(catalog, "tokenizer.chat_template");
    if (chat.empty()) { missing(catalog, "tokenizer.chat_template"); }

    std::vector<artifact::Reader::ResourceBytes> resources;
    resources.reserve(4);
    resources.push_back({"text", "tokenizer.json", bytes_of(tokenizer.dump())});
    resources.push_back({"text", "tokenizer_config.json", bytes_of(tokenizer_config.dump())});
    resources.push_back({"text", "chat_template.jinja", bytes_of(chat)});
    resources.push_back({"text", "generation_config.json", bytes_of(generation.dump())});
    return resources;
}

} // namespace ninfer::models::qwen3_5::loading
