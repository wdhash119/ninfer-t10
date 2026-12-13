// Native Qwen4Exp config/frontend from a real release, with no HF checkpoint in sight.
#include "models/qwen4_exp/load/gguf_native.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen3_5/load/gguf_native.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "artifact/binder.h"
#include "artifact/reader.h"

#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

} // namespace

int main() {
    const char* path = std::getenv("NINFER_TEST_GGUF");
    if (path == nullptr || *path == '\0') {
        std::cout << "skip: NINFER_TEST_GGUF is not set\n";
        return 77;
    }
    try {
        using namespace ninfer;
        using namespace ninfer::artifact;
        Reader reader(path);
        require(reader.gguf() != nullptr, "the release is GGUF");

        const auto config_json = models::qwen4_exp::native_qwen4exp_config(*reader.gguf());
        const auto config = models::qwen4_exp::parse_text_config(config_json);
        require(config.hidden_size == 2048 && config.num_hidden_layers == 40,
                "Qwen4Exp's native geometry reaches the strict parser");
        require(config.vocab_size == 248320 && config.max_position_embeddings == 1048576,
                "the release supplies its vocabulary and context length");
        require(config.num_experts == 256 && config.num_experts_per_tok == 8 &&
                    config.moe_intermediate_size == 512 && config.shared_expert_intermediate_size == 512,
                "the MoE widths arrive from qwen4exp.expert_*");
        require(config.num_attention_heads == 16 && config.num_key_value_heads == 2 &&
                    config.head_dim == 256 && config.indexer_n_heads == 4 &&
                    config.indexer_head_dim == 128 && config.indexer_budget == 2048 &&
                    config.indexer_compress_ratio == 4,
                "attention and indexer widths arrive from metadata");
        require(config.linear_num_key_heads == 16 && config.linear_num_value_heads == 32 &&
                    config.linear_key_head_dim == 128 && config.linear_conv_kernel_dim == 4,
                "the GDN widths arrive from metadata");
        require(config.hc_count == 4 && config.hc_lowrank == 256 &&
                    config.ple_layers == std::vector<std::uint32_t>{1} &&
                    config.ple_embed_dim == 2048 && config.ple_conv_kernel_size == 4,
                "HC and PLE arrive without config.json");
        require(config.eos_token_id == 248044 && !config.tie_word_embeddings,
                "the PLE EOS and an explicit output head decide the head semantics");
        require(config.rope_theta == 10000000.0F && config.partial_rotary_factor == 0.25F &&
                    config.mrope_section == std::array<std::uint32_t, 3>{11, 11, 10},
                "the release's RoPE fields match its dimension sections");

        Directory semantics;
        semantics.components.emplace("text", Component{.config = config_json});
        reader.adopt_plan(LoadPlan{std::move(semantics), {}});
        reader.adopt_resource_bytes(models::qwen3_5::loading::native_qwen35_frontend(*reader.gguf()));

        Binder binder(reader);
        const auto tokenizer_json = binder.resource("text", "tokenizer.json");
        const auto tokenizer_config = binder.resource("text", "tokenizer_config.json");
        const auto generation = binder.resource("text", "generation_config.json");
        for (const auto handle : {tokenizer_json, tokenizer_config, generation}) {
            require(reader.in_memory(handle), "native resources are memory-backed");
            require(reader.verify_object(handle), "native resources carry valid checksums");
        }
        const auto text = [](const std::span<const std::byte> bytes) {
            return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        };
        models::qwen3_5::frontend::Tokenizer tokenizer(models::qwen3_5::frontend::TokenizerResources{
            text(binder.host_object(tokenizer_json)), text(binder.host_object(tokenizer_config)),
            text(binder.host_object(generation))});
        require(tokenizer.vocab_size() == 248320, "the GGML token list becomes the public vocabulary");
        require(tokenizer.default_stop_token_ids() == std::vector<int>{248046, 248044},
                "generation config keeps tokenizer EOS before PLE EOS");
        const auto encoded = tokenizer.encode("<|im_end|>");
        require(encoded == std::vector<int>{248046}, "the control token encodes to its GGML id");
        require(!tokenizer.encode("中文🙂").empty(), "Unicode text tokenizes without tokenizer.json on disk");

        std::cout << "qwen4exp native config/frontend checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
