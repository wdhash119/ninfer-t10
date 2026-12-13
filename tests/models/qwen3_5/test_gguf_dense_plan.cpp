// The plan that makes a dense Qwen3.5 GGUF loadable: the components, logical parameters and Uses a
// converted artifact states and a release of ggml blocks does not.
//
// A GGUF says where bytes are. Everything the Engine asks for next -- which tensor (or which runs of
// which tensor) a logical parameter is, what activation multiplies it, what shape the model has -- is
// either absent or stated in a convention the model does not read. `plan_dense_gguf` supplies the
// first kind from the release plus the checkpoint config, and names the second kind instead of
// binding it wrongly. These checks hold it to both halves, and to the one property that makes the
// first half worth trusting:
//
//   A planned Binding must select the rows the model's parameter actually is. The exporter interleaves
//   query with gate inside `attn_q.weight`, and tiles `attn_qkv.weight`'s value rows by head in an
//   order the Engine un-permutes into groups. Those are the same bytes in a different order, so a
//   binding that covered one object straight through would read the right memory and compute the wrong
//   thing -- the kind of error no shape check can see. Every row of the fixture release carries its
//   own number, so a part list that named the wrong runs would be caught by the bytes it selected.
//
// Links ninfer_model_loading (which links ninfer_artifact and ninfer_core).

#include "artifact/binder.h"
#include "artifact/derived.h"
#include "artifact/fixture.h"
#include "artifact/gguf_fixture.h"
#include "artifact/reader.h"
#include "artifact/xxh3.h"
#include "models/load_options.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/load/gguf_plan.h"
#include "models/qwen3_5/load.h"
#include "text/unicode.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test::artifact_fixture;
using namespace ninfer::test::artifact_gguf;
using ninfer::models::qwen3_5::loading::adopt_gguf_plan;
using ninfer::models::qwen3_5::loading::gguf_sidecar_options;
using ninfer::models::qwen3_5::loading::plan_dense_gguf;

// A dense Qwen3.5 small enough to write in milliseconds, with every distinction the plan has to make
// present: GDN mixers and full attention in the same model, value heads that are a multiple of key
// heads (so the tiling is a real permutation), quantized projections, and BF16 controls.
constexpr std::uint64_t kHidden = 64, kVocab = 96, kLayers = 2, kIntermediate = 128;
constexpr std::uint64_t kHeads = 2, kKvHeads = 1, kHeadDim = 16;
constexpr std::uint64_t kKeyHeads = 2, kValueHeads = 4, kGdnHeadDim = 8, kTaps = 4;
constexpr std::uint64_t kInterval = 2; // the last block of each pair runs full attention
constexpr std::uint32_t kFixtureVocabTokens = 55, kFixtureFirstSpecial = 55, kFixtureTokenCount = 60;
constexpr std::uint32_t kNativeTokenCount = 261, kNativeVocabulary = 320;
constexpr std::uint64_t kQueryRows = kHeads * kHeadDim;
constexpr std::uint64_t kKvRows    = kKvHeads * kHeadDim;
constexpr std::uint64_t kKeyDim    = kKeyHeads * kGdnHeadDim;
constexpr std::uint64_t kValueDim  = kValueHeads * kGdnHeadDim;
constexpr std::uint64_t kQkvRows   = 2 * kKeyDim + kValueDim;

// A MoE release of the same shape family: two experts, so an expert whose rows are taken from the
// wrong base is a different expert's bytes while every total still adds up. A quantized projection is
// a whole number of 32-column blocks wide in both directions, which is what makes the shared expert's
// down projection 32 columns rather than a smaller width that no block format could store.
constexpr std::uint64_t kExperts = 2, kExpertIntermediate = 32, kSharedIntermediate = 32;

// A ggml block of 32 columns per 17 bytes, which is what makes a Q8_0 row's width a function of its
// width alone -- the plan's row arithmetic is in elements, and the checks turn elements back into the
// rows a reader can identify.
constexpr std::uint64_t q8_row_bytes(std::uint64_t columns) noexcept {
    return columns / 32 * 17;
}

// What a stored tensor's bytes mean to the checks. A row marker is enough for a projection -- those
// checks ask which rows a Binding selected -- but not for a computed object, which is defined by its
// values: two norms of the same width holding the same bytes would let a plan bind them swapped and
// still add up. So the tensors a computed object is built from hold numbers instead.
enum Values : std::uint32_t {
    kRows   = 0, // every byte of a row is the row's number
    kWords  = 1, // F32 word i is float(i + the tensor's ordinal), which is also `1 + w` for a norm
    kNegExp = 2, // F32 word i is -exp(-(i + 1)), a real `ssm_a` whose logarithm the model reads
};

struct Matrix {
    const char* name;
    std::uint32_t type;
    std::uint64_t rows, columns, row_bytes;
    Values values = kRows;
    // Where the writer places it, for a tensor whose own length says nothing about where it can go --
    // a table of no rows would otherwise begin at the data section's first byte, which is another
    // tensor's.
    std::optional<std::uint64_t> data_offset;
};

// The stored matrix behind a parameter: `columns` in the exporter's convention (the model's input
// width, or its output width for a down projection), and the row count that convention implies.
constexpr Matrix kRelease[] = {
    {"token_embd.weight", kQ8_0, kVocab, kHidden, q8_row_bytes(kHidden)},
    {"blk.0.attn_qkv.weight", kQ8_0, kQkvRows, kHidden, q8_row_bytes(kHidden)},
    {"blk.0.attn_gate.weight", kQ8_0, kValueDim, kHidden, q8_row_bytes(kHidden)},
    {"blk.0.ssm_alpha.weight", kBF16, kValueHeads, kHidden, kHidden * 2},
    {"blk.0.ssm_beta.weight", kBF16, kValueHeads, kHidden, kHidden * 2},
    {"blk.0.ssm_dt.bias", kF32, kValueHeads, 1, kValueHeads * 4},
    {"blk.0.ssm_a", kF32, kValueHeads, 1, kValueHeads * 4, kNegExp},
    {"blk.0.ssm_conv1d.weight", kF32, kQkvRows, kTaps, kTaps * 4, kWords},
    {"blk.0.ssm_norm.weight", kF32, kGdnHeadDim, 1, kGdnHeadDim * 4, kWords},
    {"blk.0.ssm_out.weight", kQ8_0, kHidden, kValueDim, q8_row_bytes(kValueDim)},
    {"blk.0.attn_norm.weight", kF32, kHidden, 1, kHidden * 4, kWords},
    {"blk.0.post_attention_norm.weight", kF32, kHidden, 1, kHidden * 4, kWords},
    {"blk.0.ffn_gate.weight", kQ8_0, kIntermediate, kHidden, q8_row_bytes(kHidden)},
    {"blk.0.ffn_up.weight", kQ8_0, kIntermediate, kHidden, q8_row_bytes(kHidden)},
    {"blk.0.ffn_down.weight", kQ8_0, kHidden, kIntermediate, q8_row_bytes(kIntermediate)},
    {"blk.1.attn_q.weight", kQ8_0, 2 * kQueryRows, kHidden, q8_row_bytes(kHidden)},
    {"blk.1.attn_k.weight", kQ8_0, kKvRows, kHidden, q8_row_bytes(kHidden)},
    {"blk.1.attn_v.weight", kQ8_0, kKvRows, kHidden, q8_row_bytes(kHidden)},
    {"blk.1.attn_output.weight", kQ8_0, kHidden, kQueryRows, q8_row_bytes(kQueryRows)},
    {"blk.1.attn_q_norm.weight", kF32, kHeadDim, 1, kHeadDim * 4, kWords},
    {"blk.1.attn_k_norm.weight", kF32, kHeadDim, 1, kHeadDim * 4, kWords},
    {"blk.1.attn_norm.weight", kF32, kHidden, 1, kHidden * 4, kWords},
    {"blk.1.post_attention_norm.weight", kF32, kHidden, 1, kHidden * 4, kWords},
    {"blk.1.ffn_gate.weight", kQ8_0, kIntermediate, kHidden, q8_row_bytes(kHidden)},
    {"blk.1.ffn_up.weight", kQ8_0, kIntermediate, kHidden, q8_row_bytes(kHidden)},
    {"blk.1.ffn_down.weight", kQ8_0, kHidden, kIntermediate, q8_row_bytes(kIntermediate)},
    {"output_norm.weight", kF32, kHidden, 1, kHidden * 4, kWords},
};

// Each stored row filled with its own number: a range of bytes decodes back to the rows it covers,
// which is the whole point of the row-run checks below. (`% 251` so a row's number survives as a
// distinct byte for every row this fixture writes.)
std::vector<std::byte> identified_rows(std::uint64_t rows, std::uint64_t row_bytes) {
    std::vector<std::byte> bytes(static_cast<std::size_t>(rows * row_bytes));
    for (std::uint64_t row = 0; row < rows; ++row) {
        std::fill_n(bytes.begin() + std::ptrdiff_t(row * row_bytes), row_bytes,
                    std::byte(std::uint8_t(row % 251u)));
    }
    return bytes;
}

// Where a tensor sits in `kRelease`, which is the salt its words carry: two tensors of the same width
// then hold different values, so a computed object built from the wrong one -- the two block norms,
// or the query and key QK norms, which are the pairs that would otherwise be interchangeable -- fails
// on bytes rather than on a count that still adds up.
std::uint64_t ordinal_of(std::string_view name) {
    for (std::size_t index = 0; index < std::size(kRelease); ++index) {
        if (name == kRelease[index].name) { return index; }
    }
    throw std::runtime_error("the fixture holds no tensor named " + std::string(name));
}

// Words, each holding its own identity as a float: exact in BF16 for every width this fixture uses,
// so a computed word can be compared with the value it is supposed to be and not with the expression
// the transformation happened to use.
std::vector<std::byte> identified_words(std::uint64_t words, Values kind, std::uint64_t ordinal) {
    std::vector<std::byte> bytes(static_cast<std::size_t>(words * 4));
    for (std::uint64_t word = 0; word < words; ++word) {
        // A norm stores `1 + w`, and a value that is its own index plus a salt is one. A release
        // stores `-exp(A_log)`, which is negative for every word -- a positive one and `log(-x)` has
        // no answer, which is how the fixture keeps the A_log check honest.
        const float value =
            kind == kNegExp ? -std::exp(-float(word + 1)) : float(word + ordinal);
        std::memcpy(bytes.data() + std::ptrdiff_t(word * 4), &value, 4);
    }
    return bytes;
}

void release_keys(Writer& writer, std::uint64_t interval = kInterval) {
    writer.key("general.architecture", Metadata::text("qwen35"));
    writer.key("general.name", Metadata::text("NInfer Dense Fixture"));
    writer.key("qwen35.block_count", Metadata::u32(std::uint32_t(kLayers)));
    writer.key("qwen35.embedding_length", Metadata::u32(std::uint32_t(kHidden)));
    writer.key("qwen35.feed_forward_length", Metadata::u32(std::uint32_t(kIntermediate)));
    writer.key("qwen35.attention.head_count", Metadata::u32(std::uint32_t(kHeads)));
    writer.key("qwen35.attention.head_count_kv", Metadata::u32(std::uint32_t(kKvHeads)));
    writer.key("qwen35.attention.key_length", Metadata::u32(std::uint32_t(kHeadDim)));
    writer.key("qwen35.attention.value_length", Metadata::u32(std::uint32_t(kHeadDim)));
    writer.key("qwen35.ssm.group_count", Metadata::u32(std::uint32_t(kKeyHeads)));
    writer.key("qwen35.ssm.time_step_rank", Metadata::u32(std::uint32_t(kValueHeads)));
    writer.key("qwen35.ssm.state_size", Metadata::u32(std::uint32_t(kGdnHeadDim)));
    writer.key("qwen35.ssm.inner_size", Metadata::u32(std::uint32_t(kValueDim)));
    writer.key("qwen35.ssm.conv_kernel", Metadata::u32(std::uint32_t(kTaps)));
    writer.key("qwen35.full_attention_interval", Metadata::u32(std::uint32_t(interval)));
    writer.key("qwen35.context_length", Metadata::u32(4096));
    writer.key("qwen35.vocab_size", Metadata::u32(std::uint32_t(kNativeVocabulary)));
    writer.key("qwen35.attention.layer_norm_rms_epsilon", Metadata::f32(1e-6F));
    writer.key("qwen35.rope.freq_base", Metadata::f32(1e9F));
    writer.key("qwen35.rope.dimension_count", Metadata::u32(std::uint32_t(kHeadDim)));
    writer.key("qwen35.rope.dimension_sections", Metadata::u32s({3, 3, 2, 0}));
    std::vector<std::string> tokens;
    for (std::uint32_t index = 0; index < kFixtureVocabTokens; ++index) {
        tokens.emplace_back(1, char(35 + index));
    }
    tokens.insert(tokens.end(), {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"});
    std::uint32_t next = 256;
    for (int value = 0; value <= 255; ++value) {
        const bool visible = (value >= 33 && value <= 126) || (value >= 161 && value <= 172) ||
                             (value >= 174 && value <= 255);
        const auto symbol = ninfer::text::unicode_internal::codepoint_to_utf8(
            static_cast<std::int32_t>(visible ? std::uint32_t(value) : next++));
        if (std::ranges::find(tokens, symbol) == tokens.end()) { tokens.push_back(symbol); }
    }
    writer.key("tokenizer.ggml.model", Metadata::text("gpt2"));
    writer.key("tokenizer.ggml.pre", Metadata::text("qwen35"));
    writer.key("tokenizer.ggml.tokens", Metadata::texts(tokens));
    std::vector<std::uint32_t> token_types(tokens.size(), 1);
    for (std::uint32_t id = kFixtureFirstSpecial; id < kFixtureFirstSpecial + 3; ++id) {
        token_types[id] = 3;
    }
    token_types[kFixtureFirstSpecial + 3] = token_types[kFixtureFirstSpecial + 4] = 4;
    writer.key("tokenizer.ggml.token_type", Metadata::u32s(token_types));
    writer.key("tokenizer.ggml.merges", Metadata::texts({}));
    writer.key("tokenizer.ggml.eos_token_id", Metadata::u32(kFixtureFirstSpecial + 2));
    writer.key("tokenizer.ggml.padding_token_id", Metadata::u32(kFixtureFirstSpecial));
    writer.key("tokenizer.ggml.add_bos_token", Metadata::flag(false));
    writer.key("tokenizer.chat_template",
               Metadata::text("{% for message in messages %}{{ message.content }}{% endfor %}"));
    writer.key("general.sampling.temp", Metadata::f32(1.0F));
    writer.key("general.sampling.top_k", Metadata::u32(20));
    writer.key("general.sampling.top_p", Metadata::f32(0.95F));
}

// The release, optionally missing tensors -- which is how the checks ask what happens when the file
// is not the kind of release the config describes -- and with a tensor's type and bytes-per-element
// replaced, which is how they ask what happens when a tensor is there but stored in another convention
// than the model reads it in.
struct Retype {
    const char* name;
    std::uint32_t type;
    std::uint64_t element_bytes; // per element, since an overridden tensor is read element by element
};

// The same release, written from a caller's own matrix list. A MoE release carries the mixers and the
// norms of this shape and a different FFN, so the plan has to be checked against a file that differs
// in exactly that way and in nothing else.
std::filesystem::path write_matrices(const Scratch& scratch, std::string_view name,
                                     const std::vector<Matrix>& matrices,
                                     const std::vector<std::string>& omit = {},
                                     const std::vector<Retype>& retype = {},
                                     std::uint64_t interval = kInterval) {
    Writer writer(scratch / name, 3);
    release_keys(writer, interval);
    for (std::size_t index = 0; index < matrices.size(); ++index) {
        const auto& matrix = matrices[index];
        if (std::ranges::find(omit, matrix.name) != omit.end()) { continue; }
        auto type       = matrix.type;
        auto row_bytes  = matrix.row_bytes;
        bool overridden = false;
        for (const auto& override_type : retype) {
            if (std::string_view(matrix.name) != override_type.name) { continue; }
            type       = override_type.type;
            row_bytes  = override_type.element_bytes;
            overridden = true;
        }
        // A tensor's size is part of what it is: the writer takes the byte count from the type and the
        // shape, and the Reader refuses a tensor whose bytes disagree with both -- which is how a
        // retyped fixture tensor is caught here rather than as a plan that misreads it. So an override
        // states the bytes per element and the fill follows it, one element per marker row.
        const std::uint64_t elements = matrix.rows * std::max<std::uint64_t>(matrix.columns, 1);
        writer.tensor(ninfer::test::artifact_gguf::Tensor{
            .name  = matrix.name,
            .type  = type,
            .shape = matrix.columns == 1 ? Dims{matrix.rows} : Dims{matrix.rows, matrix.columns},
            .rows  = (matrix.values == kRows || overridden)
                         ? identified_rows(overridden ? elements : matrix.rows, row_bytes)
                         : identified_words(elements, matrix.values, index),
            .data_offset = matrix.data_offset,
        });
    }
    writer.write();
    return writer.path();
}

// The release every other check reads, from the dense matrix list.
std::filesystem::path write_release(const Scratch& scratch, std::string_view name,
                                    const std::vector<std::string>& omit = {},
                                    const std::vector<Retype>& retype = {},
                                    std::uint64_t interval = kInterval) {
    return write_matrices(scratch, name, {std::begin(kRelease), std::end(kRelease)}, omit, retype,
                          interval);
}

// The dense release with its FFN replaced by the MoE block a release of this shape carries: a bank per
// projection with each expert's rows contiguous, the router and the shared expert's score, and the
// shared expert itself. Every bank row holds its own row number, so a plan that takes expert 1's rows
// from expert 0's base binds bytes the check can name.
std::vector<Matrix> moe_matrices() {
    std::vector<Matrix> matrices;
    for (const auto& matrix : kRelease) {
        if (std::string_view{matrix.name}.find(".ffn_") != std::string_view::npos) { continue; }
        matrices.push_back(matrix);
    }
    matrices.insert(matrices.end(), {
        {"blk.0.ffn_gate_inp.weight", kBF16, kExperts, kHidden, kHidden * 2},
        {"blk.0.ffn_gate_inp_shexp.weight", kBF16, 1, kHidden, kHidden * 2},
        {"blk.0.ffn_gate_shexp.weight", kQ8_0, kSharedIntermediate, kHidden,
         q8_row_bytes(kHidden)},
        {"blk.0.ffn_up_shexp.weight", kQ8_0, kSharedIntermediate, kHidden, q8_row_bytes(kHidden)},
        {"blk.0.ffn_down_shexp.weight", kQ8_0, kHidden, kSharedIntermediate,
         q8_row_bytes(kSharedIntermediate)},
        {"blk.0.ffn_gate_exps.weight", kQ8_0, kExperts * kExpertIntermediate, kHidden,
         q8_row_bytes(kHidden)},
        {"blk.0.ffn_up_exps.weight", kQ8_0, kExperts * kExpertIntermediate, kHidden,
         q8_row_bytes(kHidden)},
        {"blk.0.ffn_down_exps.weight", kQ8_0, kExperts * kHidden, kExpertIntermediate,
         q8_row_bytes(kExpertIntermediate)},
        {"blk.1.ffn_gate_inp.weight", kBF16, kExperts, kHidden, kHidden * 2},
        {"blk.1.ffn_gate_inp_shexp.weight", kBF16, 1, kHidden, kHidden * 2},
        {"blk.1.ffn_gate_shexp.weight", kQ8_0, kSharedIntermediate, kHidden,
         q8_row_bytes(kHidden)},
        {"blk.1.ffn_up_shexp.weight", kQ8_0, kSharedIntermediate, kHidden, q8_row_bytes(kHidden)},
        {"blk.1.ffn_down_shexp.weight", kQ8_0, kHidden, kSharedIntermediate,
         q8_row_bytes(kSharedIntermediate)},
        {"blk.1.ffn_gate_exps.weight", kQ8_0, kExperts * kExpertIntermediate, kHidden,
         q8_row_bytes(kHidden)},
        {"blk.1.ffn_up_exps.weight", kQ8_0, kExperts * kExpertIntermediate, kHidden,
         q8_row_bytes(kHidden)},
        {"blk.1.ffn_down_exps.weight", kQ8_0, kExperts * kHidden, kExpertIntermediate,
         q8_row_bytes(kExpertIntermediate)},
    });
    return matrices;
}

// What the checkpoint says, in the field names its own `config.json` uses. Every knob a check bends
// is a field, so the refusal cases are configurations a user could really hand over.
struct Checkpoint {
    std::uint64_t hidden = kHidden, vocabulary = kVocab, value_heads = kValueHeads;
    bool  typed = true, tied = true, moe = false;
    std::string layer_zero = "linear_attention", layer_one = "full_attention";
};

std::string dense_config(const Checkpoint& checkpoint) {
    const auto& shape = checkpoint;
    // An older checkpoint states no pattern at all, and the release's own interval has to carry it --
    // the case the plan reads metadata for. The field is added or absent, never emptied.
    const std::string layers =
        shape.typed ? R"(,
      "layer_types": [")" + shape.layer_zero + R"(",")" + shape.layer_one + R"("])"
                    : std::string{};
    // A MoE checkpoint names another architecture and states its FFN widths differently: the loader's
    // config parser refuses a MoE config that carries a Dense `intermediate_size` at all, so the field
    // is replaced rather than accompanied -- and `num_experts_per_tok` is one, because this fixture is
    // about which rows each expert binds, not about how many of them a token takes.
    const std::string identity =
        shape.moe ? R"("architectures": ["Qwen3_5MoeForCausalLM"],
      "model_type": "qwen3_5_moe_text",)"
                  : R"("architectures": ["Qwen3_5ForCausalLM"],
      "model_type": "qwen3_5_text",)";
    const std::string ffn =
        shape.moe ? R"(
      "num_experts": )" + std::to_string(kExperts) + R"(,
      "num_experts_per_tok": 1,
      "moe_intermediate_size": )" + std::to_string(kExpertIntermediate) + R"(,
      "shared_expert_intermediate_size": )" + std::to_string(kSharedIntermediate)
                  : R"(
      "intermediate_size": )" + std::to_string(kIntermediate);
    return "{" + identity + R"(
      "hidden_size": )" + std::to_string(shape.hidden) + R"(,
      "vocab_size": )" + std::to_string(shape.vocabulary) + R"(,
      "num_hidden_layers": )" + std::to_string(kLayers) + "," + ffn + R"(,
      "num_attention_heads": )" + std::to_string(kHeads) + R"(,
      "num_key_value_heads": )" + std::to_string(kKvHeads) + R"(,
      "head_dim": )" + std::to_string(kHeadDim) + R"(,
      "linear_num_key_heads": )" + std::to_string(kKeyHeads) + R"(,
      "linear_num_value_heads": )" + std::to_string(shape.value_heads) + R"(,
      "linear_key_head_dim": )" + std::to_string(kGdnHeadDim) + R"(,
      "linear_value_head_dim": )" + std::to_string(kGdnHeadDim) + R"(,
      "linear_conv_kernel_dim": )" + std::to_string(kTaps) + R"(,
      "tie_word_embeddings": )" + std::string(shape.tied ? "true" : "false") + R"(,
      "rms_norm_eps": 1e-6,
      "max_position_embeddings": 4096,
      "rope_parameters": {
        "rope_theta": 1000000000.0,
        "partial_rotary_factor": 1.0,
        "mrope_section": [3, 3, 2]
      })" + layers + R"(
    })";
}

// The exporter's conventions, restated independently of the plan so the two can disagree.
std::vector<std::pair<std::uint64_t, std::uint64_t>> query_head_rows() {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> rows;
    for (std::uint64_t head = 0; head < kHeads; ++head) {
        rows.emplace_back(head * 2 * kHeadDim, kHeadDim);
    }
    return rows;
}
std::vector<std::pair<std::uint64_t, std::uint64_t>> gate_head_rows() {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> rows;
    for (std::uint64_t head = 0; head < kHeads; ++head) {
        rows.emplace_back(head * 2 * kHeadDim + kHeadDim, kHeadDim);
    }
    return rows;
}
// Value head `head` sits at stored position `(head % per_key) * key_heads + head / per_key`, which is
// the interleaving the llama.cpp exporter writes and the grouped order NInfer's GDN reads undoes.
std::vector<std::pair<std::uint64_t, std::uint64_t>> grouped_value_rows(std::uint64_t first) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> rows;
    const std::uint64_t per_key = kValueHeads / kKeyHeads;
    for (std::uint64_t head = 0; head < kValueHeads; ++head) {
        rows.emplace_back(first + ((head % per_key) * kKeyHeads + head / per_key) * kGdnHeadDim,
                          kGdnHeadDim);
    }
    return rows;
}

struct Bound {
    const char* parameter;
    const char* tensor;
    std::uint64_t columns; // the model's input width, which is also the fixture's row width
    std::uint64_t row_bytes;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> rows; // in the order the parameter reads
    bool whole_object;
};

// A planned Binding, checked against the file: the parts name runs of the tensor named, each part
// begins and ends on a row, and the rows they select are the ones listed -- read back out of the
// object's own bytes, where each row says which row it is.
void check_binding(const Reader& reader, const Bound& want, const char* because) {
    const auto& directory = reader.directory();
    const auto found      = directory.bindings.find(want.parameter);
    require(found != directory.bindings.end(), want.parameter);
    const auto& binding = found->second;

    std::uint64_t covered = 0;
    for (const auto& row_run : want.rows) { covered += row_run.second; }
    require(binding.elements == covered * want.columns, because);

    require(binding.whole_object == want.whole_object, because);
    require(binding.parts.size() == (want.whole_object ? std::size_t(1) : want.rows.size()),
            because);

    const auto handle = reader.find(want.tensor);
    const auto& object = directory.tensor(handle);
    const std::vector<std::byte> whole = reader.read_object(handle);
    require(whole.size() == object.bytes, because);

    // The parts in the order the Binding lists them, decoded back to rows.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> selected;
    for (const auto& part : binding.parts) {
        require(part.object == handle, because);
        require(part.begin % want.columns == 0 && part.end % want.columns == 0,
                "a planned Binding's parts begin and end on rows");
        for (auto row = part.begin / want.columns; row < part.end / want.columns; ++row) {
            selected.emplace_back(row, 1);
        }
    }
    // Compare the rows the plan selected with the rows the parameter is. `selected` is the parameter's
    // own order, so a permutation in the wrong direction is a failure even when the coverage is right.
    std::vector<std::uint64_t> want_rows;
    for (const auto [begin, count] : want.rows) {
        for (std::uint64_t row = begin; row < begin + count; ++row) { want_rows.push_back(row); }
    }
    require(selected.size() == want_rows.size(), because);
    for (std::size_t index = 0; index < want_rows.size(); ++index) {
        require(selected[index].first == want_rows[index], because);
        // ...and the bytes at that part really are that row's, which is what makes the check about
        // the file rather than about the plan's own bookkeeping.
        const auto row_begin = std::ptrdiff_t(selected[index].first * want.row_bytes);
        const auto row_end   = row_begin + std::ptrdiff_t(want.row_bytes);
        const auto marker    = std::byte(std::uint8_t(want_rows[index] % 251u));
        require(std::all_of(whole.begin() + row_begin, whole.begin() + row_end,
                            [&](std::byte byte) { return byte == marker; }),
                "a planned Binding selects the rows it names, byte for byte");
    }
}

bool named(const std::vector<std::string>& notes, std::string_view tensor, std::string_view phrase) {
    return std::any_of(notes.begin(), notes.end(), [&](const std::string& note) {
        return note.find(tensor) == 0 && note.find(phrase) != std::string::npos;
    });
}

// The nearest BF16 to a float, which is what a stored BF16 word is. Stated here rather than borrowed so
// a check compares a planned word with the value the model reads, not with the expression the artifact
// layer happened to use to get there.
float as_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u); // round to nearest, ties to even
    const std::uint32_t kept = bits & 0xffff0000u;
    float rounded = 0.0f;
    std::memcpy(&rounded, &kept, sizeof(rounded));
    return rounded;
}

float bf16_at(std::span<const std::byte> bytes, std::size_t index) {
    const std::uint32_t bits = std::uint32_t(std::uint8_t(bytes[index * 2])) |
                               (std::uint32_t(std::uint8_t(bytes[index * 2 + 1])) << 8u);
    const std::uint32_t widened = bits << 16u;
    float value = 0.0f;
    std::memcpy(&value, &widened, sizeof(value));
    return value;
}

float f32_at(std::span<const std::byte> bytes, std::size_t index) {
    float value = 0.0f;
    std::memcpy(&value, bytes.data() + std::ptrdiff_t(index * 4), sizeof(value));
    return value;
}

// The third word width an object of this layer carries: the INT32 indices of a gathered input. Read
// little-endian, because that is how the artifact layer wrote every word above.
std::int32_t i32_at(std::span<const std::byte> bytes, std::size_t index) {
    std::uint32_t bits = 0;
    for (std::size_t byte = 0; byte < 4; ++byte) {
        bits |= static_cast<std::uint32_t>(bytes[index * 4 + byte]) << (byte * 8U);
    }
    return static_cast<std::int32_t>(bits);
}

void require_word(bool condition, std::uint64_t word, const char* because) {
    if (condition) { return; }
    throw std::runtime_error(std::string(because) + ", word " + std::to_string(word));
}

// The channel the release stores a grouped convolution channel at: the two key projections keep their
// places, and the value channels come back from the tiling the exporter wrote. The plan says the same
// thing for projections in its bindings; a computed object has no part list to inspect, so the channel
// order is restated here and compared against bytes.
std::uint64_t stored_channel(std::uint64_t channel) {
    if (channel < 2 * kKeyDim) { return channel; }
    const auto offset   = channel - 2 * kKeyDim;
    const auto head     = offset / kGdnHeadDim;
    const auto within   = offset % kGdnHeadDim;
    const auto per_key  = kValueHeads / kKeyHeads;
    const auto stored   = (head % per_key) * kKeyHeads + head / per_key;
    return 2 * kKeyDim + stored * kGdnHeadDim + within;
}

// A parameter whose object the plan computes. That the binding names one whole object, that the entry
// calls it computed, and that the object is in the format the model reads are shape; the words are the
// weight. Each is decoded from the bytes the entry produced, and the tensor it came from is checked to
// still be a file read: a computed object built from the wrong tensor of the same width would pass
// every shape check there is.
void check_computed(const Reader& reader, const Directory& plan, std::string_view parameter,
                    std::string_view tensor, std::uint64_t words, std::string_view format,
                    double tolerance, const std::function<float(std::uint64_t)>& want,
                    const char* because) {
    const auto found = plan.bindings.find(std::string(parameter));
    require(found != plan.bindings.end(), because);
    require(found->second.whole_object && found->second.parts.size() == 1,
            "a computed parameter is bound to one whole computed object");
    const auto handle = found->second.parts.front().object;
    require(reader.derived(handle), "the entry says the parameter's object is computed");
    const auto& object = reader.directory().tensor(handle);
    require(object.format == format, because);
    require(object.layout == "contiguous_le_v1", because);
    require(object.bytes == words * (format == "bf16" ? 2 : 4),
            "a computed object is as large as the shape the model reads, in the words the model reads");
    require(object.id.rfind(std::string(tensor) + "#", 0) == 0,
            "a computed object's id names the tensor it was computed from");
    require(!reader.derived(reader.find(tensor)),
            "and the tensor it was computed from stays a positional read of the release");

    const auto bytes = reader.read_object(handle);
    require(bytes.size() == object.bytes, because);
    for (std::uint64_t word = 0; word < words; ++word) {
        const float got = format == "bf16" ? bf16_at(bytes, word) : f32_at(bytes, word);
        require_word(std::abs(got - want(word)) <= tolerance, word, because);
    }
}

std::string throws(std::function<void()> run) {
    try {
        run();
    } catch (const std::exception& error) {
        return error.what();
    }
    return {};
}

// The plan a release and its checkpoint produce together, adopted by the Reader that opened the
// release: after this the entry looks, to everything downstream, like an artifact that stated its own
// semantics and stored the weights its parameters read.
struct Loaded {
    Scratch scratch;
    Reader reader;
    std::vector<std::string> deferred;
    explicit Loaded(std::string_view name, const std::vector<std::string>& omit = {},
                    const std::vector<Retype>& retype = {})
        : reader(write_release(scratch, name, omit, retype)) {}
};

// What the plan can say without computing a byte: the FFN, the attention projections, the GDN
// projections and controls, the table and the tied head. Each is a selection of rows the release
// already holds in the order the model wants them, or a selection with the tiling undone.
void binds_what_a_gguf_already_holds() {
    Loaded loaded("dense.gguf");
    const auto plan     = plan_dense_gguf(loaded.reader, dense_config({}));
    loaded.reader.adopt_plan(LoadPlan{plan.directory, plan.derived});
    const auto& reader = loaded.reader;

    require(reader.directory().components.contains("text"),
            "a plan supplies the component the model loads");
    require(reader.directory().components.at("text").config["num_hidden_layers"] == kLayers,
            "and its config states the block count, which the release's metadata cannot give the "
            "loader's parser");

    // The FFN and the table: parameters the release holds in one piece.
    check_binding(reader, {"text/layers/0/mlp/gate", "blk.0.ffn_gate.weight", kHidden,
                           q8_row_bytes(kHidden), {{0, kIntermediate}}, true},
                  "a gate projection is its tensor, whole");
    check_binding(reader, {"text/layers/0/mlp/down", "blk.0.ffn_down.weight", kIntermediate,
                           q8_row_bytes(kIntermediate), {{0, kHidden}}, true},
                  "a down projection is its tensor, whole");
    check_binding(reader, {"text/token_embedding", "token_embd.weight", kHidden,
                           q8_row_bytes(kHidden), {{0, kVocab}}, true},
                  "an embedding table is its tensor, whole");
    check_binding(reader, {"text/output_head", "token_embd.weight", kHidden, q8_row_bytes(kHidden),
                           {{0, kVocab}}, true},
                  "a tied head is the same coverage under the name the sampler reads");

    // Attention: `attn_q.weight` alternates query and gate per head, so neither parameter is the
    // tensor; each is the runs of it its heads occupy.
    check_binding(reader, {"text/layers/1/attention/query", "blk.1.attn_q.weight", kHidden,
                           q8_row_bytes(kHidden), query_head_rows(), false},
                  "query is one run of each head's rows in the interleaved matrix");
    check_binding(reader, {"text/layers/1/attention/gate", "blk.1.attn_q.weight", kHidden,
                           q8_row_bytes(kHidden), gate_head_rows(), false},
                  "gate is the other run of each head's rows");
    check_binding(reader, {"text/layers/1/attention/key", "blk.1.attn_k.weight", kHidden,
                           q8_row_bytes(kHidden), {{0, kKvRows}}, true},
                  "a key projection is its tensor, whole");
    check_binding(reader, {"text/layers/1/attention/output", "blk.1.attn_output.weight", kQueryRows,
                           q8_row_bytes(kQueryRows), {{0, kHidden}}, true},
                  "an output projection is its tensor, whole");

    // GDN: the same interleaving argument, over a matrix whose value rows are tiled by head. The
    // grouped order the Engine reads is a permutation of whole head runs, so it is expressible as a
    // part list -- and the permutation is not the identity, which is the point.
    check_binding(reader, {"text/layers/0/gdn/query", "blk.0.attn_qkv.weight", kHidden,
                           q8_row_bytes(kHidden), {{0, kKeyDim}}, false},
                  "a GDN query projection is the first key_dim rows of qkv");
    check_binding(reader, {"text/layers/0/gdn/key", "blk.0.attn_qkv.weight", kHidden,
                           q8_row_bytes(kHidden), {{kKeyDim, kKeyDim}}, false},
                  "and a key projection the second");
    check_binding(reader, {"text/layers/0/gdn/value", "blk.0.attn_qkv.weight", kHidden,
                           q8_row_bytes(kHidden), grouped_value_rows(2 * kKeyDim), false},
                  "a value projection is its value heads, gathered out of the tiled order");
    check_binding(reader, {"text/layers/0/gdn/z", "blk.0.attn_gate.weight", kHidden,
                           q8_row_bytes(kHidden), grouped_value_rows(0), false},
                  "and z is gathered the same way, because it is tiled the same way");
    check_binding(reader, {"text/layers/0/gdn/a_projection", "blk.0.ssm_alpha.weight", kHidden,
                           kHidden * 2, {{0, kValueHeads}}, true},
                  "a BF16 control projection is its tensor, whole");
    check_binding(reader, {"text/layers/0/gdn/output", "blk.0.ssm_out.weight", kHidden,
                           q8_row_bytes(kValueDim), {{0, kValueDim}}, true},
                  "an output projection is its tensor whole, even though its columns are tiled heads: "
                  "what moves is the activation's elements, declared by the Use, not the bytes");

    // What the plan declines, and says why. Each remaining one needs bytes the release does not contain
    // at all -- not a different arrangement of bytes it does, and not a value the entry can compute.
    const auto& deferred = plan.deferred;
    for (const std::string layer : {"0", "1"}) {
        for (const char* suffix : {"ffn_gate", "ffn_up", "ffn_down", "attn_qkv"}) {
            require(!named(deferred, "blk." + layer + '.' + suffix + ".weight", ":"),
                    "a projection the release holds directly is not deferred");
        }
    }
    // The weights whose values the release stores in another convention are bound too: the entry
    // computes them, so they are no longer the reason a GGUF would need a preprocessed copy. Which
    // values they compute to is the next check's business; here the claim is only that they are bound.
    for (const char* tensor : {"output_norm.weight", "blk.0.attn_norm.weight",
                               "blk.0.post_attention_norm.weight", "blk.0.ssm_a",
                               "blk.0.ssm_conv1d.weight", "blk.0.ssm_norm.weight",
                               "blk.1.attn_q_norm.weight", "blk.1.attn_k_norm.weight"}) {
        require(!named(deferred, tensor, ":"),
                "a weight the entry can compute from the release's own words is bound, not deferred");
    }
    require(!named(deferred, "blk.0.ssm_out.weight", ":"),
            "and the projection whose gather the release cannot state is still bound: its gather is "
            "computed, its bytes are not moved");
    require(!named(deferred, "blk.0.ssm_dt.bias", ":"),
            "an F32 control the model reads as F32 is bound, not deferred");
    require(!named(deferred, "blk.0.ssm_alpha.weight", ":"),
            "and a BF16 control the model reads as BF16 is bound");

    // The audit property: nothing in the release is passed over. A weight that no parameter reads is
    // a model that computed with a missing projection, so the plan either binds it or says where it
    // stands -- and a tensor named only in the audit tail would mean the plan missed a parameter.
    for (const auto& [name, tensor] : reader.gguf()->tensors()) {
        const bool bound = std::any_of(reader.directory().bindings.begin(),
                                       reader.directory().bindings.end(),
                                       [&](const auto& entry) {
                                           return std::any_of(entry.second.parts.begin(),
                                                              entry.second.parts.end(),
                                                              [&](const Part& part) {
                                                                  const auto& id =
                                                                      reader.directory()
                                                                          .tensor(part.object)
                                                                          .id;
                                                                  // Either the parameter names the
                                                                  // object, or it names one computed
                                                                  // from it -- which is the same weight,
                                                                  // reached by a value transformation
                                                                  // instead of by a row selection.
                                                                  return id == name ||
                                                                         id.rfind(name + "#", 0) == 0;
                                                              });
                                       });
        const bool reported =
            std::any_of(deferred.begin(), deferred.end(),
                        [&](const std::string& note) { return note.find(name + ":") == 0; });
        require(bound || reported,
                "every tensor of the release is bound by a parameter or named as deferred");
    }

    // The Uses the plan states, which is what decides the activation route. A ggml block's rows
    // dequantize for A8, exactly as the converter's GGUF recipes record; a BF16 control does not.
    Binder binder(reader);
    const auto expect_policy = [&](std::string_view parameter, std::string_view input,
                                   ActivationPolicy policy, const char* because) {
        const auto& use = binder.use(parameter, input);
        require(use.parameter == parameter && use.input == input, because);
        require(use.activation_policy && *use.activation_policy == policy, because);
    };
    expect_policy("text/layers/1/attention/query", "text/layers/1/mixer_input",
                  ActivationPolicy::AllowA8,
                  "a quantized projection's activation may take the A8 route");
    expect_policy("text/layers/0/mlp/down", "text/layers/0/mlp/product", ActivationPolicy::AllowA8,
                  "and so does a down projection, over the FFN's product");
    expect_policy("text/output_head", "text/final_hidden", ActivationPolicy::AllowA8,
                  "including the head, over the final hidden");
    expect_policy("text/layers/0/gdn/a_projection", "text/layers/0/mixer_input",
                  ActivationPolicy::A16Only,
                  "a BF16 control's activation may not: there is no A8 route for its rows");

    // The gap this plan exists to close: the logical parameters the loader asks for by name. A GGUF
    // entry alone has none, and `Binder::parameter` refused them; with a plan adopted they resolve to
    // the rows above. The name is the loader's -- `bind_gdn` asks for `gdn/query`, not a longer form a
    // plan generator might invent -- because a plan that renames a parameter binds nothing.
    const auto reference =
        binder.parameter("text/layers/0/gdn/query", Shape{kKeyDim, kHidden},
                         Residency::PinnedOrFiles);
    require(reference.name == "text/layers/0/gdn/query",
            "a logical parameter resolves against a planned Binding");
    require(reference.binding.elements == kKeyDim * kHidden, "at the shape the parameter declares");

    // The config the plan carries is the checkpoint's, and the model's parser accepts it: which is how
    // a plan is known to be speaking the loader's language rather than its own.
    models::LoadOptions options;
    const auto config = models::qwen3_5::parse_config(reader.directory(), options);
    require(!config.mtp && !config.vision.has_value(),
            "a dense text plan describes a text model, and nothing else");
}

// The other half of the plan: the weights a release stores in a form the model does not read. These
// are the tensors that used to be the argument for a preprocessed copy of a GGUF, and a plan supplies
// them at open instead. So the checks here are about values: a computed weight with the right shape and
// the wrong values is exactly the mistake a sidecar would then cache forever, and it is the kind a
// shape check cannot see.
void computes_what_a_release_stores_in_another_form() {
    Loaded loaded("computed.gguf");
    const auto plan = plan_dense_gguf(loaded.reader, dense_config({}));
    loaded.reader.adopt_plan(LoadPlan{plan.directory, plan.derived});
    const auto& reader = loaded.reader;

    // Two norms per block, the QK norms on each full-attention block, the convolution, A_log and the
    // GDN norm on each GDN block, the column gather that block's output projection needs, and the final
    // norm: two blocks with one of each mixer gives eleven.
    require(plan.derived.size() == 2 * kLayers + 2 + 3 + 1 + 1,
            "a plan states each weight it computes, and nothing else");

    const auto norm = [](std::string_view tensor) {
        const auto ordinal = ordinal_of(tensor);
        return [=](std::uint64_t word) { return as_bf16(float(word + ordinal) - 1.0f); };
    };
    check_computed(reader, plan.directory, "text/final_norm", "output_norm.weight", kHidden, "bf16",
                   0.0, norm("output_norm.weight"),
                   "the final norm is the centred w the model reads, as BF16 words");
    check_computed(reader, plan.directory, "text/layers/0/input_norm", "blk.0.attn_norm.weight",
                   kHidden, "bf16", 0.0, norm("blk.0.attn_norm.weight"),
                   "so is a block's input norm");
    check_computed(reader, plan.directory, "text/layers/0/post_attention_norm",
                   "blk.0.post_attention_norm.weight", kHidden, "bf16", 0.0,
                   norm("blk.0.post_attention_norm.weight"),
                   "and the norm after the mixer");
    check_computed(reader, plan.directory, "text/layers/1/input_norm", "blk.1.attn_norm.weight",
                   kHidden, "bf16", 0.0, norm("blk.1.attn_norm.weight"),
                   "on every block, not only the first");
    check_computed(reader, plan.directory, "text/layers/1/attention/query_norm",
                   "blk.1.attn_q_norm.weight", kHeadDim, "bf16", 0.0,
                   norm("blk.1.attn_q_norm.weight"),
                   "a per-head QK norm is centred too, at the width of an attention head");
    check_computed(reader, plan.directory, "text/layers/1/attention/key_norm",
                   "blk.1.attn_k_norm.weight", kHeadDim, "bf16", 0.0,
                   norm("blk.1.attn_k_norm.weight"),
                   "and the key norm is the other tensor, not the query norm's bytes at a new name");
    check_computed(reader, plan.directory, "text/layers/0/gdn/norm", "blk.0.ssm_norm.weight",
                   kGdnHeadDim, "bf16", 0.0, norm("blk.0.ssm_norm.weight"),
                   "and so is the GDN output norm, at the width of a value head");

    // A_log: the release stores `-exp(A_log)` and the model reads the logarithm of the negation. The
    // fixture's word i is -exp(-(i + 1)), so the value the model reads is the exact integer -(i + 1).
    // A plan that dropped the negation would produce a NaN; one that dropped the logarithm, a value
    // near -exp(-x); one that read another tensor, anything else.
    check_computed(reader, plan.directory, "text/layers/0/gdn/a_log", "blk.0.ssm_a", kValueHeads,
                   "fp32", 1e-5, [](std::uint64_t word) { return -float(word + 1); },
                   "A_log is log(-x) in F32, which is the value the recurrence reads");

    // The convolution: stored (channels, taps) in F32 with its value channels tiled by head, read as
    // (taps, channels) in BF16 with them grouped. Each stored word says which word it is, so a
    // transform that kept the tiling, untiled with the inverse permutation, or swapped the axes is
    // caught by the word that lands at (tap, channel).
    const auto conv_ordinal = ordinal_of("blk.0.ssm_conv1d.weight");
    check_computed(reader, plan.directory, "text/layers/0/gdn/convolution",
                   "blk.0.ssm_conv1d.weight", kTaps * kQkvRows, "bf16", 0.0,
                   [&](std::uint64_t index) {
                       const auto tap = index / kQkvRows, channel = index % kQkvRows;
                       return as_bf16(float(stored_channel(channel) * kTaps + tap + conv_ordinal));
                   },
                   "a convolution is transposed and its value channels regrouped, word for word");

    // The point of computing rather than converting: these are parameters the loader asks for by name,
    // and the Binder sends them down the routes it already has.
    Binder binder(reader);
    const auto norm_demand = binder.parameter("text/final_norm", Shape{kHidden}, Residency::Device);
    require(norm_demand.binding.whole_object && norm_demand.binding.parts.size() == 1,
            "a computed norm is a logical parameter like any other");
    require(reader.derived(norm_demand.binding.parts.front().object),
            "and the object it names belongs to the entry, which holds the bytes");

    // What that leaves deferred: nothing. The last thing a dense release stored that a plan could not
    // say with row runs was the gather over the output projection's input columns, and its numbers follow
    // from the head widths -- so the entry computes them and the matrix stays exactly as the exporter
    // wrote it, neither reordered nor requantised.
    require(plan.deferred.empty(), "a dense release now binds everything it holds");

    // The gather, read back through the Use that names it. `prepare.cpp` takes this role as INT32 words
    // and maps a piece of logical columns through it, so a wrong permutation is a wrong model with every
    // shape intact. The values are restated from the exporter's own rule -- stored column `c` multiplies
    // the grouped activation element its tiled head belongs to -- rather than taken from the code that
    // produced them, and they must invert the row gather the bindings above use or one of the two is
    // lying about the head order.
    const auto& use = reader.directory().uses.at({"text/layers/0/gdn/output",
                                                  "text/layers/0/gdn/gated_output"});
    const auto columns = use.auxiliaries.find("input_columns");
    require(columns != use.auxiliaries.end() && columns->second.whole_object &&
                columns->second.parts.size() == 1 && columns->second.elements == kValueDim,
            "the Use states its input gather as one whole object over the activation's elements");
    const auto gather = columns->second.parts.front().object;
    require(reader.derived(gather),
            "and the entry computed it, because the release holds no such array");
    const auto order = reader.read_object(gather);
    require(order.size() == kValueDim * 4, "one INT32 word per stored column");

    const auto per_key = kValueHeads / kKeyHeads;
    std::vector<std::int32_t> seen;
    for (std::uint64_t column = 0; column < kValueDim; ++column) {
        const auto head = column / kGdnHeadDim, lane = column % kGdnHeadDim;
        const auto grouped = (head % kKeyHeads) * per_key + head / kKeyHeads;
        require(i32_at(order, static_cast<std::size_t>(column)) ==
                    static_cast<std::int32_t>(grouped * kGdnHeadDim + lane),
                "stored column c multiplies the element its head belongs to in the grouped order the "
                "model reads");
        seen.push_back(i32_at(order, static_cast<std::size_t>(column)));
    }
    std::ranges::sort(seen);
    std::vector<std::int32_t> every(static_cast<std::size_t>(kValueDim));
    for (std::size_t element = 0; element < every.size(); ++element) {
        every[element] = static_cast<std::int32_t>(element);
    }
    require(seen == every,
            "and the gather is a permutation of the activation's elements, not a repetition of part of "
            "them -- which is what a head order restated as an identity would look like");
}

// The release on its own, with no `layer_types` to lean on: the interval the exporter recorded has to
// decide which blocks are attention, and the plan has to get the same answer the checkpoint would.
// The MoE half of the same claim. An expert's parameters are runs of a bank the release already
// holds, in the order the loader states for a bank matrix: ascending expert ids, `rows` rows per
// expert, expert after expert. Every bank row here carries its own row number, so an expert taken
// from the wrong base binds another expert's bytes -- which is a byte difference in this check and no
// difference at all in a shape check, because the bank's totals are the same either way.
void a_moe_release_binds_each_expert_to_its_rows() {
    Scratch scratch;
    Reader  reader(write_matrices(scratch, "moe.gguf", moe_matrices()));
    const auto plan = plan_dense_gguf(reader, dense_config(Checkpoint{.moe = true}));
    reader.adopt_plan(LoadPlan{plan.directory, plan.derived});
    require(plan.deferred.empty(),
            "an expert bank is a selection of rows, so a MoE release is a release this plan can read "
            "in place rather than one it needs converted");

    // The router, the shared expert's score and the shared expert: one object each.
    check_binding(reader, {"text/layers/0/moe/router", "blk.0.ffn_gate_inp.weight", kHidden,
                           kHidden * 2, {{0, kExperts}}, true},
                  "a router is its tensor, one row per expert");
    check_binding(reader, {"text/layers/0/moe/shared_score", "blk.0.ffn_gate_inp_shexp.weight",
                           kHidden, kHidden * 2, {{0, 1}}, true},
                  "and the shared expert's score is the one row of it the loader reads");
    check_binding(reader, {"text/layers/0/moe/shared/gate", "blk.0.ffn_gate_shexp.weight", kHidden,
                           q8_row_bytes(kHidden), {{0, kSharedIntermediate}}, true},
                  "a shared expert's gate is its tensor, whole");
    check_binding(reader, {"text/layers/0/moe/shared/down", "blk.0.ffn_down_shexp.weight",
                           kSharedIntermediate, q8_row_bytes(kSharedIntermediate), {{0, kHidden}},
                           true},
                  "and its down is the transposed convention: `hidden` rows of the intermediate width");

    // The banks. Each expert is one contiguous run of each bank -- which is what lets a per-expert
    // parameter be a Binding rather than a fused parent, and what `segments()` can answer with one
    // positional range when the expert lives off the device.
    for (std::uint64_t expert = 0; expert < kExperts; ++expert) {
        const std::string ep = "text/layers/0/moe/experts/" + std::to_string(expert) + "/";
        const std::string up = ep + "up";
        const std::string dn = ep + "down";
        check_binding(reader, {(ep + "gate").c_str(), "blk.0.ffn_gate_exps.weight", kHidden,
                               q8_row_bytes(kHidden),
                               {{expert * kExpertIntermediate, kExpertIntermediate}}, false},
                      "an expert's gate is its rows of the gate bank, and no one else's");
        check_binding(reader, {up.c_str(), "blk.0.ffn_up_exps.weight", kHidden,
                               q8_row_bytes(kHidden),
                               {{expert * kExpertIntermediate, kExpertIntermediate}}, false},
                      "its up is the same rows of the up bank, a different object");
        check_binding(reader, {dn.c_str(), "blk.0.ffn_down_exps.weight", kExpertIntermediate,
                               q8_row_bytes(kExpertIntermediate), {{expert * kHidden, kHidden}},
                               false},
                      "and its down is `hidden` rows of the down bank, whose rows are `ir` wide");
    }

    // The second block reads its own banks, not block 0's: a plan that built one tensor name from the
    // wrong prefix would still bind the right number of rows.
    check_binding(reader, {"text/layers/1/moe/experts/0/gate", "blk.1.ffn_gate_exps.weight", kHidden,
                           q8_row_bytes(kHidden), {{0, kExpertIntermediate}}, false},
                  "each block's experts are selected from that block's bank");

    // The Uses the loader's Program reads, and the route each stored format implies: the expert banks
    // are quantized, so their activations may take A8 as the converter's own recipes record; the router
    // is BF16 words, where no A8 route exists.
    Binder binder(reader);
    require(binder.use("text/layers/0/moe/experts/0/gate", "text/layers/0/ffn_input")
                      .activation_policy == ActivationPolicy::AllowA8,
            "a quantized expert projection's activation may take the A8 route");
    require(binder.use("text/layers/0/moe/router", "text/layers/0/ffn_input")
                      .activation_policy == ActivationPolicy::A16Only,
            "a BF16 router's activation may not");
    const auto head = binder.parameter("text/layers/1/moe/experts/1/down",
                                       Shape{kHidden, kExpertIntermediate}, Residency::Device);
    require(head.name == "text/layers/1/moe/experts/1/down" &&
                head.binding.elements == kHidden * kExpertIntermediate,
            "an expert's down resolves under the name the loader asks by, at the shape it declares, "
            "and stays resident the way an expert may be asked to");

    // And the config the plan carries is one the model's own parser accepts as a MoE model: which is
    // how the plan is known to be speaking the loader's language about experts and not its own.
    models::LoadOptions options;
    const auto config = models::qwen3_5::parse_config(reader.directory(), options);
    require(!config.mtp && !config.vision.has_value(),
            "a MoE text plan describes a text model, and nothing else");
}

void the_release_states_the_layer_pattern() {
    Loaded loaded("untyped.gguf");
    const auto plan = plan_dense_gguf(loaded.reader, dense_config({.typed = false}));
    loaded.reader.adopt_plan(LoadPlan{plan.directory, plan.derived});
    check_binding(loaded.reader, {"text/layers/1/attention/key", "blk.1.attn_k.weight", kHidden,
                                  q8_row_bytes(kHidden), {{0, kKvRows}}, true},
                  "the last block of each pair runs full attention, from the release's interval");
    check_binding(loaded.reader, {"text/layers/0/gdn/query", "blk.0.attn_qkv.weight", kHidden,
                                  q8_row_bytes(kHidden), {{0, kKeyDim}}, false},
                  "and the others run a GDN mixer");
    require(plan.deferred.empty(),
            "and deciding the pattern from the release's interval alone still leaves a plan that binds "
            "every weight -- an unaccounted tensor would show up here, not only in the typed fixture");
}

// Where the checkpoint and the release disagree, the plan stops. These are the mismatches that would
// otherwise read the right bytes as the wrong matrix -- a wrong width is not a wrong value, it is a
// wrong model, and the reader of the message needs both numbers to fix it.
void disagreements_are_refused() {
    {
        Loaded loaded("hidden.gguf");
        const auto text = throws([&] {
            (void) plan_dense_gguf(loaded.reader, dense_config({.hidden = 65}));
            loaded.reader.adopt_plan(loaded.reader.directory());
        });
        require(text.find("qwen35.embedding_length") != std::string::npos &&
                    text.find("64") != std::string::npos && text.find("65") != std::string::npos,
                "a width the release and the config disagree about is named with both numbers");
    }
    {
        Loaded loaded("pattern.gguf");
        const auto text = throws([&] {
            (void) plan_dense_gguf(loaded.reader, dense_config(Checkpoint{.layer_zero = "full_attention"}));
        });
        require(text.find("layer 0") != std::string::npos &&
                    text.find("full_attention_interval") != std::string::npos,
                "a checkpoint whose pattern contradicts the release's interval says which layer");
    }
    {
        // A release that stored a norm in BF16 has a different convention, not a form the entry can
        // compute from: the F32 words there to centre are absent, and centring BF16 words would read
        // two norms out of one tensor's bytes.
        Loaded loaded("bf16_norm.gguf", {}, {Retype{"output_norm.weight", kBF16, 2}});
        const auto text = throws([&] { (void) plan_dense_gguf(loaded.reader, dense_config({})); });
        require(text.find("output_norm.weight") != std::string::npos &&
                    text.find("F32 words") != std::string::npos,
                "a norm stored where there are no F32 words to compute from names the tensor and the "
                "words it needed");
    }
    {
        Loaded loaded("heads.gguf");
        const auto text = throws([&] {
            (void) plan_dense_gguf(loaded.reader, dense_config({.value_heads = 5}));
        });
        require(text.find("whole number of key heads") != std::string::npos,
                "value heads that are not a multiple of key heads have no tiling to undo");
    }
    {
        // A release that is not this model at all: the config describes a full-attention block, and
        // the file has no query matrix for it.
        Loaded loaded("sparse.gguf", {"blk.1.attn_q.weight"});
        const auto text = throws([&] {
            (void) plan_dense_gguf(loaded.reader, dense_config({}));
        });
        require(text.find("blk.1.attn_q.weight") != std::string::npos &&
                    text.find("absent") != std::string::npos,
                "a tensor the geometry requires and the file lacks is named");
    }
}

// Two cases where the release is fine and only the model's expectation makes it not, and the answer is
// to say so rather than bind a partial weight: a head that is tied but stored twice, and a vocabulary
// the release condensed below what the model indexes.
void partial_weights_are_named_not_bound() {
    {
        Loaded loaded("untied.gguf");
        const auto plan = plan_dense_gguf(loaded.reader, dense_config({.tied = false}));
        require(named(plan.deferred, "output.weight", "unties the head"),
                "an untied head the release does not store is a missing weight, not a tied one");
        require(!loaded.reader.directory().bindings.contains("text/output_head"),
                "and it is not bound");
    }
    {
        Loaded loaded("condensed.gguf");
        const auto plan = plan_dense_gguf(loaded.reader, dense_config({.vocabulary = 128}));
        require(plan.deferred.empty(),
                "a release that condensed the vocabulary is padded to the rows the model indexes: the "
                "rows between are zeros the file never holds, which is a row count the entry can supply "
                "rather than a different model");
        require(plan.directory.bindings.contains("text/token_embedding"),
                "so the table is bound after all, as a padded copy of the release's own rows");
        require(std::ranges::any_of(plan.derived, [](const artifact::DerivedObject& object) {
                    return object.transform == artifact::DerivedTransform::PadRows &&
                           object.object.shape == artifact::Shape{128, kHidden};
                }),
                "and the padding is stated as the rows the model indexes, at the row width the release's "
                "rows have");
    }
}

// The Reader's side of the bargain: a plan brings semantics and no bytes, and every reference in it has
// to resolve against the objects the entry opened. A plan that does not is a bug in a plan generator,
// and it should surface as a refusal at open rather than as a wrong read at inference. (The other half
// of the same rule -- that a `.ninfer` artifact, which states its own semantics, takes no plan at all --
// is the same test with the entry kind as the condition, and is checked where a converted artifact is
// at hand.)
void a_plan_bringing_bytes_or_lies_is_refused() {
    Loaded loaded("guards.gguf");
    const auto plan = plan_dense_gguf(loaded.reader, dense_config({}));

    {
        auto bringing = plan.directory;
        bringing.objects.emplace_back(TensorObject{.id = "computed", .bytes = 64});
        require(throws([&] { loaded.reader.adopt_plan(bringing); })
                    .find("somewhere to keep them") != std::string::npos,
                "a plan that brings weight bytes needs storage, which a plan does not decide");
    }
    {
        auto drifting   = plan.directory;
        auto& binding   = drifting.bindings.at("text/layers/0/mlp/gate");
        binding.parts   = {Part{ObjectHandle{binding.parts.front().object.index + 9999}, 0, 16}};
        const auto text = throws([&] { loaded.reader.adopt_plan(drifting); });
        require(text.find("does not hold") != std::string::npos,
                "a Binding that names an object the entry does not open is refused at open");
    }
    {
        auto unbound   = plan.directory;
        unbound.uses.emplace(std::pair<std::string, std::string>{"text/absent", "text/final_hidden"},
                             Use{.parameter          = "text/absent",
                                  .input             = "text/final_hidden",
                                  .activation_policy = ActivationPolicy::AllowA8});
        const auto text = throws([&] { loaded.reader.adopt_plan(LoadPlan{unbound, plan.derived}); });
        require(text.find("leaves unbound") != std::string::npos,
                "a Use for a parameter nothing binds is a plan's typo, and is named as one");
    }
    {
        // A computed object the entry cannot place: the plan numbered it as if it knew which handle it
        // would get, and a swapped pair would bind two norms to each other's bytes at the right shapes.
        auto misplaced    = plan.derived;
        misplaced.front().handle = ObjectHandle{misplaced.front().handle.index + 7};
        const auto text  = throws([&] { loaded.reader.adopt_plan(LoadPlan{plan.directory, misplaced}); });
        require(text.find("numbers it object") != std::string::npos,
                "a plan that guesses its own handles is refused rather than renumbered");
    }
    {
        auto adrift    = plan.derived;
        adrift.front().source = ObjectHandle{9000};
        const auto text = throws([&] { loaded.reader.adopt_plan(LoadPlan{plan.directory, adrift}); });
        require(text.find("not an object the entry opened") != std::string::npos,
                "a computed object whose source the entry never opened is named");
    }
    {
        // A Use's auxiliary is a Binding like any other, and is checked the same way: a column array
        // naming an object nothing holds would be read as whatever bytes happened to be there, and then
        // used as indices into an activation.
        auto lying      = plan.directory;
        auto& gather    = lying.uses.at({"text/layers/0/gdn/output",
                                         "text/layers/0/gdn/gated_output"})
                              .auxiliaries.at("input_columns");
        gather.parts    = {Part{ObjectHandle{9000}, 0, kValueDim}};
        const auto text = throws([&] { loaded.reader.adopt_plan(LoadPlan{lying, plan.derived}); });
        require(text.find("input_columns") != std::string::npos &&
                    text.find("does not hold") != std::string::npos,
                "a planned gather that names no object is refused by role name, at open");
    }
    {
        // And the range rule covers it -- against an object the plan itself computes, which is where a
        // gather points: the entry has to resolve that handle before anything reads one word past it.
        auto past       = plan.directory;
        auto& gather    = past.uses.at({"text/layers/0/gdn/output",
                                        "text/layers/0/gdn/gated_output"})
                             .auxiliaries.at("input_columns");
        gather.parts    = {Part{gather.parts.front().object, 0, kValueDim + 1}};
        const auto text = throws([&] { loaded.reader.adopt_plan(LoadPlan{past, plan.derived}); });
        require(text.find("cannot read past the tensor") != std::string::npos,
                "a gather one word longer than its own array is caught, not read out of whatever object "
                "happens to follow");
    }
    {
        loaded.reader.adopt_plan(LoadPlan{plan.directory, plan.derived});
        const auto text =
            throws([&] { loaded.reader.adopt_plan(LoadPlan{plan.directory, plan.derived}); });
        require(text.find("already") != std::string::npos,
                "a plan is adopted once: a second copy would silently re-point the same parameters and "
                "compute the same weights twice");
    }
}

// The handles of every object the entry computes: the ones a parameter binds, and the ones a Use reads
// as an auxiliary. Both are computed weights, and a cache that filled in one but not the other is not
// warm -- which is why the sidecar checks count both. `#` is what separates a computed object's id from
// the tensor it came from, so it is also what tells these apart from the weights the release holds.
std::vector<ObjectHandle> computed_handles(const Reader& reader) {
    std::vector<ObjectHandle> out;
    const auto& directory = reader.directory();
    const auto add        = [&](const Binding& binding) {
        for (const auto& part : binding.parts) {
            if (directory.tensor(part.object).id.find('#') != std::string::npos) {
                out.push_back(part.object);
            }
        }
    };
    for (const auto& [parameter, binding] : directory.bindings) { add(binding); }
    for (const auto& [key, use] : directory.uses) {
        for (const auto& [role, auxiliary] : use.auxiliaries) { add(auxiliary); }
    }
    return out;
}

// Every weight the plan computes, spelled as bytes and keyed by the id the plan gave it. Two loads that
// agree on these agree about the model; two that differ are caught here rather than in the first token
// the sampler produces.
std::map<std::string, Bytes> computed_weights(const Reader& reader) {
    std::map<std::string, Bytes> out;
    for (const auto handle : computed_handles(reader)) {
        const auto& object = reader.directory().tensor(handle);
        const auto bytes   = reader.read_object(handle);
        require(bytes.size() == object.bytes, "a computed weight is as large as it declares");
        if (const auto [it, inserted] = out.emplace(object.id, std::move(bytes)); !inserted) {
            require(it->second == bytes,
                    "two parameters bound to one computed weight read the same bytes");
        }
    }
    return out;
}

std::vector<std::byte> file_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<std::byte> bytes((std::size_t) std::filesystem::file_size(path));
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return bytes;
}

std::size_t count_files(const std::filesystem::path& directory) {
    if (!std::filesystem::is_directory(directory)) { return 0; }
    return static_cast<std::size_t>(std::distance(std::filesystem::directory_iterator(directory),
                                                 std::filesystem::directory_iterator{}));
}

// One load of the release, with the plan adopted and its computed weights read. Every mode is asked the
// same question -- what are this model's weights -- and the checks below are that it gets the same answer
// whichever way the bytes arrived.
struct Cached {
    Reader reader;
    SidecarStats stats;
    std::map<std::string, Bytes> weights;
    std::vector<ObjectHandle> handles;
};

Cached load_with_cache(const std::filesystem::path& release, const std::filesystem::path& cache,
                       SidecarMode mode) {
    Cached loaded{Reader(release, {}, SidecarOptions{cache, mode}), {}, {}, {}};
    const auto plan = plan_dense_gguf(loaded.reader, dense_config({}));
    loaded.reader.adopt_plan(LoadPlan{plan.directory, plan.derived});
    loaded.stats   = loaded.reader.sidecar_stats();
    loaded.weights = computed_weights(loaded.reader);
    loaded.handles = computed_handles(loaded.reader);
    return loaded;
}

// The sidecar: the optional preprocessed copy of the weights a plan computes, and the four things it
// must not do. It must not change the answer; it must not touch the release; it must not be trusted
// beyond what its header proves; and it must not turn a cache problem into a load failure.
void a_cached_weight_is_the_same_weight() {
    Scratch scratch;
    const auto release  = write_release(scratch, "cache.gguf");
    const auto cache    = scratch / "cache";
    const auto released = file_bytes(release);

    // The cold load: nothing cached, so everything computed and left behind for the next one.
    const auto cold = load_with_cache(release, cache, SidecarMode::Auto);
    require(!cold.weights.empty(), "the plan computes weights to cache");
    require(cold.stats.looked == cold.weights.size(), "and every one of them is looked for");
    require(cold.stats.hits == 0 && cold.stats.writes == cold.weights.size(),
            "a cold cache computes and leaves a copy of each weight behind");
    require(count_files(cache) == cold.weights.size(),
            "one cache file per computed weight, which is what makes a write atomic per weight");
    for (const auto handle : cold.handles) {
        require(cold.reader.derived(handle), "a computed weight is the Reader's, not a file's");
    }

    // The warm load: same release, same plan, bytes from the cache instead of from a computation.
    const auto warm = load_with_cache(release, cache, SidecarMode::Auto);
    require(warm.stats.hits == cold.weights.size() && warm.stats.writes == 0,
            "a warm cache reads every weight and writes nothing");
    require(warm.weights == cold.weights,
            "a cached weight is byte for byte the weight the transform produces: this is the claim "
            "that makes a preprocessed copy of a release optional rather than another model to keep "
            "in step");
    for (const auto handle : warm.handles) {
        // A cached copy is in a file, so it stops being computed -- and gains what every other weight in
        // a file has: one positional range, and a checksum that says the bytes are the bytes.
        require(!warm.reader.derived(handle), "a cached weight is a weight in a file");
        const auto& object = warm.reader.directory().tensor(handle);
        require(object.xxh3.has_value(), "and a cached copy carries the hash its header declared");
        const auto ranges = warm.reader.segments(object.offset, object.bytes);
        require(ranges.size() == 1, "one positional read covers it, which is what a disk-resident "
                                    "Op and a mapped parent both need");
        const auto& record = warm.reader.directory().files[ranges.front().file_index];
        require(record.path->find(cache.string()) == 0,
                "and that range lies in the cache the caller named, not in the release");
        require(warm.reader.verify_object(handle), "its checksum verifies");
    }

    // A cached copy joins the entry's file list, because that is where a positional read gets resolved:
    // `segments()` answers with an index into it, and anything that reads a weight off disk has to be able
    // to follow the answer. An uncached load lists only the release. Each list is the truth about the load
    // that produced it, which is also why clearing the cache cannot leave a dangling entry.
    require(cold.reader.directory().files.size() == 1, "a load that computes lists one file: the release");
    require(warm.reader.directory().files.size() == 1 + cold.weights.size(),
            "a load that reads the cache lists the release and one entry per cached weight");

    // `readonly` reads what is there and adds nothing; `off` neither looks nor writes; both must produce
    // the same weights, because the cache is a way of getting bytes and not a different set of them.
    const auto read_only = load_with_cache(release, cache, SidecarMode::ReadOnly);
    require(read_only.stats.hits == cold.weights.size() && read_only.stats.writes == 0,
            "a read-only cache is read and never written");
    require(read_only.weights == cold.weights, "and answers the same question the same way");

    const auto elsewhere   = scratch / "no-cache";
    const auto without     = load_with_cache(release, elsewhere, SidecarMode::Off);
    require(without.stats.looked == 0 && without.stats.hits == 0 && without.stats.writes == 0,
            "`off` does not look and does not write");
    require(!std::filesystem::exists(elsewhere),
            "and a load that is not caching does not create a cache directory -- opening a release "
            "leaves no files behind is a promise about every mode, not only the default one");
    require(without.weights == cold.weights, "the answer does not depend on the mode");

    // `refresh` is the mode that proves a cache: it computes anyway and compares, so a cached copy whose
    // bytes disagree with the plan is named instead of served.
    const auto refreshed = load_with_cache(release, cache, SidecarMode::Refresh);
    require(refreshed.stats.hits == cold.weights.size() && refreshed.stats.writes == cold.weights.size(),
            "refresh computes, checks, and rewrites");
    require(refreshed.weights == cold.weights, "and agrees with what the cold load computed");

    // A payload corrupted behind a header that still says everything is fine. `auto` reads the file
    // positionally -- it does not re-hash every byte on the way -- so what catches this is the checksum
    // the cached copy carried, and what fixes it is `refresh`.
    for (const auto& entry : std::filesystem::directory_iterator(cache)) {
        auto bytes = file_bytes(entry.path());
        bytes[kSidecarPayloadOffset] ^= std::byte{0x40};
        std::ofstream out(entry.path(), std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    const auto poisoned   = load_with_cache(release, cache, SidecarMode::Auto);
    require(poisoned.stats.hits == cold.weights.size(), "the headers still vouch for every copy");
    require(poisoned.weights != cold.weights, "so a corrupted payload is read, which is what a "
                                              "checksum is for rather than a cache's excuse");
    bool checksum_refused = false;
    try {
        (void) poisoned.reader.verify_object(poisoned.handles.front());
    } catch (const std::exception& error) {
        checksum_refused = std::string(error.what()).find("XXH3") != std::string::npos;
    }
    require(checksum_refused, "and the cached copy's own hash refuses the bytes it vouched for");

    const auto repaired = load_with_cache(release, cache, SidecarMode::Refresh);
    require(repaired.weights == cold.weights, "refresh replaces what disagreed");
    require(count_files(cache) == cold.weights.size(), "with the same number of entries, no stray "
                                                      "temporary files left behind");
    const auto after_repair = load_with_cache(release, cache, SidecarMode::Auto);
    require(after_repair.weights == cold.weights && after_repair.stats.hits == cold.weights.size(),
            "and the next ordinary load hits the repaired copies");

    // A header that no longer describes its own file is a different case: it is not the bytes being
    // wrong, it is the vouching. `auto` refuses rather than recomputing past it, because a cache full of
    // entries nothing vouches for is a bug the user should hear about.
    {
        const auto victim = *std::filesystem::directory_iterator(cache);
        std::filesystem::resize_file(victim.path(),
                                     std::filesystem::file_size(victim.path()) - 256);
        const auto text   = throws([&] { (void) load_with_cache(release, cache, SidecarMode::Auto); });
        require(text.find("payload span") != std::string::npos &&
                    text.find(victim.path().string()) != std::string::npos,
                "a truncated cache entry names the file and both sizes, instead of being skipped");
        const auto healed = load_with_cache(release, cache, SidecarMode::Refresh);
        require(healed.weights == cold.weights,
                "and refresh -- the mode a caller reaches for when the cache is the suspect -- replaces it");
    }

    // A copy that vouches for itself and is still wrong. The payload was changed *and* the header's hash
    // rewritten to cover the change, so nothing the Reader consults disagrees: `auto` serves it, which is
    // the honest limit of what a cache can promise about bytes it did not compute. The object's own
    // checksum is what catches it, one entry at a time, and `refresh` is what fixes it -- and counts it.
    {
        const auto victim = *std::filesystem::directory_iterator(cache);
        auto bytes        = file_bytes(victim.path());
        bytes[kSidecarPayloadOffset] ^= std::byte{0x40};
        const auto digest = xxh3_64bits(std::span(bytes).subspan(kSidecarPayloadOffset));
        for (std::size_t byte = 0; byte < 8; ++byte) {
            bytes[kSidecarPayloadHashOffset + byte] = std::byte((digest >> (byte * 8ULL)) & 0xFFULL);
        }
        {
            std::ofstream out(victim.path(), std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }

        const auto served = load_with_cache(release, cache, SidecarMode::Auto);
        require(served.stats.hits == cold.weights.size(), "its own header still vouches for it");
        require(served.weights != cold.weights, "so the Reader reads bytes the transform would not make");

        std::size_t refused = 0;
        for (const auto handle : served.handles) {
            try {
                (void) served.reader.verify_object(handle);
            } catch (const std::exception& error) {
                require(std::string(error.what()).find("XXH3") != std::string::npos,
                        "and the hash the object carries refuses the bytes it was given");
                ++refused;
            }
        }
        require(refused == 1, "one entry per weight means one suspect, not a cache thrown into doubt "
                              "wholesale -- which is why the entries are separate files");

        const auto noticed = load_with_cache(release, cache, SidecarMode::Refresh);
        require(noticed.stats.replaced == 1,
                "refresh rebuilds the one copy whose bytes it would not have produced, and says how many "
                "it had to -- a stale cache is a thing to report, not a reason to fail a load");
        require(noticed.weights == cold.weights, "and the model gets the bytes the transform produces");
        const auto after = load_with_cache(release, cache, SidecarMode::Auto);
        require(after.weights == cold.weights && after.stats.replaced == 0,
                "and the next ordinary load reads the repaired copy");
    }

    // Two releases, one directory. Both halves of the key are exercised here. A rename changes a path
    // and nothing else: same container, same sources, so every entry still fits. The second release
    // differs by one control's width, so it computes one weight the first one read as it stood; the
    // norms they share hold the same *values*, because the fixture derives every word from its
    // position. Both releases must still miss each other's entries, and for two reasons that are worth
    // telling apart: the entry id says which container the bytes belong to (a source's digest says
    // what its values were, and here those values happen to agree -- see
    // `a_same_layout_release_with_other_values_misses_the_cache`, where they do not).
    const auto again = load_with_cache(write_release(scratch, "again.gguf"), cache,
                                       SidecarMode::ReadOnly);
    require(again.stats.hits == cold.weights.size(),
            "a release under another name is the same release: the container's id says nothing about "
            "the path, and every source holds the same bytes");
    require(again.weights == cold.weights, "and it reads the weights it expects");

    const auto other_model =
        write_release(scratch, "f32_alpha.gguf", {}, {{"blk.0.ssm_alpha.weight", kF32, 4}});
    const auto other = load_with_cache(other_model, cache, SidecarMode::Auto);
    // This release differs from the first by one control's width, so it computes one weight the first one
    // read as it stood. The norms they share are byte-identical across the two, so their *digests* agree
    // and their *entries* would be interchangeable; the entry id is what says these bytes belong to
    // another container, and the cache is asked for its own copies.
    require(other.weights.size() == cold.weights.size() + 1,
            "a release that stores a control in F32 computes one weight more than the first: the cast, "
            "which the first release read as it stood");
    require(std::ranges::all_of(cold.weights, [&](const auto& weight) {
                const auto found = other.weights.find(weight.first);
                return found != other.weights.end() && found->second == weight.second;
            }),
            "a second release whose norms hold identical values computes identical weights");
    require(other.stats.hits == 0 && other.stats.writes == other.weights.size(),
            "still misses, because these bytes belong to a different entry, and fills in its own");
    require(count_files(cache) == cold.weights.size() + other.weights.size(),
            "the two releases keep separate entries in one directory, one file per computed weight and "
            "as many files as each of them computes");

    // A cache that cannot be written is the cache's problem. A path occupied by a file rather than a
    // directory says so in the only way a cold start can: by loading anyway, with the counts showing
    // that nothing was kept.
    const auto blocked = scratch / "blocked";
    { 
        std::ofstream occupied(blocked);
        occupied << "not a directory";
    }
    const auto unwritten   = load_with_cache(release, blocked / "cache", SidecarMode::Auto);
    require(unwritten.weights == cold.weights, "an unwritable cache still loads the right weights");
    require(unwritten.stats.failure == cold.weights.size() && unwritten.stats.writes == 0,
            "and says how many copies it could not keep");

    // And the promise the whole direct-load path rests on: a sidecar writes next to the release, never
    // into it.
    require(file_bytes(release) == released, "a sidecar leaves every byte of the release untouched");
}

// Two releases the container cannot tell apart, and the cache has to.
//
// `gguf_artifact_id` is structural -- architecture, tensor count, and the length of every shard --
// because a GGUF carries no digest of its weights. Two models converted from checkpoints of one shape,
// quantized alike, therefore share it while their numbers differ, and a cache keyed by that id alone
// hands one model's computed norm to the other: right width, right format, someone else's values, and
// nothing in the container to notice. What separates them is the bytes of each computed weight's
// source, which a content-reading transform digests before it looks; the transform that reads only a
// source's shape says so in its key instead of paying to hash a matrix it never reads.
//
// The fixture makes the two cases exact: the second file is the first one byte for byte except one F32
// word of one norm, and that word is the first thing a model reads out of the computed BF16 norm.
void a_same_layout_release_with_other_values_misses_the_cache() {
    Scratch scratch;
    const auto release = write_release(scratch, "twin-a.gguf");
    const auto twin    = scratch / "twin-b.gguf";
    const auto cache   = scratch / "twin-cache";

    // B is A's file with one word of `blk.0.attn_norm.weight` replaced. Same length, same directory
    // order, same shard structure: nothing the container states distinguishes them, and the check below
    // asserts exactly that before relying on it.
    constexpr float kChanged = 1234.5f; // far from every word the fixture derives from its position
    {
        const GgufCatalog catalog(release);
        const auto at    = catalog.payload_offset("blk.0.attn_norm.weight");
        auto changed     = file_bytes(release);
        std::memcpy(changed.data() + std::ptrdiff_t(at), &kChanged, sizeof(kChanged));
        write_bytes(twin, changed);
    }

    // A, cold: every weight the plan computes is computed, and left behind for the next load.
    const auto a = load_with_cache(release, cache, SidecarMode::Auto);
    require(a.stats.hits == 0 && a.stats.writes == a.weights.size(),
            "the first release fills the cache with what it computes");
    require(count_files(cache) == a.weights.size(), "one entry per computed weight");
    {
        Reader b(twin);
        require(b.artifact_id() == a.reader.artifact_id(),
                "the two releases have one artifact id: same architecture, same tensor count, same shard "
                "lengths -- which is the condition a source digest exists for");
        require(file_bytes(twin).size() == file_bytes(release).size(),
                "and the same length, so the container cannot tell them apart either");
    }

    // B, against A's cache. Everything whose source B shares is a hit; the norm whose word changed has
    // to miss, compute from B's own bytes, and take an entry of its own.
    const auto b = load_with_cache(twin, cache, SidecarMode::Auto);
    require(b.stats.hits == a.weights.size() - 1,
            "the weights whose sources B shares are read from A's entries");
    require(b.stats.writes == 1,
            "and the one whose source bytes differ is computed and kept under its own key");
    std::size_t differing = 0;
    for (const auto& [id, bytes] : a.weights) {
        const auto found = b.weights.find(id);
        require(found != b.weights.end(), "both releases compute the same set of weights");
        if (found->second == bytes) { continue; }
        ++differing;
        require(id.starts_with("blk.0.attn_norm.weight#"),
                "only the weight computed from the changed word differs from the first release's");
    }
    require(differing == 1,
            "one computed weight is not the first release's, and every other one is: a key without the "
            "source's bytes would have served all of them, including this one");

    // The miss is B's own weight, not A's: it equals what an uncached load of B computes.
    const auto fresh = load_with_cache(twin, scratch / "twin-no-cache", SidecarMode::Off);
    require(b.weights == fresh.weights,
            "the release that shares the first one's id reads its own weights: byte for byte what an "
            "uncached load of the same file produces");
    require(b.weights != a.weights,
            "and they are not the first release's, which is the bug the content digest closes");
    // The changed word is where a model reads it: the computed norm's first BF16 word is the new number
    // less the one the exporter adds, so the difference cannot be a byte nothing looks at.
    require(bf16_at(b.weights.at("blk.0.attn_norm.weight#norm_centre"), 0) ==
                as_bf16(kChanged - 1.0f),
            "and the difference is in the norm a model multiplies: its first word is the changed value");

    require(count_files(cache) == a.weights.size() + 1,
            "the second release added exactly one entry: the weights it shares with the first stay one "
            "copy, and the one it does not is its own");

    // The first release is untouched by any of it.
    const auto a_again = load_with_cache(release, cache, SidecarMode::ReadOnly);
    require(a_again.stats.hits == a.weights.size() && a_again.weights == a.weights,
            "the first release still reads every weight it computed, unchanged by the second");

    // And the key says which of the two it is looking at, in words a reader of the cache can check.
    {
        Reader a_reader(release);
        const auto plan = plan_dense_gguf(a_reader, dense_config({}));
        const Sidecar sidecar(cache, "entry", SidecarMode::ReadOnly);
        const auto key_of = [&](const DerivedObject& object) {
            return sidecar.key_for(object, a_reader.directory().tensor(object.source).id,
                                   object.transform == DerivedTransform::TiledColumns
                                       ? std::optional<std::uint64_t>{}
                                       : std::optional<std::uint64_t>{1});
        };
        const auto computed = std::ranges::find_if(plan.derived, [](const DerivedObject& object) {
            return object.transform == DerivedTransform::NormCentre;
        });
        require(computed != plan.derived.end(), "the plan computes norms");
        const auto keyed = key_of(*computed);
        require(keyed.text.starts_with("nids:v2\nentry:") &&
                    keyed.text.find("source-content:") != std::string::npos,
                "a content-reading transform's key states the bytes it read");
        require(keyed.text.find("source-shape-only") == std::string::npos,
                "and never the marker for a transform that reads only a shape");
        const auto gathered = std::ranges::find_if(plan.derived, [](const DerivedObject& object) {
            return object.transform == DerivedTransform::TiledColumns;
        });
        require(gathered != plan.derived.end(), "the plan gathers the GDN output projection's columns");
        require(key_of(*gathered).text.find("source-shape-only") != std::string::npos,
                "a transform that reads only its source's shape says so in place of a digest");
        require(throws([&] { (void) sidecar.key_for(*computed, "source", std::nullopt); })
                    .find("needs its source's bytes") != std::string::npos,
                "and a key asked for a content-reading transform without the bytes is refused rather "
                "than served the entry of whatever the shape matched");
    }
}

// The checkpoint's own files, in the shapes the frontend's parser accepts. Written by hand rather than
// through a JSON library on purpose: the files a release sits beside are text somebody else exported,
// and the loader has to read what it is given, not what a library would have emitted.
//
// The table is 55 single-character tokens -- printable ASCII from `#` up, so no quote or backslash has
// to be escaped by hand -- with five Qwen delimiters added above them. Sixty tokens in all, which is
// what keeps the public domain inside the fixture's 96 embedding rows.
std::string frontend_tokenizer_json() {
    // The members of one added-token record, braces left to the caller: `tokenizer.json` nests it under
    // `added_tokens` with an `id` first, and `tokenizer_config.json`'s decoder under a key of its own.
    const auto token = [](const std::string& content, bool special) {
        return "\"content\":\"" + content + "\",\"special\":" + (special ? "true" : "false") +
               ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false";
    };
    std::string vocab;
    for (std::uint32_t index = 0; index < kFixtureVocabTokens; ++index) {
        if (!vocab.empty()) { vocab += ","; }
        vocab += "\"" + std::string(1, char(35 + index)) + "\":" + std::to_string(index);
    }
    const std::array<const char*, 5> specials{"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>",
                                              "</think>"};
    std::string added, decoder;
    for (std::size_t index = 0; index < specials.size(); ++index) {
        const auto id        = kFixtureFirstSpecial + index;
        const std::string t  = token(specials[index], index != 3 && index != 4);
        if (!added.empty()) { added += ","; decoder += ","; }
        added += "{\"id\":" + std::to_string(id) + "," + t + "}";
        decoder += "\"" + std::to_string(id) + "\":{" + t + "}";
    }
    return "{\"model\":{\"type\":\"BPE\",\"vocab\":{" + vocab + "},\"merges\":[]},\"added_tokens\":[" +
           added + "]}";
}

std::string frontend_tokenizer_config_json() {
    const std::array<const char*, 5> specials{"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>",
                                              "</think>"};
    std::string decoder;
    for (std::size_t index = 0; index < specials.size(); ++index) {
        const auto id = kFixtureFirstSpecial + index;
        if (!decoder.empty()) { decoder += ","; }
        decoder += "\"" + std::to_string(id) + "\":{\"id\":" + std::to_string(id) + ",\"content\":\"" +
                   specials[index] + "\",\"special\":" + (index != 3 && index != 4 ? "true" : "false") +
                   ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false}";
    }
    return "{\"added_tokens_decoder\":{" + decoder +
           "},\"add_bos_token\":false,\"add_prefix_space\":false,\"pad_token\":\"<|endoftext|>\"}";
}

void write_frontend_files(const std::filesystem::path& directory) {
    const std::array<std::pair<std::string, std::string>, 4> files{
        std::pair{"tokenizer.json", frontend_tokenizer_json()},
        std::pair{"tokenizer_config.json", frontend_tokenizer_config_json()},
        std::pair{"generation_config.json",
        std::string{"{\"eos_token_id\":[55,57],\"bos_token_id\":55}"}},
        std::pair{"chat_template.jinja", "{% for message in messages %}{{ message.content }}{% endfor %}"}};
    for (const auto& [name, text] : files) {
        std::ofstream out(directory / name, std::ios::binary);
        out << text;
        require(out.good(), ("writing the checkpoint's " + name).c_str());
    }
}

// The native equivalence check exercises the whole byte-level alphabet, unlike the small frontend
// fixture used by the plan tests. It shares every other field with that fixture.
std::string native_frontend_tokenizer_json() {
    auto root = artifact::parse_json(frontend_tokenizer_json(), "fixture tokenizer");
    auto& vocab = root.at("model").at("vocab");
    std::uint32_t next = 256;
    for (int value = 0; value <= 255; ++value) {
        const bool visible = (value >= 33 && value <= 126) || (value >= 161 && value <= 172) ||
                             (value >= 174 && value <= 255);
        const auto symbol = ninfer::text::unicode_internal::codepoint_to_utf8(
            static_cast<std::int32_t>(visible ? std::uint32_t(value) : next++));
        if (!vocab.contains(symbol)) { vocab[symbol] = vocab.size() + 5; }
    }
    return root.dump();
}

// The entry point a caller uses instead of assembling the plan itself: read the checkpoint's config,
// plan, adopt. What is pinned is the promise the loader depends on -- a caller that gets a Reader back
// has a loadable one, with its cache in the state it asked for -- and the refusals, which are what keep
// a misconfiguration from becoming a model that quietly computes nonsense.
void the_loader_opens_a_release() {
    Scratch scratch;
    const auto release  = write_release(scratch, "loader.gguf");
    const auto hf       = scratch / "hf";
    const auto cache    = scratch / "loader-cache";
    const auto released = file_bytes(release);
    std::filesystem::create_directories(hf);
    {
        std::ofstream out(hf / "config.json", std::ios::binary);
        out << dense_config({});
    }
    // A release's plan is its parameters; its checkpoint's files are its tokenizer. `adopt_gguf_plan`
    // takes both halves, so a checkpoint that supplies only the config is not yet a loadable model.
    write_frontend_files(hf);

    models::LoadOptions options;
    options.gguf_hf_dir = hf;
    options.sidecar_dir = cache;

    const auto wanted = gguf_sidecar_options(options);
    require(wanted.directory == cache, "the directory a caller names is the cache the Reader is handed");
    require(wanted.mode == SidecarMode::Auto,
            "and the promise that comes with it is the one nobody had to state: read what is there, "
            "compute what is not");

    {
        Reader reader(release, {}, wanted);
        adopt_gguf_plan(reader, options);
        require(reader.sidecar_mode() == SidecarMode::Auto, "a named directory opens the cache");
        require(!reader.directory().components.empty(),
                "one call gives the release the components, bindings and uses a release cannot state");
        require(reader.directory().bindings.contains("text/layers/0/gdn/query"),
                "including the parameter whose rows the exporter tiled by head");
        const auto weights = computed_weights(reader);
        require(weights.size() == 2 * kLayers + 2 + 3 + 1 + 1,
                "and every weight the plan computes is in the entry -- computed, or read from the cache");
        require(count_files(cache) == weights.size(),
                "a cold cache is filled as the entry opens, so the next load starts warm");
        const auto statistics = reader.sidecar_stats();
        require(statistics.writes == weights.size() && statistics.hits == 0,
                "the cold load is the one that writes");
    }

    {
        // The warm load, through the same call. That the cache is consulted before anything is computed
        // is the reason the loader may hand a plan to the entry at open at all: otherwise every startup
        // would pay for the transforms it just cached.
        Reader reader(release, {}, gguf_sidecar_options(options));
        adopt_gguf_plan(reader, options);
        const auto statistics = reader.sidecar_stats();
        require(statistics.looked == statistics.hits && statistics.writes == 0,
                "a warm cache answers every weight and writes nothing");
        for (const auto handle : computed_handles(reader)) {
            require(!reader.derived(handle),
                    "and the weight arrives as a weight in a file, not as bytes the Reader holds");
        }
    }

    // A complete release is self-describing: no checkpoint directory is needed. A nonstandard one can
    // still be paired with --gguf-hf-dir explicitly when it lacks a required metadata field.
    {
        auto naked  = options;
        naked.gguf_hf_dir.clear();
        Reader reader(release);
        adopt_gguf_plan(reader, naked);
        const auto plan = models::qwen3_5::plan_load(reader, naked, release, {});
        require(plan.config().text.hidden_size == kHidden &&
                    plan.resources().public_token_count == kNativeTokenCount,
                "a complete release loads its config and frontend from its own metadata");
    }
    {
        auto elsewhere  = options;
        elsewhere.gguf_hf_dir = scratch / "not-a-checkpoint";
        Reader reader(release);
        const auto text = throws([&] { adopt_gguf_plan(reader, elsewhere); });
        require(text.find("could not read") != std::string::npos &&
                    text.find("config.json") != std::string::npos,
                "a checkpoint with no config.json names the file it tried to read");
    }

    // A load that named no cache has none, whatever mode it asked for, and computes everything.
    {
        auto unassisted  = options;
        unassisted.sidecar_dir.clear();
        Reader reader(release, {}, gguf_sidecar_options(unassisted));
        require(reader.sidecar_mode() == SidecarMode::Off,
                "no directory means no cache, and the mode has nothing to be");
        adopt_gguf_plan(reader, unassisted);
        for (const auto handle : computed_handles(reader)) {
            require(reader.derived(handle), "so every weight the plan computes is computed");
        }
    }

    require(file_bytes(release) == released, "and a direct load leaves the release's bytes where they were");
}

// The two halves meeting: a release plus the checkpoint directory beside it becomes a model the ordinary
// loader reads -- component config, resources, every parameter -- with no `.ninfer` in sight. A resource
// arrives as a file of the entry, so the check is that it reads like one: one positional range, a
// checksum that verifies, and bytes identical to the file's.
void a_release_with_its_files_becomes_a_model() {
    Scratch scratch;
    const auto release  = write_release(scratch, "complete.gguf");
    const auto hf       = scratch / "checkpoint";
    const auto released = file_bytes(release);
    std::filesystem::create_directories(hf);
    {
        std::ofstream out(hf / "config.json", std::ios::binary);
        out << dense_config({});
    }
    write_frontend_files(hf);

    models::LoadOptions options;
    options.gguf_hf_dir = hf;

    Reader reader(release, {}, gguf_sidecar_options(options));
    adopt_gguf_plan(reader, options);

    artifact::Binder binder(reader);
    const auto tokenizer = binder.resource("text", "tokenizer.json");
    const auto bytes     = binder.host_object(tokenizer);
    const auto on_disk   = file_bytes(hf / "tokenizer.json");
    require(bytes.size() == on_disk.size(), "the resource is as large as the file it came from");
    require(std::equal(bytes.begin(), bytes.end(), on_disk.begin()),
            "and a resource read through the Binder is the checkpoint's byte for byte");
    require(reader.verify_object(tokenizer),
            "a resource of the entry carries a checksum, and the startup verification checks it");
    const auto& object = std::get<artifact::ResourceObject>(reader.directory().object(tokenizer));
    require(object.encoding == "raw_bytes_v1", "a resource is declared by the encoding the schema allows");
    const auto ranges = reader.segments(artifact::object_offset(object), artifact::object_bytes(object));
    require(ranges.size() == 1, "a resource is read positionally, from one range of one file");
    require(reader.directory().files.at(ranges.front().file_index).path ==
                    (hf / "tokenizer.json").string(),
            "and that range lies in the checkpoint's file, which the entry never copies or rewrites");

    // The loader itself: what it parses is the plan's config and the release's files, and it has to get
    // the model the fixture describes rather than a plausible one.
    const auto plan = models::qwen3_5::plan_load(reader, options, release, {});
    require(plan.config().text.hidden_size == kHidden && plan.config().text.vocab_size == kVocab,
            "the checkpoint's config reaches the model's parser through the plan");
    require(plan.weights().text.layers.size() == kLayers,
            "and the loader binds a layer for every layer the release holds");
    require(plan.resources().public_token_count == kFixtureTokenCount &&
                plan.resources().tokenizer != nullptr,
            "the release's tokenizer is parsed as the frontend's tokenizer, not as a blob");
    require(!plan.config().mtp && !plan.config().vision.has_value(),
            "a dense release loads as a dense text model");

    // A checkpoint that lacks one of the frontend files is refused by name, before anything is built: a
    // model that cannot tokenize its own prompts should not start to find that out.
    {
        auto short_hf = scratch / "short-checkpoint";
        std::filesystem::create_directories(short_hf);
        {
            std::ofstream out(short_hf / "config.json", std::ios::binary);
            out << dense_config({});
        }
        {
            std::ofstream out(short_hf / "tokenizer.json", std::ios::binary);
            out << frontend_tokenizer_json();
        }
        auto elsewhere  = options;
        elsewhere.gguf_hf_dir = short_hf;
        Reader another(release);
        const auto text = throws([&] { adopt_gguf_plan(another, elsewhere); });
        require(text.find("tokenizer_config.json") != std::string::npos &&
                    text.find("chat_template.jinja") != std::string::npos,
                "a checkpoint missing its frontend files names every one of them, not only the first");
    }

    require(file_bytes(release) == released, "and the release is byte for byte what it was before");
}

// A checkpoint's `config.json` is a Hugging Face config, and the loader reads the canonical text config
// an artifact carries. The plan maps one to the other, and `tools/convert/qwen3_5.py: text_config` is
// the authority for the difference: which architectures name this family, where the text fields live,
// which values a checkpoint may leave out, and which of them are refusals rather than fields. These
// checks run the mapping through `plan_load`, because a mapping that satisfies the plan and not the
// loader's own parser is a mapping of the wrong schema.

// Native metadata and an HF checkpoint are two ways to state the same model. They must agree beyond
// shapes: the canonical config, stop ids and the token ids produced by the frontend all match.
void native_and_hf_loading_are_equivalent() {
    Scratch scratch;
    const auto release = write_release(scratch, "native.gguf");
    const auto hf = scratch / "hf";
    std::filesystem::create_directories(hf);
    {
        std::ofstream out(hf / "config.json", std::ios::binary);
        out << dense_config({.vocabulary = kNativeVocabulary});
    }
    write_frontend_files(hf);
    {
        std::ofstream out(hf / "tokenizer.json", std::ios::binary);
        out << native_frontend_tokenizer_json();
    }

    Reader native_reader(release);
    models::LoadOptions native_options;
    adopt_gguf_plan(native_reader, native_options);
    const auto native = models::qwen3_5::plan_load(native_reader, native_options, release, {});

    Reader hf_reader(release);
    models::LoadOptions hf_options;
    hf_options.gguf_hf_dir = hf;
    adopt_gguf_plan(hf_reader, hf_options);
    const auto checkpoint = models::qwen3_5::plan_load(hf_reader, hf_options, release, {});

    require(native_reader.directory().component("text").config ==
                hf_reader.directory().component("text").config,
            "native metadata produces the same canonical text config as the checkpoint");
    require(native.config().text.hidden_size == checkpoint.config().text.hidden_size &&
                native.config().text.num_hidden_layers == checkpoint.config().text.num_hidden_layers &&
                native.resources().public_token_count == checkpoint.resources().public_token_count,
            "and both paths reach the same model and public token domain");
    require(native.resources().tokenizer->default_stop_token_ids() ==
                checkpoint.resources().tokenizer->default_stop_token_ids(),
            "the release's EOS and pad token are both stops, in the same order");
    for (const auto* sample : {"hello world", "中文🙂", "e\xcc\x81", "<|im_end|>"}) {
        require(native.resources().tokenizer->encode(sample) ==
                    checkpoint.resources().tokenizer->encode(sample),
                "native and HF tokenizers produce identical ids, including Unicode and control tokens");
    }
    for (const auto& [role, handle] : native_reader.directory().component("text").resources) {
        require(native_reader.in_memory(handle),
                "native frontend resources live in the Reader, not in a temporary checkpoint file");
    }
}

// The flat config a text checkpoint writes: the fields this model reads, the members a real
// `config.json` carries around them, no `layer_types` at all, and a rotation stated the way recent
// configs state it.
Json flat_checkpoint_config() {
    Json config = artifact::parse_json(dense_config(Checkpoint{}), "fixture config");
    config["model_type"]       = "qwen3_5"; // the checkpoint's name, not the text config's
    config["dtype"]            = "bfloat16";
    config["torch_dtype"]      = "bfloat16";
    config["hidden_act"]       = "silu";
    config["attention_bias"]   = false;
    config["attn_output_gate"] = true;
    config["mamba_ssm_dtype"]  = "float32";
    config["bos_token_id"]     = 55;
    config["eos_token_id"]     = 56;
    config.erase("layer_types");
    auto& rope                 = config["rope_parameters"];
    rope["mrope_interleaved"]  = true;
    rope["rope_type"]          = "default";
    return config;
}

// The same checkpoint as a multimodal release writes it: the text model's fields one level down, the
// head's answer on the wrapper, and no norm epsilon of its own.
Json conditional_generation_config() {
    Json text = flat_checkpoint_config();
    for (const auto* key : {"architectures", "model_type", "tie_word_embeddings", "rms_norm_eps"}) {
        text.erase(key);
    }
    Json outer                   = Json::object();
    outer["architectures"]       = Json::array({"Qwen3_5ForConditionalGeneration"});
    outer["model_type"]          = "qwen3_5";
    outer["tie_word_embeddings"] = true;
    outer["dtype"]               = "bfloat16";
    outer["text_config"]         = std::move(text);
    outer["vision_config"]       = Json{{"depth", 4}, {"patch_size", 16}};
    outer["processor_class"]     = "Qwen3_5Processor";
    return outer;
}

// A release with the checkpoint directory that belongs to it -- the two halves a direct load starts
// from -- and a Reader over the release, which a caller then gives the plan.
struct CheckpointedRelease {
    Scratch scratch;
    std::filesystem::path release;
    std::filesystem::path hf;
    models::LoadOptions options;
    Reader reader;

    CheckpointedRelease(std::string_view release_name, std::string_view checkpoint_name,
                        const Json& config, std::uint64_t interval = kInterval)
        : release(write_release(scratch, release_name, {}, {}, interval)),
          hf(scratch / checkpoint_name), reader(release) {
        std::filesystem::create_directories(hf);
        {
            std::ofstream out(hf / "config.json", std::ios::binary);
            out << config.dump(2);
        }
        write_frontend_files(hf);
        options.gguf_hf_dir = hf;
    }
};

void a_flat_checkpoint_config_loads_through_the_plan() {
    CheckpointedRelease loaded("flat.gguf", "flat-checkpoint", flat_checkpoint_config());
    adopt_gguf_plan(loaded.reader, loaded.options);

    // What the plan carries is the text config the loader reads and nothing of the checkpoint's own
    // vocabulary of fields: a schema that refuses an unknown member would refuse `dtype` first.
    const auto& config = loaded.reader.directory().component("text").config;
    require(config.at("architectures") == Json::array({"Qwen3_5ForCausalLM"}) &&
                config.at("model_type") == "qwen3_5_text",
            "the checkpoint's architecture is restated under the text config's own names");
    require(!config.contains("dtype") && !config.contains("hidden_act") &&
                !config.contains("attn_output_gate") && !config.contains("bos_token_id"),
            "and the members this model has no field for are dropped rather than passed on");
    require(config.at("layer_types") == Json::array({"linear_attention", "full_attention"}),
            "a checkpoint with no layer_types takes the release's own interval as its pattern");
    require(config.at("rope_parameters").size() == 3 &&
                config.at("rope_parameters").at("mrope_section") == Json::array({3, 3, 2}),
            "and the rotation it states arrives as the three numbers the loader reads, no more");

    // The loader's own parser, which is what a direct load exists to reach.
    const auto plan = models::qwen3_5::plan_load(loaded.reader, loaded.options, loaded.release, {});
    require(plan.config().text.architecture == models::Architecture::Qwen3_5,
            "the checkpoint names the Qwen3.5 architecture a Dense model loads as");
    require(plan.config().text.hidden_size == kHidden && plan.config().text.vocab_size == kVocab &&
                plan.config().text.num_hidden_layers == kLayers,
            "and its widths and block count reach the model, not a plausible model's");
    require(plan.config().text.layer_types.size() == kLayers &&
                plan.config().text.layer_types[0] == models::qwen3_5::MixerKind::LinearAttention &&
                plan.config().text.layer_types[1] == models::qwen3_5::MixerKind::FullAttention,
            "the derived pattern is the release's: a GDN mixer first, full attention second");
    require(plan.config().text.attention && plan.config().text.gdn &&
                plan.config().text.rope_parameters.has_value(),
            "and the loaders of both mixers find the widths and the rotation a checkpoint states");
    require(plan.weights().text.layers.size() == kLayers,
            "every layer of the release is bound");
}

void a_conditional_generation_checkpoint_loads_through_the_plan() {
    CheckpointedRelease loaded("nested.gguf", "nested-checkpoint",
                               conditional_generation_config());
    adopt_gguf_plan(loaded.reader, loaded.options);

    const auto& config = loaded.reader.directory().component("text").config;
    require(config.at("architectures") == Json::array({"Qwen3_5ForCausalLM"}),
            "a ConditionalGeneration checkpoint is the same text model one level down");
    require(config.at("tie_word_embeddings") == true,
            "and the wrapper's tie_word_embeddings is the head's answer when the text block states "
            "none");
    require(config.contains("rms_norm_eps") && config.at("rms_norm_eps").get<float>() == 1e-6F,
            "a checkpoint that states no norm epsilon takes the converter's default");
    require(loaded.reader.directory().bindings.contains("text/output_head"),
            "a tied head is the table, so the plan binds the head a checkpoint does not store");

    const auto plan = models::qwen3_5::plan_load(loaded.reader, loaded.options, loaded.release, {});
    require(plan.config().text.tie_word_embeddings && plan.config().text.hidden_size == kHidden,
            "and the loader reads the same head and width the plan did");
    require(plan.resources().public_token_count == kFixtureTokenCount &&
                plan.resources().tokenizer != nullptr,
            "the release's tokenizer still arrives beside the config that named the model");
}

// The values this model's mathematics fixes. A checkpoint that states another one is not this model
// with a different default: it is a different model, and reading its bytes as this one would compute
// something the checkpoint never meant.
void the_checkpoint_values_this_model_fixes_are_refused() {
    Loaded loaded("fixed.gguf");
    const auto refused = [&](const Json& config, std::string_view names) {
        const auto text = throws([&] { (void) plan_dense_gguf(loaded.reader, config.dump()); });
        require(text.find(names) != std::string::npos,
                ("expected a refusal naming " + std::string(names) + ", got: " + text).c_str());
    };
    {
        auto config     = flat_checkpoint_config();
        config["hidden_act"] = "gelu";
        refused(config, "hidden_act");
    }
    {
        auto config           = flat_checkpoint_config();
        config["attention_bias"] = true;
        refused(config, "attention_bias");
    }
    {
        auto config             = flat_checkpoint_config();
        config["attn_output_gate"] = false;
        refused(config, "attn_output_gate");
    }
    {
        auto config              = flat_checkpoint_config();
        config["mamba_ssm_dtype"] = "bfloat16";
        refused(config, "mamba_ssm_dtype");
    }
    {
        auto config                                = flat_checkpoint_config();
        config["rope_parameters"]["mrope_interleaved"] = false;
        refused(config, "mrope_interleaved");
    }
    {
        // A scaled rotation is a different position for every token, which is not a rounding: the
        // converter refuses it and so does the plan.
        auto config                     = flat_checkpoint_config();
        config["rope_parameters"]["factor"] = 2.0;
        refused(config, "scaled RoPE");
    }
    {
        auto config                         = flat_checkpoint_config();
        config["rope_parameters"]["rope_type"] = "linear";
        refused(config, "rope_type");
    }
    {
        auto config            = flat_checkpoint_config();
        config["architectures"] = Json::array({"Qwen3ForCausalLM"});
        refused(config, "Qwen3ForCausalLM");
    }
    {
        CheckpointedRelease conditional("unknown-arch.gguf", "unknown-arch-checkpoint",
                                        conditional_generation_config());
        auto config                       = conditional_generation_config();
        config["architectures"]           = Json::array({"Qwen3_5ForCausalLM"});
        config["text_config"]             = Json::array(); // a text_config that is not an object
        const auto text = throws(
            [&] { (void) plan_dense_gguf(conditional.reader, config.dump()); });
        require(text.find("text_config") != std::string::npos,
                "a text_config that is not an object is named rather than read as fields");
    }
}

// Metadata that states zero where a count would be divided by. Each is refused before the arithmetic
// that would use it: a divide by zero is a crash inside a load, where the answer a reader needs is a
// message about the file.
void zero_is_refused_before_it_is_divided_by() {
    {
        // A release whose interval is zero describes no pattern at all.
        Scratch scratch;
        Reader reader(write_release(scratch, "interval0.gguf", {}, {}, 0));
        const auto text = throws([&] { (void) plan_dense_gguf(reader, dense_config({})); });
        require(text.find("full_attention_interval") != std::string::npos,
                "an interval of zero is refused by name instead of dividing a layer number by it");
    }
    {
        // A table of no rows has no row width to append padding at, and no row to keep.
        Scratch scratch;
        std::vector<Matrix> matrices;
        Matrix embedding{};
        for (const auto& matrix : kRelease) {
            if (std::string_view{matrix.name} == "token_embd.weight") {
                embedding = matrix;
                continue;
            }
            matrices.push_back(matrix);
        }
        // The table of no rows goes last, past every tensor that has rows: a zero-length range at the
        // data section's first byte would begin inside whichever tensor the writer put there.
        embedding.rows        = 0;
        embedding.data_offset = 1u << 20;
        matrices.push_back(embedding);
        Reader reader(write_matrices(scratch, "no-rows.gguf", matrices));
        const auto text = throws([&] { (void) plan_dense_gguf(reader, dense_config({})); });
        require(text.find("token_embd.weight") != std::string::npos &&
                    text.find("no rows") != std::string::npos,
                "a table of no rows is refused by name instead of taking its row width from zero");
    }
    {
        // The entry's padding, as the artifact layer computes it: a padded table and a source that
        // holds no rows. The row width it copies at is the source's own, so it is refused by name
        // rather than taken from a division by zero.
        const TensorObject table{.id     = "token_embd.weight#pad_rows",
                                 .shape  = {kVocab, kHidden},
                                 .format = "gguf_q8_0",
                                 .layout = "gguf_blocks_v1",
                                 .bytes  = kVocab * q8_row_bytes(kHidden)};
        const TensorObject empty{.id     = "empty.weight",
                                 .shape  = {0, kHidden},
                                 .format = "gguf_q8_0",
                                 .layout = "gguf_blocks_v1",
                                 .bytes  = 0};
        const auto text = throws(
            [&] { (void) derive_bytes(table, empty, {}, DerivedTransform::PadRows, {}); });
        require(text.find("no rows at all") != std::string::npos,
                "padding a table whose source holds no rows is refused by name instead of dividing "
                "by that row count");
    }
}

// The end of the road for a routed release: the loader's own `plan_load`. A plan can name an expert
// and state its Use; only the loader decides whether that name is one it reads, at the shape its
// config implies, under the residency the run asked for. So this check belongs to the loader: it is
// `bind_moe` meeting a release it was never written against.
void a_moe_release_loads_as_a_model() {
    Scratch scratch;
    const auto release  = write_matrices(scratch, "moe-complete.gguf", moe_matrices());
    const auto hf       = scratch / "moe-checkpoint";
    const auto released = file_bytes(release);
    std::filesystem::create_directories(hf);
    {
        std::ofstream out(hf / "config.json", std::ios::binary);
        out << dense_config(Checkpoint{.moe = true});
    }
    write_frontend_files(hf);

    models::LoadOptions options;
    options.gguf_hf_dir = hf;

    Reader reader(release, {}, gguf_sidecar_options(options));
    adopt_gguf_plan(reader, options);
    const auto plan = models::qwen3_5::plan_load(reader, options, release, {});

    const auto* moe = std::get_if<models::qwen3_5::MoeConfig>(&plan.config().text.ffn);
    require(moe && moe->num_experts == kExperts &&
                moe->moe_intermediate_size == kExpertIntermediate &&
                moe->shared_expert_intermediate_size == kSharedIntermediate,
            "the checkpoint's expert widths reach the model's parser, which is what decides how many "
            "rows of a bank each expert is");
    require(plan.weights().text.layers.size() == kLayers,
            "the loader binds a layer for every layer the release holds");
    for (const auto& layer : plan.weights().text.layers) {
        const auto* weights = std::get_if<models::qwen3_5::MoeWeights>(&layer.ffn);
        require(weights && weights->experts.size() == kExperts &&
                    weights->router != models::qwen3_5::WeightId{} &&
                    weights->shared_score != models::qwen3_5::WeightId{} &&
                    weights->shared.gate != models::qwen3_5::WeightId{} &&
                    weights->shared.down != models::qwen3_5::WeightId{},
                "and each block's FFN is the routed one: one set of three weights per expert, the "
                "router, its score, and the shared expert beside them");
        require(!std::holds_alternative<models::qwen3_5::DenseWeights>(layer.ffn),
                "no block of a routed release takes the dense FFN the plan did not bind");
    }
    require(plan.resources().public_token_count == kFixtureTokenCount &&
                plan.resources().tokenizer != nullptr,
            "the release's tokenizer is parsed as the frontend's tokenizer, routed model or not");
    require(!plan.config().mtp && !plan.config().vision.has_value(),
            "a routed text release loads as a text model, and nothing else");

    const auto now = file_bytes(release);
    require(now == released, "loading a routed release leaves every byte of it where it was");
}

// The claim a residency other than `Device` rests on. A host- or disk-resident expert is not a weight
// the entry copies, holds in memory or assembles from pieces: it is one positional read of one shard,
// and if an expert's rows were two ranges -- or a range the catalogue did not name -- the streaming
// path would be reading something else. So the range is asked of `segments()`, its offset is asked of
// the catalogue's own row arithmetic, and its bytes are asked of the file, where every fixture row says
// which row it is.
void a_moe_expert_is_one_range_of_its_shard() {
    Scratch scratch;
    const auto release = write_matrices(scratch, "moe-ranges.gguf", moe_matrices());
    Reader reader(release);
    const auto plan = plan_dense_gguf(reader, dense_config(Checkpoint{.moe = true}));
    reader.adopt_plan(LoadPlan{plan.directory, plan.derived});

    const auto& directory = reader.directory();
    const auto bound      = directory.bindings.find("text/layers/0/moe/experts/1/gate");
    require(bound != directory.bindings.end(), "the second expert of the first block is bound");
    const auto& parts = bound->second.parts;
    require(parts.size() == 1,
            "one expert is one run of the bank, so it is one part: two parts would mean two reads, or "
            "a parent the release does not hold");

    const auto& bank      = directory.tensor(parts.front().object);
    const auto  row_bytes = q8_row_bytes(kHidden);
    // Expert 1 begins where expert 0 ends, in rows and therefore in bytes.
    const std::uint64_t base_row = kExpertIntermediate;
    const std::uint64_t bytes    = kExpertIntermediate * row_bytes;
    const auto ranges = reader.segments(artifact::object_offset(bank) + base_row * row_bytes, bytes);
    require(ranges.size() == 1, "an expert's rows are one positional range of one file");
    const auto& range = ranges.front();
    require(range.bytes == bytes && range.destination_offset == 0,
            "the range covers the expert from its first byte, with nothing split around it");
    require(directory.files.at(range.file_index).path == release.filename().string(),
            "and the file it names is the release, which the entry never copies");
    require(range.file_offset ==
                reader.gguf()->payload_row_offset("blk.0.ffn_gate_exps.weight", base_row, row_bytes),
            "at the offset the catalogue's own row arithmetic gives that bank row -- a bank read from "
            "the wrong expert base would bind the right number of rows and be one read too");

    // The file behind that range, read as the residency would read it: positional, whole, and made of
    // the rows this expert is.
    const auto     on_disk = file_bytes(release);
    const std::size_t at   = static_cast<std::size_t>(range.file_offset);
    require(at + bytes <= on_disk.size(), "the range lies inside the file");
    for (std::uint64_t row = 0; row < kExpertIntermediate; ++row) {
        const auto marker = std::byte(std::uint8_t(base_row + row));
        for (std::uint64_t byte = 0; byte < row_bytes; ++byte) {
            require(on_disk[at + std::ptrdiff_t(row * row_bytes + byte)] == marker,
                    "every byte of the range belongs to one of this expert's own rows");
        }
    }
}

// A control the exporter left in F32 words is the same scale in another width, which is the one
// difference a host computation undoes exactly. It used to be refused by name.
void a_control_in_another_width_arrives_as_the_words_the_engine_reads() {
    Scratch scratch;
    const auto release = write_release(scratch, "another-width.gguf", {},
                                       {Retype{"blk.0.ssm_alpha.weight", kF32, 4}});
    Reader reader(release);
    const auto plan = plan_dense_gguf(reader, dense_config(Checkpoint{}));
    require(plan.deferred.empty(),
            "a control stored in another width of words is computed rather than refused -- only a "
            "quantised control has no words to cast");
    reader.adopt_plan(LoadPlan{plan.directory, plan.derived});

    const auto& directory = reader.directory();
    const auto bound      = directory.bindings.find("text/layers/0/gdn/a_projection");
    require(bound != directory.bindings.end(), "the control is bound under the name the loader reads");
    require(bound->second.parts.size() == 1, "and it is one whole object to the Binder");
    const auto handle = bound->second.parts.front().object;
    require(reader.derived(handle), "which is the entry's own computation, not a byte of the release");

    // Every F32 word of the release, rounded the way torch rounds to BF16 -- restated here rather than
    // reused from the artifact layer, because a computed weight with the right shape and someone else's
    // values passes every shape check there is.
    const auto source   = reader.read_object(reader.find("blk.0.ssm_alpha.weight"));
    const auto produced = reader.read_object(handle);
    require(produced.size() == source.size() / 2, "a BF16 control is half the bytes of an F32 one");
    for (std::size_t element = 0; element * 2 < produced.size(); ++element) {
        float stored = 0.0f;
        std::memcpy(&stored, source.data() + std::ptrdiff_t(element * 4), sizeof(stored));
        require(bf16_at(produced, element) == as_bf16(stored),
                "the cast preserves the value and changes only its width");
    }
    // The release keeps the width it came with: nothing here touched a byte of it.
    const auto kept = reader.read_object(reader.find("blk.0.ssm_alpha.weight"));
    require(kept == source, "and the release still holds its F32 words");
}


// A condensed vocabulary stores the tokens that exist; the rows between its last row and the model's
// index space are zeros no selection of stored elements can state. Padded, the table keeps the format it
// was stored in, so every row that does exist stays one positional read of the shard.
void a_condensed_vocabulary_is_padded_to_the_rows_the_model_indexes() {
    Scratch scratch;
    constexpr std::uint64_t kStoredRows = kVocab - 32;
    std::vector<Matrix> matrices(std::begin(kRelease), std::end(kRelease));
    for (auto& matrix : matrices) {
        if (std::string_view{matrix.name} == "token_embd.weight") { matrix.rows = kStoredRows; }
    }
    const auto release = write_matrices(scratch, "condensed.gguf", matrices);
    Reader reader(release);
    const auto plan = plan_dense_gguf(reader, dense_config(Checkpoint{}));
    require(plan.deferred.empty(),
            "a release that stops short of the model's index space is padded rather than refused: the "
            "rows between are zeros the file never held, not a different model");
    reader.adopt_plan(LoadPlan{plan.directory, plan.derived});

    const auto& directory = reader.directory();
    const auto bound      = directory.bindings.find("text/token_embedding");
    require(bound != directory.bindings.end(), "the table is bound");
    const auto handle = bound->second.parts.front().object;
    require(reader.derived(handle), "and the parameter is the padded copy, not the stored table");
    const auto& produced = directory.tensor(handle);
    require(produced.shape == artifact::Shape{kVocab, kHidden},
            "the table the model reads has the rows the model indexes");
    require(produced.format == "gguf_q8_0" && produced.layout == "gguf_blocks_v1",
            "and it is still a table in the format the release stores it in: which rows exist is a "
            "different question from what a row is");

    const auto bytes   = reader.read_object(handle);
    const auto source  = reader.find("token_embd.weight");
    const auto stored  = reader.read_object(source);
    // The row width the *entry* sees, which is the unit the padding is appended in: a Q8_0 block is 32
    // quantised columns in 34 bytes (32 quants and an F16 scale), so a 64-column row is 68 bytes. The
    // fixture's marker-row helper -- 17 bytes per block -- is a fill width and not a byte count, and using
    // it here would leave a check that passes on a table half the size it claims. Deriving the width from
    // the stored object is the only honest way to state the claim: the padding is measured in the same
    // units the release's own rows are.
    const auto stored_rows = reader.directory().tensor(source).shape[0];
    const auto row_bytes   = stored.size() / stored_rows;
    require(stored_rows == kStoredRows && row_bytes == kHidden / 32 * 34,
            "the release holds the rows the fixture wrote, at the width a Q8_0 row of this many columns "
            "has");
    require(bytes.size() == produced.bytes,
            "the padded table is as large as the entry declared it, which `pad_rows` refuses unless it "
            "is the source's rows plus whole padding rows at the source's own row width");
    require(produced.bytes == stored.size() + (kVocab - stored_rows) * row_bytes,
            "and that declaration is the release's rows plus the rows the model indexes and the release "
            "never stored, at the release's own row width");
    require(std::equal(stored.begin(), stored.end(), bytes.begin()),
            "the rows the release holds arrive byte for byte, from the file");
    for (std::size_t byte = stored.size(); byte < bytes.size(); ++byte) {
        require(bytes[byte] == std::byte{},
                "a padding row is zero bytes: a zero F16 scale and zero quants decode to zero, and so "
                "does a zero word, which is why one fill serves every format this layer stores");
    }
}

} // namespace


int main() {
    try {
        binds_what_a_gguf_already_holds();
        computes_what_a_release_stores_in_another_form();
        a_cached_weight_is_the_same_weight();
        a_same_layout_release_with_other_values_misses_the_cache();
        a_moe_release_binds_each_expert_to_its_rows();
        a_moe_release_loads_as_a_model();
        a_moe_expert_is_one_range_of_its_shard();
        a_control_in_another_width_arrives_as_the_words_the_engine_reads();
        a_condensed_vocabulary_is_padded_to_the_rows_the_model_indexes();
        the_loader_opens_a_release();
        a_release_with_its_files_becomes_a_model();
        native_and_hf_loading_are_equivalent();
        a_flat_checkpoint_config_loads_through_the_plan();
        a_conditional_generation_checkpoint_loads_through_the_plan();
        the_checkpoint_values_this_model_fixes_are_refused();
        zero_is_refused_before_it_is_divided_by();
        the_release_states_the_layer_pattern();
        disagreements_are_refused();
        partial_weights_are_named_not_bound();
        a_plan_bringing_bytes_or_lies_is_refused();
        std::cout << "gguf dense plan checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
