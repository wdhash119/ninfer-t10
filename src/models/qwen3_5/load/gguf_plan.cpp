#include "models/qwen3_5/load/gguf_plan.h"
#include "models/qwen3_5/load/gguf_native.h"

#include "artifact/gguf_catalog.h"
#include "artifact/sidecar.h"
#include "core/weight_view.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::loading {
namespace {

using artifact::ActivationPolicy;
using artifact::ArtifactError;
using artifact::Binding;
using artifact::Component;
using artifact::DerivedChannels;
using artifact::DerivedObject;
using artifact::DerivedTransform;
using artifact::derived_transform_name;
using artifact::GgmlType;
using artifact::GgufCatalog;
using artifact::GgufTensor;
using artifact::Json;
using artifact::ObjectHandle;
using artifact::Part;
using artifact::TensorObject;
using artifact::Use;

[[noreturn]] void refuse(std::string message) { throw ArtifactError(std::move(message)); }

std::uint64_t field(const Json& config, std::string_view name) {
    if (!config.contains(name)) { refuse("dense GGUF plan: the config lacks " + std::string(name)); }
    return artifact::require_u64(config.at(name), name, true);
}

// The checkpoint config, as the text config an artifact states.
//
// A checkpoint's `config.json` is a Hugging Face config and the loader reads the canonical text config
// that an artifact carries. `tools/convert/qwen3_5.py: text_config` is the semantic authority for the
// difference, and this restates that mapping: which architectures name this family, that a multimodal
// checkpoint nests the text fields one level down, which values a checkpoint may leave out, and which
// of them are refusals rather than fields -- a checkpoint whose activation is not SiLU, whose attention
// carries a bias or whose output gate is absent describes mathematics this model does not implement,
// and reading it as if it did would compute a different model from the same bytes.
//
// What the release states and a config cannot is the layer pattern: a checkpoint that carries no
// `layer_types` gets the pattern of the interval its exporter recorded, because the release's own
// tensors are what the plan binds either way and the loader's parser requires a pattern.

// `_fixed`: a field the checkpoint may leave out, and one whose stated value has to be this one.
void fixed_text(const Json& config, std::string_view key, std::string_view want,
                std::string_view label) {
    if (!config.contains(key)) { return; }
    const auto& value = config.at(key);
    if (!value.is_string() || value.get<std::string>() != want) {
        refuse("dense GGUF plan: " + std::string(label) + "." + std::string(key) + " must be \"" +
               std::string(want) + "\", and the checkpoint states " + value.dump() +
               ", which this model's mathematics does not implement");
    }
}

void fixed_flag(const Json& config, std::string_view key, bool want, std::string_view label) {
    if (!config.contains(key)) { return; }
    const auto& value = config.at(key);
    if (!value.is_boolean() || value.get<bool>() != want) {
        refuse("dense GGUF plan: " + std::string(label) + "." + std::string(key) + " must be " +
               (want ? "true" : "false") + ", and the checkpoint states " + value.dump());
    }
}

// `_positive`: a positive integer, and a real value written where an integer belongs is another
// config rather than a rounded one.
std::uint64_t positive_field(const Json& config, std::string_view key, std::string_view label) {
    if (!config.contains(key)) {
        refuse("dense GGUF plan: the checkpoint config lacks " + std::string(label) + "." +
               std::string(key));
    }
    return artifact::require_u64(config.at(key),
                                 std::string(label) + "." + std::string(key), true);
}

// `_f32`: a real value that is positive, finite and representable in single precision, which is the
// width the loader reads it at. The result is that width's value, so the config the plan carries
// holds the number the model will use and not one it will round again.
double f32_field(const Json& value, std::string_view label) {
    if (!value.is_number()) { refuse("dense GGUF plan: " + std::string(label) + " must be a real value"); }
    const double given    = value.get<double>();
    const float narrowed = static_cast<float>(given);
    if (!std::isfinite(given) || !std::isfinite(narrowed) || narrowed <= 0) {
        refuse("dense GGUF plan: " + std::string(label) + " must be positive finite F32");
    }
    return double(narrowed);
}

// `_rope_source`: `rope_scaling` and `rope_parameters` are two spellings of one set of rotation
// parameters, and a checkpoint may carry either or both. The keys a scaled rotation would use are
// refused rather than merged: this model rotates at one theta, and a factor would change every
// position it computes.
Json rope_source(const Json& raw, std::string_view label) {
    Json rope = Json::object();
    for (const auto* name : {"rope_scaling", "rope_parameters"}) {
        if (!raw.contains(name)) { continue; }
        const auto& value = raw.at(name);
        if (value.is_null()) { continue; }
        if (!value.is_object()) {
            refuse("dense GGUF plan: " + std::string(label) + "." + name + " must be an object");
        }
        for (const auto* alias : {"type", "rope_type"}) {
            fixed_text(value, alias, "default", std::string(label) + "." + name);
        }
        if (value.contains("factor") && f32_field(value.at("factor"), "factor") != 1.0) {
            refuse("dense GGUF plan: " + std::string(label) + " states a scaled RoPE (factor " +
                   value.at("factor").dump() + "), and this model rotates at one theta");
        }
        for (const auto& [key, item] : value.items()) {
            if (rope.contains(key) && rope.at(key) != item) {
                refuse("dense GGUF plan: " + std::string(label) + " states two values for the RoPE "
                       "field " + key);
            }
            rope[key] = item;
        }
    }
    return rope;
}

// A rotation parameter from either spelling, or the default the converter applies when neither states
// it.
double rope_real(const Json& rope, const Json& raw, std::string_view key, double defaulted,
                 std::string_view label) {
    if (rope.contains(key)) { return f32_field(rope.at(key), label); }
    if (raw.contains(key)) { return f32_field(raw.at(key), label); }
    return defaulted;
}

// The three axes' widths, which say how a position's three coordinates share the rotated pairs.
Json mrope_sections(const Json& rope, std::string_view label) {
    const auto found = rope.find("mrope_section");
    if (found == rope.end() || !found->is_array() || found->size() != 3) {
        refuse("dense GGUF plan: " + std::string(label) + " must state mrope_section as three widths, "
               "the axes a Qwen3.5 position is encoded on");
    }
    Json sections = Json::array();
    for (const auto& value : *found) {
        sections.push_back(artifact::require_u64(value, std::string(label) + ".mrope_section", false));
    }
    return sections;
}

Json normalize_checkpoint_config(const Json& source, const GgufCatalog& catalog) {
    std::string architecture;
    if (const auto found = source.find("architectures");
        found != source.end() && found->is_array() && found->size() == 1 &&
        (*found)[0].is_string()) {
        architecture = (*found)[0].get<std::string>();
    } else {
        refuse("dense GGUF plan: the checkpoint config's architectures must name one implementation");
    }
    bool moe = false;
    if (architecture == "Qwen3_5MoeForCausalLM" ||
        architecture == "Qwen3_5MoeForConditionalGeneration") {
        moe = true;
    } else if (architecture != "Qwen3_5ForCausalLM" &&
               architecture != "Qwen3_5ForConditionalGeneration") {
        refuse("dense GGUF plan: this plan reads a Qwen3.5 checkpoint (Qwen3_5ForCausalLM, "
               "Qwen3_5ForConditionalGeneration, Qwen3_5MoeForCausalLM or "
               "Qwen3_5MoeForConditionalGeneration); the config says '" + architecture + "'");
    }

    // A multimodal checkpoint nests the text model's fields one level down, and its own
    // `tie_word_embeddings` is the answer for the head when the text block does not restate it.
    const Json& raw = source.contains("text_config") ? source.at("text_config") : source;
    if (!raw.is_object()) { refuse("dense GGUF plan: the checkpoint's text_config is not an object"); }

    // The values this model's mathematics fixes, which a checkpoint names only to disagree with.
    fixed_text(raw, "hidden_act", "silu", "text");
    fixed_flag(raw, "attention_bias", false, "text");
    fixed_flag(raw, "attn_output_gate", true, "text");

    Json text             = Json::object();
    text["architectures"] = Json::array({moe ? "Qwen3_5MoeForCausalLM" : "Qwen3_5ForCausalLM"});
    text["model_type"]    = moe ? "qwen3_5_moe_text" : "qwen3_5_text";
    text["hidden_size"]   = positive_field(raw, "hidden_size", "text");
    text["vocab_size"]    = positive_field(raw, "vocab_size", "text");
    const auto layers     = positive_field(raw, "num_hidden_layers", "text");
    text["num_hidden_layers"]       = layers;
    text["max_position_embeddings"] = positive_field(raw, "max_position_embeddings", "text");

    // The head: the text block's answer, then the release wrapper's, then untied. A checkpoint that
    // states it at either level has stated a boolean, and one that states neither has stated nothing.
    bool tied = false;
    const Json* stated_tie = nullptr;
    if (raw.contains("tie_word_embeddings")) {
        stated_tie = &raw.at("tie_word_embeddings");
    } else if (source.contains("tie_word_embeddings")) {
        stated_tie = &source.at("tie_word_embeddings");
    }
    if (stated_tie != nullptr) {
        if (!stated_tie->is_boolean()) {
            refuse("dense GGUF plan: text.tie_word_embeddings must be boolean");
        }
        tied = stated_tie->get<bool>();
    }
    text["tie_word_embeddings"] = tied;
    text["rms_norm_eps"] = raw.contains("rms_norm_eps")
                               ? f32_field(raw.at("rms_norm_eps"), "text.rms_norm_eps")
                               : double(1.0e-6F);

    // The pattern. A checkpoint may state it; when it does not, the release's own interval is the
    // pattern, because that is what its exporter wrote its tensors as. A checkpoint that states the
    // interval itself has to agree with the release it came with, or the two describe two models.
    Json pattern = Json::array();
    if (raw.contains("layer_types") && !raw.at("layer_types").is_null()) {
        const auto& stated = raw.at("layer_types");
        if (!stated.is_array() || stated.size() != layers) {
            refuse("dense GGUF plan: text.layer_types must describe every one of the " +
                   std::to_string(layers) + " blocks");
        }
        for (const auto& kind : stated) {
            if (!kind.is_string() || (kind.get<std::string>() != "full_attention" &&
                                      kind.get<std::string>() != "linear_attention")) {
                refuse("dense GGUF plan: text.layer_types names a mixer no Qwen3.5 block implements: " +
                       kind.dump());
            }
            pattern.push_back(kind);
        }
    } else {
        const auto interval = catalog.cardinal("qwen35.full_attention_interval");
        if (!interval || *interval == 0) {
            refuse("dense GGUF plan: the checkpoint states no layer_types and the release states no "
                   "usable qwen35.full_attention_interval, so which blocks run attention and which run "
                   "a GDN mixer is not knowable");
        }
        if (raw.contains("full_attention_interval")) {
            const auto stated = positive_field(raw, "full_attention_interval", "text");
            if (stated != *interval) {
                refuse("dense GGUF plan: the checkpoint's full_attention_interval is " +
                       std::to_string(stated) + ", and the release states " +
                       std::to_string(*interval));
            }
        }
        for (std::uint64_t layer = 0; layer < layers; ++layer) {
            pattern.push_back((layer + 1) % *interval == 0 ? "full_attention" : "linear_attention");
        }
    }
    bool any_full = false, any_linear = false;
    for (const auto& kind : pattern) {
        if (kind == "full_attention") {
            any_full = true;
        } else {
            any_linear = true;
        }
    }
    text["layer_types"] = std::move(pattern);

    if (any_full) {
        for (const auto* key : {"num_attention_heads", "num_key_value_heads", "head_dim"}) {
            text[key] = positive_field(raw, key, "text");
        }
        if (text.at("num_attention_heads").get<std::uint64_t>() %
            text.at("num_key_value_heads").get<std::uint64_t>()) {
            refuse("dense GGUF plan: text attention heads must be a whole number of KV heads");
        }
        Json rope = rope_source(raw, "text");
        fixed_flag(rope, "mrope_interleaved", true, "text.rope_parameters");
        // The rotation's own widths are the internal schema's business, so the loader's parser checks
        // them once: this supplies the three fields it reads and the defaults the converter applies.
        text["rope_parameters"] =
            Json{{"rope_theta", rope_real(rope, raw, "rope_theta", 10000000.0, "rope_theta")},
                 {"partial_rotary_factor",
                  rope_real(rope, raw, "partial_rotary_factor", 0.25, "partial_rotary_factor")},
                 {"mrope_section", mrope_sections(rope, "text.rope_parameters")}};
    }
    if (any_linear) {
        fixed_text(raw, "mamba_ssm_dtype", "float32", "text");
        for (const auto* key : {"linear_num_key_heads", "linear_key_head_dim",
                                "linear_num_value_heads", "linear_value_head_dim",
                                "linear_conv_kernel_dim"}) {
            text[key] = positive_field(raw, key, "text");
        }
        if (text.at("linear_num_value_heads").get<std::uint64_t>() %
            text.at("linear_num_key_heads").get<std::uint64_t>()) {
            refuse("dense GGUF plan: text linear value heads must be a whole number of key heads");
        }
    }

    if (moe) {
        for (const auto* key : {"num_experts", "num_experts_per_tok", "moe_intermediate_size",
                                "shared_expert_intermediate_size"}) {
            text[key] = positive_field(raw, key, "text");
        }
        if (text.at("num_experts_per_tok").get<std::uint64_t>() >
            text.at("num_experts").get<std::uint64_t>()) {
            refuse("dense GGUF plan: text selects more experts a token than the checkpoint has");
        }
    } else {
        // A Dense checkpoint states its FFN width here; a routed one states it per expert, and the
        // loader's parser refuses to see both.
        text["intermediate_size"] = positive_field(raw, "intermediate_size", "text");
    }
    return text;
}

// The widths every row of the release is written against. The config owns them, and the release's own
// metadata is checked against them afterwards: a checkpoint paired with the wrong release otherwise
// reads the right bytes in the wrong order, which no single weight read can notice.
struct Geometry {
    std::uint64_t hidden = 0, vocabulary = 0, layers = 0, intermediate = 0;
    std::uint64_t attention_heads = 0, kv_heads = 0, attention_dim = 0;
    std::uint64_t gdn_key_heads = 0, gdn_value_heads = 0, gdn_head_dim = 0, taps = 0;
    // Which stored layers run full attention rather than a GDN mixer, in stored order.
    std::vector<bool> full_attention;
    bool tied = false;

    [[nodiscard]] std::uint64_t query_rows() const noexcept {
        return artifact::checked_mul(attention_heads, attention_dim, "query rows");
    }
    [[nodiscard]] std::uint64_t kv_rows() const noexcept {
        return artifact::checked_mul(kv_heads, attention_dim, "kv rows");
    }
    [[nodiscard]] std::uint64_t key_dim() const noexcept {
        return artifact::checked_mul(gdn_key_heads, gdn_head_dim, "GDN key rows");
    }
    [[nodiscard]] std::uint64_t value_dim() const noexcept {
        return artifact::checked_mul(gdn_value_heads, gdn_head_dim, "GDN value rows");
    }
    // Rows of `attn_qkv.weight`: a key projection, a second key projection, then the value
    // projection, its rows tiled by value head.
    [[nodiscard]] std::uint64_t qkv_rows() const noexcept {
        return artifact::checked_add(2 * key_dim() + value_dim(), 0, "GDN qkv rows");
    }
    [[nodiscard]] bool value_heads_tiled() const noexcept {
        return gdn_value_heads != gdn_key_heads;
    }
    // The release's stored head for logical value head `head`, which is how the exporter interleaves
    // them and how the grouped order the Engine reads picks them back out.
    [[nodiscard]] std::uint64_t stored_value_head(std::uint64_t head) const noexcept {
        const auto per_key = gdn_value_heads / gdn_key_heads;
        return (head % per_key) * gdn_key_heads + head / per_key;
    }

    // A Mixture-of-Experts release: the loader reads one parameter per expert, and the release holds
    // each expert's rows in one bank, expert after expert.
    bool moe = false;
    std::uint64_t experts             = 0;
    std::uint64_t expert_intermediate = 0;
    std::uint64_t shared_intermediate = 0;
};

Geometry read_geometry(const Json& config, const GgufCatalog& catalog) {
    Geometry geometry;
    geometry.hidden           = field(config, "hidden_size");
    geometry.vocabulary       = field(config, "vocab_size");
    geometry.layers           = field(config, "num_hidden_layers");
    // A MoE checkpoint states its FFN widths per expert and carries no Dense `intermediate_size` at
    // all -- the loader's config parser refuses one -- so the field is read when it is there and is
    // zero when it is not, rather than demanded of a checkpoint that has experts.
    geometry.intermediate     = config.contains("intermediate_size") ? field(config, "intermediate_size")
                                                                    : 0;
    // The normalization above always states this, from the checkpoint's own answer or its default.
    geometry.tied = config.at("tie_word_embeddings").get<bool>();

    // The layer pattern against the release's own interval, before any mixer's widths are demanded:
    // a checkpoint whose pattern and release disagree is saying something about which blocks store
    // what, and that is the answer a reader needs rather than the first width the pattern omits. The
    // config always states a pattern -- a checkpoint that stated none was given this interval's in
    // `normalize_checkpoint_config` -- so what is checked here is whether a stated one agrees.
    const auto interval = catalog.cardinal("qwen35.full_attention_interval");
    if (!interval) {
        refuse("dense GGUF plan: the release states no qwen35.full_attention_interval, so which "
               "blocks are attention and which are GDN is not knowable");
    }
    // Zero is a stated value that describes no pattern, and `layer % 0` is not a question to ask it.
    if (*interval == 0) {
        refuse("dense GGUF plan: the release states a qwen35.full_attention_interval of 0, which "
               "describes no layer pattern");
    }
    const auto& pattern = config.at("layer_types");
    if (!pattern.is_array() || pattern.size() != geometry.layers) {
        refuse("dense GGUF plan: the config's layer_types must describe every one of the " +
               std::to_string(geometry.layers) + " blocks");
    }
    geometry.full_attention.resize(geometry.layers);
    for (std::uint64_t layer = 0; layer < geometry.layers; ++layer) {
        const auto& kind = pattern[layer];
        if (kind != "full_attention" && kind != "linear_attention") {
            refuse("dense GGUF plan: layer " + std::to_string(layer) +
                   " has a layer_type no Qwen3.5 mixer implements");
        }
        geometry.full_attention[layer] = kind == "full_attention";
        if (geometry.full_attention[layer] != ((layer + 1) % *interval == 0)) {
            refuse("dense GGUF plan: layer " + std::to_string(layer) +
                   "'s mixer differs from the release's full_attention_interval of " +
                   std::to_string(*interval));
        }
    }

    geometry.attention_heads  = field(config, "num_attention_heads");
    geometry.kv_heads         = field(config, "num_key_value_heads");
    geometry.attention_dim    = field(config, "head_dim");
    for (const auto* name : {"linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                             "linear_value_head_dim", "linear_conv_kernel_dim"}) {
        if (!config.contains(name)) {
            refuse("dense GGUF plan: this release runs GDN mixers, and the config lacks " +
                   std::string(name));
        }
    }
    geometry.gdn_key_heads   = field(config, "linear_num_key_heads");
    geometry.gdn_value_heads = field(config, "linear_num_value_heads");
    geometry.gdn_head_dim    = field(config, "linear_key_head_dim");
    if (field(config, "linear_value_head_dim") != geometry.gdn_head_dim) {
        refuse("dense GGUF plan: a GDN key head and a value head are the same width, and this "
               "config's differ");
    }
    geometry.taps = field(config, "linear_conv_kernel_dim");
    if (geometry.gdn_value_heads % geometry.gdn_key_heads) {
        refuse("dense GGUF plan: GDN value heads must be a whole number of key heads");
    }

    // A MoE release differs from a dense one in one structural way: the FFN of a block is a bank per
    // projection, each expert's rows following the previous expert's. The widths come from the config,
    // as every width does. The release's own expert metadata is consulted in `check_against_release`,
    // and only where it speaks: no exporter in this tree writes a `qwen35` MoE release, so a key
    // spelling it never used is not a reason to refuse a real file.
    if (config.contains("num_experts") && field(config, "num_experts") > 1) {
        geometry.moe                 = true;
        geometry.experts             = field(config, "num_experts");
        geometry.expert_intermediate = field(config, "moe_intermediate_size");
        if (!config.contains("shared_expert_intermediate_size")) {
            refuse("dense GGUF plan: the config has experts but states no "
                   "shared_expert_intermediate_size, and the loader binds a shared expert anyway");
        }
        geometry.shared_intermediate = field(config, "shared_expert_intermediate_size");
        if (!geometry.expert_intermediate || !geometry.shared_intermediate) {
            refuse("dense GGUF plan: an intermediate size of zero describes no expert");
        }
    } else if (!geometry.intermediate) {
        refuse("dense GGUF plan: the config states no intermediate_size, and a release without experts "
               "has a Dense FFN to bind");
    }

    return geometry;
}

void check_against_release(const Geometry& geometry, const GgufCatalog& catalog) {
    if (catalog.architecture() != "qwen35") {
        refuse("dense GGUF plan: this plan reads a dense Qwen3.5 release "
               "(general.architecture qwen35); the file says '" + catalog.architecture() + "'");
    }
    struct Expectation {
        const char* key;
        std::uint64_t want;
    };
    // The names the release uses for these widths, from `expected_header` of
    // tools/convert/dense_geometry.py.
    const Expectation expectations[] = {
        {"qwen35.block_count", geometry.layers},
        {"qwen35.embedding_length", geometry.hidden},
        {"qwen35.feed_forward_length", geometry.intermediate},
        {"qwen35.attention.head_count", geometry.attention_heads},
        {"qwen35.attention.head_count_kv", geometry.kv_heads},
        {"qwen35.attention.key_length", geometry.attention_dim},
        {"qwen35.attention.value_length", geometry.attention_dim},
        {"qwen35.ssm.group_count", geometry.gdn_key_heads},
        {"qwen35.ssm.time_step_rank", geometry.gdn_value_heads},
        {"qwen35.ssm.state_size", geometry.gdn_head_dim},
        {"qwen35.ssm.inner_size", geometry.value_dim()},
        {"qwen35.ssm.conv_kernel", geometry.taps},
    };
    for (const auto& want : expectations) {
        if (geometry.moe && std::string_view{want.key} == "qwen35.feed_forward_length") {
            // The Dense FFN width. A MoE release states its FFN width per expert instead, and a
            // checkpoint of that shape has no field this key could be compared with -- while its
            // expert widths are cross-checked below where the release states them.
            continue;
        }
        const auto stated = catalog.cardinal(want.key);
        if (!stated) { refuse("dense GGUF plan: the release states no " + std::string(want.key)); }
        if (*stated != want.want) {
            refuse(std::string("dense GGUF plan: ") + want.key + " is " + std::to_string(*stated) +
                   ", and the config says " + std::to_string(want.want));
        }
    }
    if (geometry.moe) {
        // Cross-checked only where the release speaks. `expert_count` and its two widths are names
        // this tree's exporters have written under other architectures only (`qwen4exp.`,
        // `deepseek41.`), so their absence here is a gap in this tree's vocabulary rather than a
        // defect of the release -- while a stated number that disagrees with the config would bind an
        // expert out of its bank, and that is worth refusing over.
        const Expectation optional[] = {
            {"qwen35.expert_count", geometry.experts},
            {"qwen35.expert_feed_forward_length", geometry.expert_intermediate},
            {"qwen35.expert_shared_feed_forward_length", geometry.shared_intermediate},
        };
        for (const auto& want : optional) {
            const auto stated = catalog.cardinal(want.key);
            if (stated && *stated != want.want) {
                refuse(std::string("dense GGUF plan: ") + want.key + " is " +
                       std::to_string(*stated) + ", and the config says " +
                       std::to_string(want.want));
            }
        }
    }
}

// A plan under construction: the parameters it can express, the release's tensors it has accounted
// for, and the ones it has had to leave for a derivation.
class Plan {
public:
    Plan(const Directory& entry, const GgufCatalog& catalog) : entry_(entry), catalog_(catalog) {}

    // A parameter the release holds in one piece, in the order the model reads it.
    void whole(std::string parameter, std::string_view tensor) {
        const auto handle = object(tensor);
        const std::vector<std::pair<std::uint64_t, std::uint64_t>> whole_run{{0, elements(handle)}};
        runs(std::move(parameter), handle, whole_run);
    }

    // A parameter assembled from runs of one object's rows, in the order given. This is how the
    // exporter's row conventions are undone without moving a byte: query and gate are per-head runs
    // of one interleaved matrix, and tiled value heads are the same runs listed in the grouped order.
    void row_runs(std::string parameter, std::string_view tensor,
                  const std::vector<std::pair<std::uint64_t, std::uint64_t>>& rows,
                  std::uint64_t columns) {
        const auto handle = object(tensor);
        std::vector<std::pair<std::uint64_t, std::uint64_t>> elements;
        elements.reserve(rows.size());
        for (const auto [begin, count] : rows) {
            elements.emplace_back(artifact::checked_mul(begin, columns, "row begin"),
                                  artifact::checked_mul(count, columns, "rows per run"));
        }
        runs(std::move(parameter), handle, elements);
    }

    // The tied head: the same coverage as the table, under the name the sampler reads.
    void alias(std::string parameter, const std::string& source) {
        const auto found = plan_.bindings.find(source);
        if (found == plan_.bindings.end()) {
            refuse("dense GGUF plan: " + parameter + " aliases " + source + ", which is not bound");
        }
        plan_.bindings.emplace(std::move(parameter), found->second);
    }

    // The activation a bound parameter multiplies. `Bindings` refuses a Use that states no policy,
    // so binding a projection obliges the plan to choose the route: a ggml block's rows dequantise
    // for the A8 routes, exactly as the converter's own GGUF recipes record, and words take A16.
    void read_by(std::string parameter, std::string_view input, std::string_view tensor) {
        const auto found  = catalog_.tensors().find(std::string(tensor));
        const bool blocks = found != catalog_.tensors().end() &&
                            !artifact::ggml_block_format(found->second.type).empty();
        Use use{.parameter        = parameter,
                .input           = std::string(input),
                .activation_policy = blocks ? ActivationPolicy::AllowA8 : ActivationPolicy::A16Only};
        plan_.uses.emplace(std::make_pair(std::move(parameter), std::string(input)), std::move(use));
    }

    // A parameter whose values the Engine reads directly: a binding, and no Use, because nothing
    // multiplies it. `Binder` checks the format against the parameter's declared value type.
    void value(std::string parameter, std::string_view tensor) {
        whole(std::move(parameter), tensor);
    }

    // A weight the release stores in another form, and where no selection of rows can say the values
    // the model reads. The object the model reads is computed from the stored object's bytes when the
    // entry adopts the plan: the release stays the only copy of the weights, and what a sidecar would
    // later cache is stated by the object's source and transform rather than by a second file format.
    void computed(std::string parameter, std::string_view tensor, const artifact::Shape& shape,
                  std::string_view format, DerivedTransform transform,
                  const DerivedChannels& channels = {}) {
        const auto elements = weight_element_count(shape);
        const auto handle   = computed_object(tensor, shape, format, transform, channels);
        if (plan_.bindings.contains(parameter)) {
            refuse("dense GGUF plan: " + parameter + " is bound twice");
        }
        plan_.bindings.emplace(std::move(parameter),
                               Binding{.whole_object = true,
                                       .parts        = {Part{handle, 0, elements}},
                                       .elements     = elements});
    }

    // A computed object that no parameter reads: the column array a gathered input multiplies is the
    // entry's to compute like any other derived weight, and the Use names it. The handle is returned
    // because the caller attaches it to the Use it just stated.
    [[nodiscard]] ObjectHandle computed_object(std::string_view tensor, const artifact::Shape& shape,
                                               std::string_view format, DerivedTransform transform,
                                               const DerivedChannels& channels = {},
                                               std::string_view layout = "contiguous_le_v1",
                                               std::uint64_t bytes = 0) {
        const auto source   = object(tensor);
        const auto elements = weight_element_count(shape);
        // A plan numbers its computed objects in listing order, which is the order the entry will
        // assign them; the Reader re-checks the number rather than trusting it.
        const auto handle = ObjectHandle{entry_.objects.size() + derived_.size()};
        TensorObject produced;
        // The id names both halves, because the entry holds a stored tensor of similar name and a
        // message that conflated them would send a reader to the wrong bytes.
        produced.id    = std::string(tensor) + "#" + std::string(derived_transform_name(transform));
        produced.shape = shape;
        produced.format.assign(format);
        produced.layout.assign(layout);
        // No file holds it, so it has no offset into one: zero is where a computed object begins, and
        // it satisfies the entry's object alignment the way an empty prefix does.
        produced.bytes =
            bytes != 0 ? bytes
                       : artifact::checked_mul(elements, word_bytes(format), "computed object bytes");
        derived_.push_back(DerivedObject{.object    = std::move(produced),
                                        .handle    = handle,
                                        .source    = source,
                                        .transform = transform,
                                        .channels  = channels});
        return handle;
    }

    // A table the release holds fewer rows of than the model indexes. The rows between are zeros the file
    // does not hold, so no selection of stored elements can state them: the entry computes a padded copy.
    // It keeps the source's format and layout, which means every row the release does hold stays one
    // positional read of the shard and only the padding is computed. The row width comes from the source's
    // own declared byte count -- exact, because the entry opened it as an object, whose rows are whole
    // blocks or whole words by construction. Word arithmetic would be the wrong tool here: for a block
    // format there is no such thing as a word.
    void computed_table(std::string parameter, std::string_view tensor, std::uint64_t rows) {
        const auto source  = object(tensor);
        const auto& stored = entry_.tensor(source);
        if (stored.shape.size() != 2) {
            refuse("dense GGUF plan: " + std::string(tensor) +
                   " is not a matrix, so it has no rows to pad");
        }
        // A table of no rows has no row width to append padding at, and no row to keep either: the
        // produced object would be all padding, which is a release that states nothing rather than a
        // model missing its last rows.
        if (stored.shape[0] == 0) {
            refuse("dense GGUF plan: " + std::string(tensor) +
                   " stores no rows at all, so there is no table to pad to the " +
                   std::to_string(rows) + " rows the model indexes");
        }
        if (stored.bytes % stored.shape[0] || stored.shape[0] >= rows) {
            refuse("dense GGUF plan: " + std::string(tensor) + " stores " +
                   std::to_string(stored.shape[0]) + " rows in " + std::to_string(stored.bytes) +
                   " bytes, which does not leave whole padding rows to append for a model that indexes " +
                   std::to_string(rows));
        }
        const auto row_bytes = stored.bytes / stored.shape[0];
        const auto columns   = stored.shape[1];
        const auto handle    = computed_object(tensor, artifact::Shape{rows, columns}, stored.format,
                                              DerivedTransform::PadRows, {}, stored.layout,
                                              artifact::checked_mul(rows, row_bytes, "padded table bytes"));
        if (plan_.bindings.contains(parameter)) {
            refuse("dense GGUF plan: " + parameter + " is bound twice");
        }
        const auto elements = weight_element_count(artifact::Shape{rows, columns});
        plan_.bindings.emplace(std::move(parameter),
                               Binding{.whole_object = true,
                                       .parts        = {Part{handle, 0, elements}},
                                       .elements     = elements});
    }

    // The gather a Use reads its activation through. `prepare.cpp` recognizes the role by name and
    // refuses an `input_columns` on anything but ggml blocks, so this string is part of the contract
    // with the loader and not a label this file invented.
    void gather(std::string_view parameter, std::string_view input, ObjectHandle columns,
                std::uint64_t elements) {
        const auto found = plan_.uses.find(std::make_pair(std::string(parameter),
                                                          std::string(input)));
        if (found == plan_.uses.end()) {
            refuse("dense GGUF plan: " + std::string(parameter) + "@" + std::string(input) +
                   " gathers columns through a Use the plan never stated");
        }
        found->second.auxiliaries.emplace("input_columns",
                                         Binding{.whole_object = true,
                                                 .parts        = {Part{columns, 0, elements}},
                                                 .elements     = elements});
    }

    // A tensor of exactly this many F32 words. The computed objects are element-wise over F32, so a
    // release that stores these words quantised is a different release, not a form to be converted at
    // open; both widths are named because they are what tells a wrong file from a wrong plan.
    void expect_words(std::string_view tensor, std::uint64_t elements, std::string_view what) {
        require(tensor);
        const auto& stored = catalog_.tensor(std::string(tensor));
        if (stored.type != GgmlType::F32) {
            refuse("dense GGUF plan: " + std::string(tensor) + " stores " +
                   std::string(artifact::ggml_type_name(stored.type)) + " where " +
                   std::string(what) + " needs F32 words to compute from");
        }
        if (weight_element_count(stored.shape) != elements) {
            refuse("dense GGUF plan: " + std::string(tensor) + " holds " +
                   std::to_string(weight_element_count(stored.shape)) + " words, and the config "
                   "describes " + std::to_string(elements) + " of " + std::string(what));
        }
    }

    // The component config, which is the release's missing half that a plan can supply in full: the
    // checkpoint's own `config.json`, whose field names NInfer's text config shares.
    void config(Json value) {
        plan_.components.emplace("text", Component{.config = std::move(value)});
    }

    // A tensor whose stored values are not the values the model reads. Named with what is missing, so
    // the list reads as the work that stands between this release and a direct load.
    void deferred(std::string_view tensor, std::string reason) {
        accounted_.insert(std::string(tensor));
        notes_.push_back(std::string(tensor) + ": " + std::move(reason));
    }

    [[nodiscard]] bool holds(std::string_view tensor) const { return catalog_.holds(tensor); }

    // A tensor the release has to contain even where the plan cannot bind it: an absent one means the
    // file is not this kind of release at all, which is worth saying before anything else is.
    void require_any(std::string_view tensor) { require(tensor); }

    [[nodiscard]] GgmlType type_of(std::string_view tensor) const {
        return catalog_.tensor(std::string(tensor)).type;
    }

    [[nodiscard]] std::uint64_t rows_of(std::string_view tensor) const {
        return catalog_.tensor(std::string(tensor)).rows();
    }

    // The release has to hold a tensor of exactly this shape before a parameter may point at it: the
    // row arithmetic above is only right for the matrix the geometry describes.
    void expect(std::string_view tensor, std::uint64_t rows, std::uint64_t columns) {
        require(tensor);
        const auto& stored = catalog_.tensor(std::string(tensor));
        if (rows != 0 && (stored.shape.size() != 2 || stored.shape[0] != rows ||
                          stored.shape[1] != columns)) {
            refuse("dense GGUF plan: " + std::string(tensor) + " is " + shape_of(stored) +
                   ", and the config describes a matrix of " + std::to_string(rows) + " by " +
                   std::to_string(columns));
        }
    }

    // Every tensor of the release the plan neither bound nor named. An unaccounted one is a weight no
    // Op would ever read, so it is reported rather than passed over: silence here is a model that
    // computed with a missing projection.
    void audit() {
        for (const auto& [name, tensor] : catalog_.tensors()) {
            if (accounted_.contains(name)) { continue; }
            notes_.push_back(name + ": no parameter of the dense text model reads it (" +
                             std::string(artifact::ggml_type_name(tensor.type)) + " rows)");
        }
        std::ranges::sort(notes_);
    }

    [[nodiscard]] GgufDensePlan finish() {
        return GgufDensePlan{.directory = std::move(plan_),
                             .derived   = std::move(derived_),
                             .deferred  = std::move(notes_)};
    }

private:
    [[nodiscard]] static std::uint64_t word_bytes(std::string_view format) {
        if (format == "bf16") { return 2; }
        if (format == "fp32") { return 4; }
        if (format == "int32") { return 4; } // a gathered input's column array
        refuse("dense GGUF plan: no computed object is written in " + std::string(format));
    }

    [[nodiscard]] static std::string shape_of(const GgufTensor& tensor) {
        std::string out = "[";
        for (std::size_t rank = 0; rank < tensor.shape.size(); ++rank) {
            out += rank ? ", " : "";
            out += std::to_string(tensor.shape[rank]);
        }
        return out + "]";
    }

    void require(std::string_view tensor) {
        if (catalog_.holds(tensor)) { return; }
        refuse("dense GGUF plan: " + std::string(tensor) +
               " is absent from the release, which therefore is not a dense Qwen3.5 GGUF of this "
               "geometry");
    }

    ObjectHandle object(std::string_view tensor) {
        require(tensor);
        const auto found = entry_.object_index.find(std::string(tensor));
        if (found == entry_.object_index.end()) {
            refuse("dense GGUF plan: " + std::string(tensor) + " is in the release but the Reader did "
                   "not open it as an object -- its ggml type has no NInfer format, or its columns "
                   "are shorter than a block of it");
        }
        accounted_.insert(std::string(tensor));
        return found->second;
    }

    [[nodiscard]] std::uint64_t elements(ObjectHandle handle) const {
        return weight_element_count(entry_.tensor(handle).shape);
    }

    void runs(std::string parameter, ObjectHandle handle,
              std::span<const std::pair<std::uint64_t, std::uint64_t>> runs) {
        Binding binding;
        for (const auto [begin, length] : runs) {
            if (length == 0) { continue; }
            binding.elements = artifact::checked_add(binding.elements, length, "binding elements");
            binding.parts.push_back(Part{handle, begin, begin + length});
        }
        if (binding.parts.empty()) { refuse("dense GGUF plan: " + parameter + " covers no rows"); }
        // A binding that covers one object from its first element to its last is what a writer spells
        // `whole_object`, and the Binder's shape check for that case is worth keeping.
        binding.whole_object = binding.parts.size() == 1 && binding.parts.front().begin == 0 &&
                               binding.parts.front().end == elements(handle);
        if (plan_.bindings.contains(parameter)) {
            refuse("dense GGUF plan: " + parameter + " is bound twice");
        }
        plan_.bindings.emplace(std::move(parameter), std::move(binding));
    }

    const Directory& entry_;
    const GgufCatalog& catalog_;
    std::set<std::string> accounted_;
    Directory plan_;
    DerivedObjects derived_;
    TensorObjects notes_;
};

void plan_attention(Plan& plan, const Geometry& geometry, const std::string& gguf,
                    const std::string& p) {
    const auto rows = geometry.query_rows();
    plan.expect(gguf + "attn_q.weight", 2 * rows, geometry.hidden);
    plan.expect(gguf + "attn_k.weight", geometry.kv_rows(), geometry.hidden);
    plan.expect(gguf + "attn_v.weight", geometry.kv_rows(), geometry.hidden);
    plan.expect(gguf + "attn_output.weight", geometry.hidden, rows);

    // `attn_q.weight` alternates query and gate per head, so each parameter is the runs of one object
    // its heads occupy. A row copy could not say this, and no copy is needed to.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> query;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> gate;
    query.reserve(geometry.attention_heads);
    gate.reserve(geometry.attention_heads);
    for (std::uint64_t head = 0; head < geometry.attention_heads; ++head) {
        const auto base = head * 2 * geometry.attention_dim;
        query.emplace_back(base, geometry.attention_dim);
        gate.emplace_back(base + geometry.attention_dim, geometry.attention_dim);
    }
    for (const auto* role : {"query", "gate"}) {
        plan.row_runs(p + "attention/" + role, gguf + "attn_q.weight",
                      role == std::string_view("query") ? query : gate, geometry.hidden);
        plan.read_by(p + "attention/" + role, p + "mixer_input", gguf + "attn_q.weight");
    }
    // The release names these by their letter and the model's parameters by their word, so the pair is
    // spelled out rather than derived: `attn_k.weight` is the key projection, and inventing the name
    // from the parameter asks for a tensor no exporter ever wrote.
    for (const auto& role : {std::pair{"key", "attn_k.weight"}, std::pair{"value", "attn_v.weight"}}) {
        const std::string tensor = gguf + role.second;
        plan.whole(p + "attention/" + role.first, tensor);
        plan.read_by(p + "attention/" + role.first, p + "mixer_input", tensor);
    }
    plan.whole(p + "attention/output", gguf + "attn_output.weight");
    plan.read_by(p + "attention/output", p + "attention/gated_output", gguf + "attn_output.weight");

    // The per-head QK norms, stored the way the exporter writes every norm: `1 + w` in F32, where the
    // model reads the centred `w` as BF16 words. No selection of rows turns `1 + w` into `w`, so these
    // are computed at open from the words the release does hold.
    for (const auto& norm : {std::pair{"attn_q_norm", "attention/query_norm"},
                             std::pair{"attn_k_norm", "attention/key_norm"}}) {
        const std::string tensor = gguf + norm.first + ".weight";
        plan.expect_words(tensor, geometry.attention_dim, "the per-head QK norm");
        plan.computed(p + norm.second, tensor, artifact::Shape{geometry.attention_dim}, "bf16",
                      DerivedTransform::NormCentre);
    }
}

void plan_gdn(Plan& plan, const Geometry& geometry, const std::string& gguf, const std::string& p) {
    const auto key_dim = geometry.key_dim(), value_dim = geometry.value_dim();
    plan.expect(gguf + "attn_qkv.weight", geometry.qkv_rows(), geometry.hidden);
    plan.expect(gguf + "attn_gate.weight", value_dim, geometry.hidden);

    // `attn_qkv.weight` is key rows, then key rows, then value rows; `attn_gate.weight` is z. The
    // value rows are tiled by head, which is a permutation of whole head-sized runs: the grouped
    // order the Engine reads is a different list of the same runs, so the heads move in the binding.
    plan.row_runs(p + "gdn/query", gguf + "attn_qkv.weight", {{0, key_dim}}, geometry.hidden);
    plan.row_runs(p + "gdn/key", gguf + "attn_qkv.weight", {{key_dim, key_dim}}, geometry.hidden);
    plan.read_by(p + "gdn/query", p + "mixer_input", gguf + "attn_qkv.weight");
    plan.read_by(p + "gdn/key", p + "mixer_input", gguf + "attn_qkv.weight");

    // The value heads of each matrix, in the grouped order the Engine reads. `attn_qkv.weight` holds
    // its value rows after the two key projections; `attn_gate.weight` is only value rows, so the same
    // permutation starts at its first row. One list per matrix, because the offsets are not shared.
    auto head_rows = [&](std::uint64_t first) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> rows;
        if (geometry.value_heads_tiled()) {
            rows.reserve(geometry.gdn_value_heads);
            for (std::uint64_t head = 0; head < geometry.gdn_value_heads; ++head) {
                rows.emplace_back(first + geometry.stored_value_head(head) * geometry.gdn_head_dim,
                                  geometry.gdn_head_dim);
            }
        } else {
            rows.emplace_back(first, value_dim);
        }
        return rows;
    };
    const std::vector value = head_rows(2 * key_dim), gate = head_rows(0);
    plan.row_runs(p + "gdn/value", gguf + "attn_qkv.weight", value, geometry.hidden);
    plan.read_by(p + "gdn/value", p + "mixer_input", gguf + "attn_qkv.weight");
    plan.row_runs(p + "gdn/z", gguf + "attn_gate.weight", gate, geometry.hidden);
    plan.read_by(p + "gdn/z", p + "mixer_input", gguf + "attn_gate.weight");

    // `ssm_out.weight` is the output projection the model reads, and its rows are already where the
    // parameter wants them. Its columns are the tiled value heads, so the rows can be imported unchanged
    // only if this Use says how the activation's elements line up with them: an `input_columns` array,
    // which the release does not hold and which follows from the head widths alone. So the entry computes
    // it, and the matrix is neither reordered nor requantised -- exactly as the converter left it.
    plan.expect(gguf + "ssm_out.weight", geometry.hidden, value_dim);
    const auto output_columns = plan.computed_object(
        gguf + "ssm_out.weight", artifact::Shape{value_dim}, "int32",
        DerivedTransform::TiledColumns,
        DerivedChannels{geometry.key_dim(), geometry.gdn_head_dim, geometry.gdn_value_heads});
    plan.whole(p + "gdn/output", gguf + "ssm_out.weight");
    plan.read_by(p + "gdn/output", p + "gdn/gated_output", gguf + "ssm_out.weight");
    plan.gather(p + "gdn/output", p + "gdn/gated_output", output_columns, value_dim);

    for (const auto* suffix : {"ssm_alpha", "ssm_beta"}) {
        const std::string tensor = gguf + suffix + ".weight";
        plan.expect(tensor, geometry.gdn_value_heads, geometry.hidden);
        const std::string role =
            suffix == std::string_view("ssm_alpha") ? "a_projection" : "b_projection";
        if (plan.type_of(tensor) == GgmlType::BF16) {
            plan.whole(p + "gdn/" + role, tensor);
            plan.read_by(p + "gdn/" + role, p + "mixer_input", tensor);
        } else if (plan.type_of(tensor) == GgmlType::F32 || plan.type_of(tensor) == GgmlType::F16) {
            // The same control in another width of words. The numbers are unchanged and the conversion uses
            // the same rounding torch applies, so the entry recomputes the BF16 words the Engine reads and
            // the release keeps the bytes it has.
            plan.computed(p + "gdn/" + role, tensor,
                          artifact::Shape{geometry.gdn_value_heads, geometry.hidden}, "bf16",
                          DerivedTransform::CastWidth);
            plan.read_by(p + "gdn/" + role, p + "mixer_input", tensor);
        } else {
            plan.deferred(tensor, std::string(artifact::ggml_type_name(plan.type_of(tensor))) +
                                      " rows where the Engine reads BF16 words -- a quantised control has "
                                      "no words to cast");
        }
    }

    // The remaining GDN weights are the ones whose stored values are not the values the model reads,
    // and no selection of rows can say them. They are computed at open, from shapes the release still
    // has to state: a release that stores a different width is a different model, not a form a host
    // computation could transpose into place.
    //
    // The convolution is stored (channels, taps) in F32 with its value channels tiled, and read as
    // (taps, channels) in BF16 with them grouped. Its channels are the rows `attn_qkv.weight` stores -
    // two key projections, then value rows tiled by head -- so the widths `UntileTaps` undoes are the
    // same widths the bindings above undo for the projections, listed per matrix rather than shared.
    plan.expect_words(gguf + "ssm_conv1d.weight",
                      artifact::checked_mul(geometry.qkv_rows(), geometry.taps, "convolution words"),
                      "the GDN convolution");
    plan.computed(p + "gdn/convolution", gguf + "ssm_conv1d.weight",
                  artifact::Shape{geometry.taps, geometry.qkv_rows()}, "bf16",
                  DerivedTransform::UntileTaps,
                  DerivedChannels{geometry.key_dim(), geometry.gdn_head_dim,
                                  geometry.gdn_value_heads});

    plan.expect_words(gguf + "ssm_a", geometry.gdn_value_heads, "A_log");
    plan.computed(p + "gdn/a_log", gguf + "ssm_a", artifact::Shape{geometry.gdn_value_heads}, "fp32",
                  DerivedTransform::LogNegate);

    plan.expect_words(gguf + "ssm_norm.weight", geometry.gdn_head_dim, "the GDN output norm");
    plan.computed(p + "gdn/norm", gguf + "ssm_norm.weight", artifact::Shape{geometry.gdn_head_dim},
                  "bf16", DerivedTransform::NormCentre);

    const std::string bias = gguf + "ssm_dt.bias";
    if (!plan.holds(bias)) {
        plan.deferred(bias, "absent from the release");
    } else if (plan.type_of(bias) == GgmlType::F32) {
        plan.value(p + "gdn/dt_bias", bias);
    } else {
        plan.deferred(bias, std::string(artifact::ggml_type_name(plan.type_of(bias))) +
                                " where the model reads F32 words");
    }
}

// A block's Mixture-of-Experts FFN. The release stores one bank per projection, each expert's rows
// following the previous expert's -- which is the order `load/bindings.h` states for a bank matrix,
// ascending expert ids, `rows` rows per expert, expert after expert. So an expert's gate is one
// contiguous run of `moe_intermediate_size` rows of the gate bank, and its down one run of `hidden`
// rows of the down bank: one region each, which is what `native_weight()` asks of a parameter and
// what `Reader::segments()` can answer with a single positional range -- the route a host- or
// disk-resident expert is read through. No fused parent, no computed object and no column gather are
// needed here: an expert's `down` multiplies its own intermediate rows, which are contiguous and
// untiled, unlike the tiled value heads `gdn/output` gathers. The router, the shared expert's score
// and the shared expert itself are whole objects.
void plan_moe(Plan& plan, const Geometry& geometry, const std::string& gguf, const std::string& p) {
    const auto m      = p + "moe/";
    const auto input  = p + "ffn_input";
    const auto hidden = geometry.hidden;
    const auto rows   = geometry.expert_intermediate;
    const auto shared = geometry.shared_intermediate;
    const auto count  = geometry.experts;

    // The router and the shared expert's score: one row per expert, or one row at all.
    plan.expect(gguf + "ffn_gate_inp.weight", count, hidden);
    plan.whole(m + "router", gguf + "ffn_gate_inp.weight");
    plan.read_by(m + "router", input, gguf + "ffn_gate_inp.weight");
    plan.expect(gguf + "ffn_gate_inp_shexp.weight", 1, hidden);
    plan.whole(m + "shared_score", gguf + "ffn_gate_inp_shexp.weight");
    plan.read_by(m + "shared_score", input, gguf + "ffn_gate_inp_shexp.weight");

    for (const auto& role : {std::pair{"ffn_gate_shexp.weight", "shared/gate"},
                             std::pair{"ffn_up_shexp.weight", "shared/up"}}) {
        plan.expect(gguf + role.first, shared, hidden);
        plan.whole(m + role.second, gguf + role.first);
        plan.read_by(m + role.second, input, gguf + role.first);
    }
    plan.expect(gguf + "ffn_down_shexp.weight", hidden, shared);
    plan.whole(m + "shared/down", gguf + "ffn_down_shexp.weight");
    plan.read_by(m + "shared/down", m + "shared/product", gguf + "ffn_down_shexp.weight");

    // The banks. A rank-3 `[experts, rows, k]` tensor is flattened matrix-major by the catalogue,
    // which is the order the export wrote, so expert `e` begins at row `e * rows` either way.
    const std::string gate_bank = gguf + "ffn_gate_exps.weight";
    const std::string up_bank   = gguf + "ffn_up_exps.weight";
    const std::string down_bank = gguf + "ffn_down_exps.weight";
    plan.expect(gate_bank, artifact::checked_mul(count, rows, "gate bank rows"), hidden);
    plan.expect(up_bank, artifact::checked_mul(count, rows, "up bank rows"), hidden);
    plan.expect(down_bank, artifact::checked_mul(count, hidden, "down bank rows"), rows);
    for (std::uint64_t expert = 0; expert < count; ++expert) {
        const auto ep = m + "experts/" + std::to_string(expert) + "/";
        plan.row_runs(ep + "gate", gate_bank, {{expert * rows, rows}}, hidden);
        plan.read_by(ep + "gate", input, gate_bank);
        plan.row_runs(ep + "up", up_bank, {{expert * rows, rows}}, hidden);
        plan.read_by(ep + "up", input, up_bank);
        plan.row_runs(ep + "down", down_bank, {{expert * hidden, hidden}}, rows);
        plan.read_by(ep + "down", ep + "product", down_bank);
    }
}

void plan_layers(Plan& plan, const Geometry& geometry) {
    for (std::uint64_t layer = 0; layer < geometry.layers; ++layer) {
        const std::string gguf = "blk." + std::to_string(layer) + ".";
        const std::string p    = "text/layers/" + std::to_string(layer) + "/";

        // Both norms of a block, and the FFN, whatever mixer the block runs. The norms are stored
        // `1 + w` in F32 and read as centred BF16 words, so they are computed rather than bound.
        for (const auto& norm : {std::pair{"attn_norm", "input_norm"},
                                 std::pair{"post_attention_norm", "post_attention_norm"}}) {
            const std::string tensor = gguf + norm.first + ".weight";
            plan.expect_words(tensor, geometry.hidden, "a block norm");
            plan.computed(p + norm.second, tensor, artifact::Shape{geometry.hidden}, "bf16",
                          DerivedTransform::NormCentre);
        }

        if (geometry.moe) {
            plan_moe(plan, geometry, gguf, p);
        } else {
            plan.expect(gguf + "ffn_gate.weight", geometry.intermediate, geometry.hidden);
            plan.expect(gguf + "ffn_up.weight", geometry.intermediate, geometry.hidden);
            plan.expect(gguf + "ffn_down.weight", geometry.hidden, geometry.intermediate);
            plan.whole(p + "mlp/gate", gguf + "ffn_gate.weight");
            plan.read_by(p + "mlp/gate", p + "ffn_input", gguf + "ffn_gate.weight");
            plan.whole(p + "mlp/up", gguf + "ffn_up.weight");
            plan.read_by(p + "mlp/up", p + "ffn_input", gguf + "ffn_up.weight");
            plan.whole(p + "mlp/down", gguf + "ffn_down.weight");
            plan.read_by(p + "mlp/down", p + "mlp/product", gguf + "ffn_down.weight");
        }

        if (geometry.full_attention[layer]) {
            plan_attention(plan, geometry, gguf, p);
        } else {
            plan_gdn(plan, geometry, gguf, p);
        }
    }
}

} // namespace

GgufDensePlan plan_dense_gguf(const artifact::Reader& reader, std::string_view hf_config_json) {
    const GgufCatalog* catalog = reader.gguf();
    if (!catalog) {
        refuse("dense GGUF plan: the entry opened is not a GGUF, so it already states its own "
               "components, bindings and uses");
    }
    const auto checkpoint = artifact::parse_json(hf_config_json, "checkpoint config");
    if (!checkpoint.is_object()) { refuse("dense GGUF plan: the checkpoint config is not an object"); }

    // The release's plan states the config the model's own parser reads, which is the canonical text
    // config an artifact carries and not the checkpoint's file: the two differ in the fields each
    // states and in the extra ones a checkpoint adds around them.
    auto config = normalize_checkpoint_config(checkpoint, *catalog);
    const Geometry geometry = read_geometry(config, *catalog);
    check_against_release(geometry, *catalog);

    Plan plan(reader.directory(), *catalog);
    plan.config(std::move(config));

    // The table and the head. A condensed vocabulary stores fewer rows than the model indexes, and the
    // rows between are zero rather than bytes of the release, so the parameter is not the object.
    const bool table = plan.holds("token_embd.weight");
    const auto table_rows  = table ? plan.rows_of("token_embd.weight") : 0;
    const bool table_bound = table && table_rows == geometry.vocabulary;
    // A head tied to the table reads it whether it arrived as itself or with its padding computed: what the
    // alias needs is a table that covers the model's index space, and a condensed one does once the entry
    // appends the rows the release never stored.
    const bool table_covers = table && table_rows < geometry.vocabulary;
    if (table) {
        if (table_bound) {
            plan.expect("token_embd.weight", geometry.vocabulary, geometry.hidden);
            plan.whole("text/token_embedding", "token_embd.weight");
        } else if (table_covers) {
            plan.computed_table("text/token_embedding", "token_embd.weight", geometry.vocabulary);
        } else {
            plan.deferred("token_embd.weight",
                          "the release stores " + std::to_string(table_rows) +
                              " token rows and the model indexes " +
                              std::to_string(geometry.vocabulary) + ": a release with more rows than the "
                              "model indexes is a different index space, not a table missing padding");
        }
    } else {
        plan.deferred("token_embd.weight", "absent from the release");
    }

    if (geometry.tied) {
        if (plan.holds("output.weight")) {
            plan.deferred("output.weight",
                          "the config ties the head to the table, and the release stores both");
        }
        if (table_bound || table_covers) {
            plan.alias("text/output_head", "text/token_embedding");
            plan.read_by("text/output_head", "text/final_hidden", "token_embd.weight");
        }
    } else if (!plan.holds("output.weight")) {
        plan.deferred("output.weight", "absent from the release, and the config unties the head");
    } else if (plan.rows_of("output.weight") < geometry.vocabulary) {
        plan.computed_table("text/output_head", "output.weight", geometry.vocabulary);
        plan.read_by("text/output_head", "text/final_hidden", "output.weight");
    } else if (plan.rows_of("output.weight") != geometry.vocabulary) {
        plan.deferred("output.weight",
                      "the release stores " + std::to_string(plan.rows_of("output.weight")) +
                          " head rows and the model indexes " + std::to_string(geometry.vocabulary));
    } else {
        plan.expect("output.weight", geometry.vocabulary, geometry.hidden);
        plan.whole("text/output_head", "output.weight");
        plan.read_by("text/output_head", "text/final_hidden", "output.weight");
    }
    plan.expect_words("output_norm.weight", geometry.hidden, "the final norm");
    plan.computed("text/final_norm", "output_norm.weight", artifact::Shape{geometry.hidden}, "bf16",
                  DerivedTransform::NormCentre);

    plan_layers(plan, geometry);
    plan.audit();
    return plan.finish();
}

// The files a frontend reads, under the roles the loader asks them by. A release carries none of them:
// its tokenizer, its chat template and its sampling defaults are the checkpoint's, and the checkpoint
// directory is the only place a direct load can look for them.
constexpr std::array<std::string_view, 4> kFrontendFiles = {
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"};

artifact::SidecarOptions gguf_sidecar_options(const models::LoadOptions& options) {
    return {.directory = options.sidecar_dir, .mode = options.sidecar_mode};
}

void adopt_gguf_plan(artifact::Reader& reader, const models::LoadOptions& options) {
    if (!reader.gguf()) {
        return;
    }
    const bool native = options.gguf_hf_dir.empty();
    std::string config_text;
    if (native) {
        config_text = native_qwen35_config(*reader.gguf()).dump();
    } else {
        const auto path = options.gguf_hf_dir / "config.json";
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            throw ArtifactError("a GGUF release's checkpoint config: could not read " + path.string());
        }
        std::ostringstream buffer;
        buffer << in.rdbuf();
        config_text = buffer.str();
    }

    auto plan = plan_dense_gguf(reader, config_text);
    if (!plan.deferred.empty()) {
        // A weight that no binding and no computation covers is not a smaller model: it is a model that
        // computes nonsense in one place and reports no error. Better to name the tensors here, where
        // the answer is the converter.
        std::string names;
        for (const auto& entry : plan.deferred) {
            if (!names.empty()) { names += ", "; }
            names += entry;
        }
        throw ArtifactError("this release holds weights no binding or computation of ours covers: " +
                            names);
    }
    reader.adopt_plan(artifact::LoadPlan{std::move(plan.directory), std::move(plan.derived)});
    if (native) {
        reader.adopt_resource_bytes(native_qwen35_frontend(*reader.gguf()));
        return;
    }

    // The plan gives the release its parameters; these give it the files that turn a request into tokens.
    // They enter as files of the entry rather than as strings the loader happens to hold, because the
    // frontend keeps views into them for the life of the model, and because the loader asks for a
    // resource by role and reads it through the Binder -- for a release as for an artifact.
    std::vector<artifact::Reader::ResourceFile> resources;
    std::string missing;
    resources.reserve(kFrontendFiles.size());
    for (const auto role : kFrontendFiles) {
        auto path = options.gguf_hf_dir / std::filesystem::path(role);
        if (!std::filesystem::is_regular_file(path)) {
            if (!missing.empty()) { missing += ", "; }
            missing += path.string();
            continue;
        }
        resources.push_back({.component = "text", .role = std::string(role), .path = std::move(path)});
    }
    if (!missing.empty()) {
        // A release without its tokenizer is not a smaller model: it is one that cannot read its own
        // prompts, and it would say so only once the frontend was built. Every absent file is named at
        // once, because a directory that lacks one of these usually lacks another.
        throw ArtifactError("the checkpoint directory of this release lacks " + missing +
                            ". A GGUF release carries weights and widths and nothing else a frontend "
                            "needs: its tokenizer, chat template and generation config belong beside the "
                            "config.json the release was named with");
    }
    reader.adopt_resources(resources);
}

} // namespace ninfer::models::qwen3_5::loading
