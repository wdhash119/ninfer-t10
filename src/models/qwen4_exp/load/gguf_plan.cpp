#include "models/qwen4_exp/load/gguf_plan.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen3_5/load/gguf_native.h"
#include "models/qwen3_5/frontend/digest.h"
#include "models/qwen4_exp/ngram_hash.h"

#include <algorithm>
#include <charconv>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::qwen4_exp {
namespace {

using artifact::ActivationPolicy;
using artifact::ArtifactError;
using artifact::Binding;
using artifact::Component;
using artifact::DerivedChannels;
using artifact::DerivedObject;
using artifact::DerivedTransform;
using artifact::GgufCatalog;
using artifact::Json;
using artifact::ObjectHandle;
using artifact::Part;
using artifact::TensorObject;
using artifact::Use;

[[noreturn]] void refuse(std::string message) { throw ArtifactError(std::move(message)); }

std::uint64_t field(const Json& config, std::string_view name) {
    if (!config.contains(name)) { refuse("Qwen4Exp GGUF plan: config lacks " + std::string(name)); }
    return artifact::require_u64(config.at(name), name, true);
}

struct Geometry {
    std::uint64_t hidden, vocab, layers, heads, kv_heads, head_dim;
    std::uint64_t indexer_heads, indexer_dim, indexer_budget, indexer_ratio;
    std::uint64_t key_heads, value_heads, gdn_dim, taps, hc_count, lowrank;
    std::uint64_t experts, top_k, expert_width, shared_width;
    std::vector<bool> full_attention;
    Json ple_layers;
    bool tied;

    std::uint64_t query_rows() const { return heads * head_dim; }
    std::uint64_t kv_rows() const { return kv_heads * head_dim; }
    std::uint64_t key_dim() const { return key_heads * gdn_dim; }
    std::uint64_t value_dim() const { return value_heads * gdn_dim; }
    std::uint64_t width() const { return hc_count * hidden; }
    std::uint64_t stored_value_head(std::uint64_t head) const {
        const auto per_key = value_heads / key_heads;
        return (head % per_key) * key_heads + head / per_key;
    }
};

Geometry geometry_of(const Json& config) {
    Geometry g{
        .hidden = field(config, "hidden_size"),
        .vocab = field(config, "vocab_size"),
        .layers = field(config, "num_hidden_layers"),
        .heads = field(config, "num_attention_heads"),
        .kv_heads = field(config, "num_key_value_heads"),
        .head_dim = field(config, "head_dim"),
        .indexer_heads = field(config, "indexer_n_heads"),
        .indexer_dim = field(config, "indexer_head_dim"),
        .indexer_budget = field(config, "indexer_budget"),
        .indexer_ratio = field(config, "indexer_compress_ratio"),
        .key_heads = field(config, "linear_num_key_heads"),
        .value_heads = field(config, "linear_num_value_heads"),
        .gdn_dim = field(config, "linear_key_head_dim"),
        .taps = field(config, "linear_conv_kernel_dim"),
        .hc_count = field(config, "hc_count"),
        .lowrank = field(config, "hc_lowrank"),
        .experts = field(config, "num_experts"),
        .top_k = field(config, "num_experts_per_tok"),
        .expert_width = field(config, "moe_intermediate_size"),
        .shared_width = field(config, "shared_expert_intermediate_size"),
        .ple_layers = config.at("ple_layers"),
        .tied = config.at("tie_word_embeddings").get<bool>(),
    };
    if (field(config, "linear_value_head_dim") != g.gdn_dim || g.heads % g.kv_heads ||
        g.value_heads % g.key_heads) {
        refuse("Qwen4Exp GGUF plan: inconsistent attention/GDN geometry");
    }
    const auto& types = config.at("layer_types");
    if (!types.is_array() || types.size() != g.layers) {
        refuse("Qwen4Exp GGUF plan: layer_types must cover every stored block");
    }
    g.full_attention.reserve(g.layers);
    for (const auto& type : types) {
        if (type != "full_attention" && type != "linear_attention") {
            refuse("Qwen4Exp GGUF plan: unknown layer type " + type.dump());
        }
        g.full_attention.push_back(type == "full_attention");
    }
    return g;
}

class Plan {
public:
    Plan(const artifact::Directory& entry, const GgufCatalog& catalog) : entry_(entry), catalog_(catalog) {}

    bool holds(std::string_view tensor) const { return catalog_.holds(tensor); }

    ObjectHandle object(std::string_view tensor) {
        const auto found = entry_.object_index.find(std::string(tensor));
        if (found == entry_.object_index.end()) {
            refuse("Qwen4Exp GGUF plan: required tensor " + std::string(tensor) +
                   " is absent or has no object format");
        }
        accounted_.insert(std::string(tensor));
        return found->second;
    }

    void expect(std::string_view tensor, std::uint64_t rows, std::uint64_t columns) {
        const auto& stored = catalog_.tensor(std::string(tensor));
        if (stored.rows() != rows || stored.shape.back() != columns) {
            refuse("Qwen4Exp GGUF plan: " + std::string(tensor) + " has " +
                   std::to_string(stored.rows()) + " rows of " + std::to_string(stored.shape.back()) +
                   ", expected " + std::to_string(rows) + " by " + std::to_string(columns));
        }
    }

    void expect_words(std::string_view tensor, std::uint64_t elements) {
        const auto& stored = catalog_.tensor(std::string(tensor));
        if (stored.type != artifact::GgmlType::F32 ||
            ninfer::weight_element_count(stored.shape) != elements) {
            refuse("Qwen4Exp GGUF plan: " + std::string(tensor) +
                   " must store the expected number of F32 words");
        }
    }

    void expect_cast_words(std::string_view tensor, std::uint64_t elements) {
        const auto& stored = catalog_.tensor(std::string(tensor));
        if ((stored.type != artifact::GgmlType::F32 && stored.type != artifact::GgmlType::F16) ||
            ninfer::weight_element_count(stored.shape) != elements) {
            refuse("Qwen4Exp GGUF plan: " + std::string(tensor) +
                   " must store the expected number of F32 or F16 words");
        }
    }

    std::uint64_t elements(ObjectHandle handle) const {
        return ninfer::weight_element_count(entry_.tensor(handle).shape);
    }

    void runs(std::string parameter, ObjectHandle handle,
              std::span<const std::pair<std::uint64_t, std::uint64_t>> spans) {
        Binding binding;
        for (const auto [begin, length] : spans) {
            if (length == 0) { continue; }
            binding.elements = artifact::checked_add(binding.elements, length, "binding elements");
            binding.parts.push_back(Part{handle, begin, artifact::checked_add(begin, length, "part end")});
        }
        if (binding.parts.empty()) { refuse("Qwen4Exp GGUF plan: " + parameter + " covers no elements"); }
        binding.whole_object = binding.parts.size() == 1 && binding.parts.front().begin == 0 &&
                               binding.parts.front().end == elements(handle);
        if (plan_.bindings.contains(parameter)) { refuse("Qwen4Exp GGUF plan: " + parameter + " bound twice"); }
        plan_.bindings.emplace(std::move(parameter), std::move(binding));
    }

    void whole(std::string parameter, std::string_view tensor) {
        const auto handle = object(tensor);
        const std::pair<std::uint64_t, std::uint64_t> whole[]{{0, elements(handle)}};
        runs(std::move(parameter), handle, whole);
    }

    void row_runs(std::string parameter, std::string_view tensor,
                  const std::vector<std::pair<std::uint64_t, std::uint64_t>>& rows,
                  std::uint64_t columns, std::string_view format = {}) {
        const auto handle = object(tensor);
        std::vector<std::pair<std::uint64_t, std::uint64_t>> elements;
        elements.reserve(rows.size());
        for (const auto [begin, count] : rows) {
            elements.emplace_back(artifact::checked_mul(begin, columns, "row begin"),
                                  artifact::checked_mul(count, columns, "row run"));
        }
        if (rows.size() == 1 && format.empty()) {
            runs(std::move(parameter), handle, elements);
        } else {
            gathered(std::move(parameter), tensor, rows, columns, format);
        }
    }

    void read_by(std::string parameter, std::string_view input, std::string_view tensor,
                 std::optional<ActivationPolicy> policy = std::nullopt) {
        const auto& stored = catalog_.tensor(std::string(tensor));
        const bool blocks = !artifact::ggml_block_format(stored.type).empty();
        Use use{.parameter = parameter,
                .input = std::string(input),
                .activation_policy = policy.value_or(blocks ? ActivationPolicy::AllowA8
                                                            : ActivationPolicy::A16Only)};
        plan_.uses.emplace(std::make_pair(std::move(parameter), std::string(input)), std::move(use));
    }

    ObjectHandle computed_object(std::string_view tensor, const artifact::Shape& shape,
                                 std::string_view format, DerivedTransform transform,
                                 const DerivedChannels& channels = {}, std::uint64_t bytes = 0,
                                 std::string_view layout = "contiguous_le_v1") {
        const auto source = object(tensor);
        const auto handle = ObjectHandle{entry_.objects.size() + derived_.size()};
        const auto elements = ninfer::weight_element_count(shape);
        const auto word_bytes = format == "bf16" ? 2 : 4;
        TensorObject produced;
        produced.id = std::string(tensor) + "#" + std::string(artifact::derived_transform_name(transform));
        produced.shape = shape;
        produced.format = std::string(format);
        produced.layout = std::string(layout);
        produced.bytes = bytes != 0 ? bytes : artifact::checked_mul(elements, word_bytes,
                                                                     "computed bytes");
        derived_.push_back(DerivedObject{.object = std::move(produced),
                                        .handle = handle,
                                        .source = source,
                                        .transform = transform,
                                        .channels = channels});
        return handle;
    }

    void gathered(std::string parameter, std::string_view tensor,
                  const std::vector<std::pair<std::uint64_t, std::uint64_t>>& rows,
                  std::uint64_t columns, std::string_view format = {}) {
        const auto handle = object(tensor);
        const auto& source = entry_.tensor(handle);
        const auto row_bytes = source.bytes / source.shape[0];
        std::uint64_t total = 0;
        for (const auto& [begin, count] : rows) { total += count; }
        const auto produced = computed_object(tensor, {total, columns},
                                              format.empty() ? source.format : format,
                                              DerivedTransform::GatherRows, {},
                                              format == "bf16" ? total * columns * 2 : total * row_bytes,
                                              source.layout);
        auto& spec = derived_.back();
        spec.object.id += "@" + parameter;
        for (const auto& [begin, count] : rows) {
            spec.gather.push_back(Part{handle, begin * columns, (begin + count) * columns});
        }
        plan_.bindings.emplace(std::move(parameter),
                               Binding{.whole_object = true,
                                       .parts = {Part{produced, 0, total * columns}},
                                       .elements = total * columns});
    }

    void gathered_columns(std::string parameter, std::string_view tensor,
                          std::uint64_t first, std::uint64_t last) {
        const auto handle = object(tensor);
        const auto& source = entry_.tensor(handle);
        const auto row_bytes = source.bytes / source.shape[0];
        const auto columns = last - first;
        const auto produced = computed_object(tensor, {source.shape[0], columns}, source.format,
                                              DerivedTransform::GatherColumns, {},
                                              source.shape[0] * row_bytes / source.shape[1] * columns,
                                              source.layout);
        derived_.back().object.id += "@" + parameter;
        derived_.back().gather.push_back(Part{handle, first, last});
        plan_.bindings.emplace(std::move(parameter),
                               Binding{.whole_object = true,
                                       .parts = {Part{produced, 0, source.shape[0] * columns}},
                                       .elements = source.shape[0] * columns});
    }

    void concatenated(std::string parameter, std::string_view first, std::string_view second,
                      const artifact::Shape& shape, std::uint64_t interleave) {
        const auto first_handle = object(first);
        const auto second_handle = object(second);
        const auto& a = entry_.tensor(first_handle);
        const auto produced = computed_object(first, shape, "bf16", DerivedTransform::Concatenate,
                                              DerivedChannels{interleave, 0, 0}, 0, a.layout);
        derived_.back().second_source = second_handle;
        derived_.back().object.id += "@" + parameter;
        plan_.bindings.emplace(std::move(parameter),
                               Binding{.whole_object = true,
                                       .parts = {Part{produced, 0, weight_element_count(shape)}},
                                       .elements = weight_element_count(shape)});
    }

    void fused_qkv(std::string prefix, std::string_view tensor, std::uint64_t hidden,
                   std::uint64_t columns, bool bias) {
        const auto handle = object(tensor);
        const auto& source = entry_.tensor(handle);
        const auto part_elements = hidden * columns;
        if (bias) {
            expect_words(tensor, 3 * hidden);
        } else {
            expect(tensor, 3 * hidden, columns);
            expect_cast_words(tensor, 3 * part_elements);
        }
        const auto shape = bias ? artifact::Shape{3 * hidden}
                                : artifact::Shape{3 * hidden, columns};
        const auto produced = computed_object(tensor, shape, "bf16", DerivedTransform::GatherRows,
                                              {}, 0, source.layout);
        derived_.back().object.id += "@" + prefix + (bias ? "qkv_bias" : "qkv");
        derived_.back().gather.push_back(Part{handle, 0, 3 * part_elements});
        for (std::size_t index = 0; index < 3; ++index) {
            const auto role = index == 0 ? "query" : index == 1 ? "key" : "value";
            const auto name = prefix + role + (bias ? "_bias" : "");
            plan_.bindings.emplace(name,
                Binding{.whole_object = false,
                        .parts = {Part{produced, index * part_elements, (index + 1) * part_elements}},
                        .elements = part_elements});
        }
    }

    void cast(std::string parameter, std::string_view tensor) {
        const auto handle = object(tensor);
        computed(std::move(parameter), tensor, entry_.tensor(handle).shape, "bf16",
                 DerivedTransform::CastWidth);
    }

    void computed(std::string parameter, std::string_view tensor, const artifact::Shape& shape,
                  std::string_view format, DerivedTransform transform,
                  const DerivedChannels& channels = {}) {
        const auto handle = computed_object(tensor, shape, format, transform, channels);
        const auto elements = ninfer::weight_element_count(shape);
        plan_.bindings.emplace(std::move(parameter),
                               Binding{.whole_object = true,
                                       .parts = {Part{handle, 0, elements}},
                                       .elements = elements});
    }

    void gather(std::string_view parameter, std::string_view input, ObjectHandle columns,
                std::uint64_t elements) {
        const auto found = plan_.uses.find(std::make_pair(std::string(parameter), std::string(input)));
        if (found == plan_.uses.end()) { refuse("Qwen4Exp GGUF plan: gather has no Use"); }
        found->second.auxiliaries.emplace("input_columns",
                                         Binding{.whole_object = true,
                                                 .parts = {Part{columns, 0, elements}},
                                                 .elements = elements});
    }

    void config(Json value) { plan_.components.emplace("text", Component{.config = std::move(value)}); }
    void component(std::string name, Json value) {
        plan_.components.emplace(std::move(name), Component{.config = std::move(value)});
    }

    void audit(std::uint64_t stored_layers) {
        for (const auto& [name, tensor] : catalog_.tensors()) {
            if (accounted_.contains(name) || name.starts_with("nextn.") ||
                name == "per_layer_token_embd.weight") {
                continue;
            }
            if (name.starts_with("blk.")) {
                const auto end = name.find('.', 4);
                std::uint64_t block = 0;
                const auto result = std::from_chars(name.data() + 4, name.data() + end, block);
                if (end != std::string::npos && result.ec == std::errc{} && block >= stored_layers) {
                    continue;
                }
            }
            refuse("Qwen4Exp GGUF plan: tensor " + name + " is not covered by any parameter");
        }
    }

    artifact::LoadPlan result() { return artifact::LoadPlan{std::move(plan_), std::move(derived_)}; }

private:
    const artifact::Directory& entry_;
    const GgufCatalog& catalog_;
    artifact::Directory plan_;
    std::vector<DerivedObject> derived_;
    std::set<std::string> accounted_;
};

void plan_hc(Plan& plan, const Geometry& g, const std::string& prefix, const std::string& stored,
             bool inject) {
    const auto width = g.width();
    plan.expect_words(stored + "norm.weight", width);
    plan.computed(prefix + "norm", stored + "norm.weight", {width}, "bf16",
                  DerivedTransform::NormCentre);

    const auto up = stored + "up.weight";
    plan.expect(up, width, g.lowrank);
    plan.whole(prefix + "up", up);
    plan.read_by(prefix + "up", prefix + "low", up, ActivationPolicy::A16Only);

    const auto down_inject = stored + "down_inject.weight";
    if (inject && plan.holds(down_inject)) {
        plan.expect(down_inject, g.lowrank + g.hc_count, width);
        plan.row_runs(prefix + "down", down_inject, {{0, g.lowrank}}, width);
        plan.read_by(prefix + "down", prefix + "normalized", down_inject, ActivationPolicy::A16Only);
        plan.row_runs(prefix + "inject", down_inject, {{g.lowrank, g.hc_count}}, width);
        plan.read_by(prefix + "inject", prefix + "normalized", down_inject, ActivationPolicy::A16Only);
        return;
    }

    const auto down = stored + "down.weight";
    plan.expect(down, g.lowrank, width);
    plan.whole(prefix + "down", down);
    plan.read_by(prefix + "down", prefix + "normalized", down, ActivationPolicy::A16Only);
    if (inject) {
        const auto tensor = stored + "inject.weight";
        plan.expect(tensor, g.hc_count, width);
        plan.whole(prefix + "inject", tensor);
        plan.read_by(prefix + "inject", prefix + "normalized", tensor, ActivationPolicy::A16Only);
    }
}

void plan_attention(Plan& plan, const Geometry& g, const std::string& gguf, const std::string& p) {
    const auto q = g.query_rows(), kv = g.kv_rows();
    plan.expect(gguf + "attn_q.weight", 2 * q, g.hidden);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> query, gate;
    for (std::uint64_t head = 0; head < g.heads; ++head) {
        query.emplace_back(head * 2 * g.head_dim, g.head_dim);
        gate.emplace_back(head * 2 * g.head_dim + g.head_dim, g.head_dim);
    }
    plan.row_runs(p + "attention/query", gguf + "attn_q.weight", query, g.hidden);
    plan.read_by(p + "attention/query", p + "mixer_input", gguf + "attn_q.weight");
    plan.row_runs(p + "attention/gate", gguf + "attn_q.weight", gate, g.hidden);
    plan.read_by(p + "attention/gate", p + "mixer_input", gguf + "attn_q.weight");
    for (const auto& [role, suffix] : {std::pair{"key", "attn_k.weight"}, {"value", "attn_v.weight"}}) {
        const auto tensor = gguf + suffix;
        plan.expect(tensor, kv, g.hidden);
        plan.whole(p + "attention/" + role, tensor);
        plan.read_by(p + "attention/" + role, p + "mixer_input", tensor);
    }
    const auto output = gguf + "attn_output.weight";
    plan.expect(output, g.hidden, q);
    plan.whole(p + "attention/output", output);
    plan.read_by(p + "attention/output", p + "attention/gated_output", output);
    for (const auto& [tensor, role] : {std::pair{"attn_q_norm.weight", "attention/query_norm"},
                                       {"attn_k_norm.weight", "attention/key_norm"}}) {
        const auto name = gguf + tensor;
        plan.expect_words(name, g.head_dim);
        plan.computed(p + role, name, {g.head_dim}, "bf16", DerivedTransform::NormCentre);
    }
    const auto iq = gguf + "indexer.q_proj.weight", ik = gguf + "indexer.k_proj.weight";
    plan.expect(iq, g.indexer_heads * g.indexer_dim, g.hidden);
    plan.whole(p + "indexer/query", iq);
    plan.read_by(p + "indexer/query", p + "mixer_input", iq);
    plan.expect(ik, g.indexer_dim, g.hidden);
    plan.whole(p + "indexer/key", ik);
    plan.read_by(p + "indexer/key", p + "mixer_input", ik);
    for (const auto& [tensor, role] : {std::pair{"indexer.q_norm.weight", "indexer/query_norm"},
                                       {"indexer.k_norm.weight", "indexer/key_norm"}}) {
        const auto name = gguf + tensor;
        plan.expect_words(name, g.indexer_dim);
        plan.computed(p + role, name, {g.indexer_dim}, "bf16", DerivedTransform::NormCentre);
    }
}

void plan_gdn(Plan& plan, const Geometry& g, const std::string& gguf, const std::string& p) {
    const auto kd = g.key_dim(), vd = g.value_dim();
    const bool fused = plan.holds(gguf + "attn_qkv_gate.weight");
    const auto qkv = gguf + (fused ? "attn_qkv_gate.weight" : "attn_qkv.weight");
    const auto gate = fused ? qkv : gguf + "attn_gate.weight";
    plan.expect(qkv, 2 * kd + (fused ? 2 * vd : vd), g.hidden);
    plan.expect(gate, fused ? 2 * kd + 2 * vd : vd, g.hidden);
    plan.row_runs(p + "gdn/query", qkv, {{0, kd}}, g.hidden);
    plan.read_by(p + "gdn/query", p + "mixer_input", qkv);
    plan.row_runs(p + "gdn/key", qkv, {{kd, kd}}, g.hidden);
    plan.read_by(p + "gdn/key", p + "mixer_input", qkv);
    const auto head_rows = [&](std::uint64_t first) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> rows;
        for (std::uint64_t head = 0; head < g.value_heads; ++head) {
            rows.emplace_back(first + g.stored_value_head(head) * g.gdn_dim, g.gdn_dim);
        }
        return rows;
    };
    plan.row_runs(p + "gdn/value", qkv, head_rows(2 * kd), g.hidden);
    plan.read_by(p + "gdn/value", p + "mixer_input", qkv);
    plan.row_runs(p + "gdn/z", gate, head_rows(fused ? 2 * kd + vd : 0), g.hidden);
    plan.read_by(p + "gdn/z", p + "mixer_input", gate);

    const auto output = gguf + "ssm_out.weight";
    plan.expect(output, g.hidden, vd);
    const auto columns = plan.computed_object(output, {vd}, "int32", DerivedTransform::TiledColumns,
        DerivedChannels{kd, g.gdn_dim, g.value_heads});
    plan.whole(p + "gdn/output", output);
    plan.read_by(p + "gdn/output", p + "gdn/gated_output", output);
    plan.gather(p + "gdn/output", p + "gdn/gated_output", columns, vd);

    for (const auto& [role, tensor, base] : {
             std::tuple<std::string_view, std::string, std::uint64_t>{
                 "a_projection", fused ? gguf + "ssm_beta_alpha.weight" : gguf + "ssm_alpha.weight",
                 fused ? g.value_heads : 0},
             {"b_projection", fused ? gguf + "ssm_beta_alpha.weight" : gguf + "ssm_beta.weight", 0}}) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> rows;
        for (std::uint64_t head = 0; head < g.value_heads; ++head) {
            rows.emplace_back(base + g.stored_value_head(head), 1);
        }
        plan.row_runs(p + "gdn/" + std::string(role), tensor, rows, g.hidden);
        plan.read_by(p + "gdn/" + std::string(role), p + "mixer_input", tensor);
    }

    const auto a = gguf + "ssm_a";
    plan.expect_words(a, g.value_heads);
    plan.computed(p + "gdn/a_log", a, {g.value_heads}, "fp32", DerivedTransform::LogNegateHeads,
                  DerivedChannels{g.key_heads, 1, g.value_heads});
    const auto dt = gguf + "ssm_dt.bias";
    plan.expect_words(dt, g.value_heads);
    plan.computed(p + "gdn/dt_bias", dt, {g.value_heads}, "fp32", DerivedTransform::PermuteHeads,
                  DerivedChannels{g.key_heads, 1, g.value_heads});
    const auto conv = gguf + "ssm_conv1d.weight";
    plan.expect_words(conv, (2 * kd + vd) * g.taps);
    plan.computed(p + "gdn/convolution", conv, {g.taps, 2 * kd + vd}, "bf16",
                  DerivedTransform::UntileTaps, DerivedChannels{kd, g.gdn_dim, g.value_heads});
    const auto norm = gguf + "ssm_norm.weight";
    plan.expect_words(norm, g.gdn_dim);
    plan.computed(p + "gdn/norm", norm, {g.gdn_dim}, "bf16", DerivedTransform::CastWidth);
}

void plan_moe(Plan& plan, const Geometry& g, const std::string& gguf, const std::string& p) {
    const auto m = p + "moe/", input = p + "ffn_input";
    const auto router = gguf + "ffn_gate_inp.weight", score = gguf + "ffn_gate_inp_shexp.weight";
    plan.expect(router, g.experts, g.hidden);
    plan.computed(m + "router", router, {g.experts, g.hidden}, "bf16", DerivedTransform::CastWidth);
    plan.read_by(m + "router", input, router);
    plan.expect(score, 1, g.hidden);
    plan.computed(m + "shared_score", score, {1, g.hidden}, "bf16", DerivedTransform::CastWidth);
    plan.read_by(m + "shared_score", input, score);
    for (const auto& [suffix, role] : {std::pair{"ffn_gate_shexp.weight", "shared/gate"},
                                       {"ffn_up_shexp.weight", "shared/up"}}) {
        const auto tensor = gguf + suffix;
        plan.expect(tensor, g.shared_width, g.hidden);
        plan.whole(m + role, tensor);
        plan.read_by(m + role, input, tensor);
    }
    const auto shared_down = gguf + "ffn_down_shexp.weight";
    plan.expect(shared_down, g.hidden, g.shared_width);
    plan.whole(m + "shared/down", shared_down);
    plan.read_by(m + "shared/down", m + "shared/product", shared_down);

    const auto gate = gguf + "ffn_gate_exps.weight", up = gguf + "ffn_up_exps.weight";
    const auto down = gguf + "ffn_down_exps.weight";
    plan.expect(gate, g.experts * g.expert_width, g.hidden);
    plan.expect(up, g.experts * g.expert_width, g.hidden);
    plan.expect(down, g.experts * g.hidden, g.expert_width);
    for (std::uint64_t expert = 0; expert < g.experts; ++expert) {
        const auto e = m + "experts/" + std::to_string(expert) + "/";
        plan.row_runs(e + "gate", gate, {{expert * g.expert_width, g.expert_width}}, g.hidden);
        plan.read_by(e + "gate", input, gate);
        plan.row_runs(e + "up", up, {{expert * g.expert_width, g.expert_width}}, g.hidden);
        plan.read_by(e + "up", input, up);
        plan.row_runs(e + "down", down, {{expert * g.hidden, g.hidden}}, g.expert_width);
        plan.read_by(e + "down", e + "product", down);
    }
}

void plan_ple(Plan& plan, const Geometry& g, const std::string& gguf, const std::string& p) {
    const auto key = gguf + "ple_key.weight", value = gguf + "ple_value.weight";
    plan.expect(key, g.width(), g.hidden);
    plan.whole(p + "ple/key", key);
    plan.read_by(p + "ple/key", p + "ple/embedding", key);
    plan.expect(value, g.hidden, g.hidden);
    plan.whole(p + "ple/value", value);
    plan.read_by(p + "ple/value", p + "ple/embedding", value);
    for (const auto& [suffix, role] : {std::pair{"ple_norm_key.weight", "ple/norm_key"},
                                       {"ple_norm_query.weight", "ple/norm_query"},
                                       {"ple_norm_conv.weight", "ple/norm_conv"}}) {
        const auto tensor = gguf + suffix;
        plan.expect_words(tensor, g.width());
        plan.computed(p + role, tensor, {g.width()}, "bf16", DerivedTransform::NormCentre);
    }
    const auto conv = gguf + "ple_conv1d.weight";
    plan.expect_cast_words(conv, g.width() * g.taps);
    plan.computed(p + "ple/convolution", conv, {g.width(), g.taps}, "bf16", DerivedTransform::CastWidth);
}

} // namespace

artifact::LoadPlan plan_qwen4exp_gguf(const artifact::Reader& reader) {
    if (!reader.gguf()) { refuse("Qwen4Exp GGUF plan: entry is not GGUF"); }
    const auto config = native_qwen4exp_config(*reader.gguf());
    const auto geometry = geometry_of(config);
    if (config.value("fp32_direct", false) || config.value("latent_moe", false) ||
        config.value("hc_prefill_inject", false) || config.value("expert_output_scales", false)) {
        refuse("Qwen4Exp GGUF plan: preserve/latent/injected output-scale variants are not implemented");
    }
    Plan plan(reader.directory(), *reader.gguf());
    plan.config(config);
    plan.whole("text/token_embedding", "token_embd.weight");
    plan.whole("text/output_head", "output.weight");
    plan.read_by("text/output_head", "text/final_hidden", "output.weight");
    plan.read_by("text/output_head", "mtp/final_hidden", "output.weight");
    plan.read_by("text/output_head", "dflash2/final_hidden", "output.weight");
    plan_hc(plan, geometry, "text/final_mixer/", "output_hc_", false);
    for (std::uint64_t layer = 0; layer < geometry.layers; ++layer) {
        const auto gguf = "blk." + std::to_string(layer) + ".";
        const auto p = "text/layers/" + std::to_string(layer) + "/";
        plan_hc(plan, geometry, p + "attn_hc/", gguf + "hc_attn_", true);
        plan_hc(plan, geometry, p + "mlp_hc/", gguf + "hc_ffn_", true);
        if (geometry.full_attention[layer]) {
            plan_attention(plan, geometry, gguf, p);
        } else {
            plan_gdn(plan, geometry, gguf, p);
        }
        plan_moe(plan, geometry, gguf, p);
        if (std::any_of(geometry.ple_layers.begin(), geometry.ple_layers.end(),
                        [layer](const Json& value) { return value.get<std::uint64_t>() == layer; })) {
            plan_ple(plan, geometry, gguf, p);
        }
    }
    plan.audit(geometry.layers);
    return plan.result();
}

artifact::LoadPlan plan_qwen4exp_mtp(const artifact::Reader& reader,
                                     const artifact::Json& text_config) {
    if (!reader.gguf()) { refuse("Qwen4Exp MTP plan: entry is not GGUF"); }
    const auto layers = field(text_config, "num_hidden_layers");
    const auto hidden = field(text_config, "hidden_size");
    const auto hc_count = field(text_config, "hc_count");
    const auto block = layers;
    const auto gguf = "blk." + std::to_string(block) + ".";
    const auto nextn = gguf + "nextn.";
    if (!reader.gguf()->holds(nextn + "eh_proj.weight") ||
        !reader.gguf()->holds(gguf + "attn_q.weight")) {
        refuse("Qwen4Exp MTP plan: the independent GGUF has no MTP block at blk." +
               std::to_string(block));
    }
    const auto width = hc_count * hidden;
    Plan plan(reader.directory(), *reader.gguf());
    plan.component("mtp", Json{
        {"architectures", Json::array({"Qwen4ExpMTP"})},
        {"rope_theta", text_config.at("rope_parameters").at("rope_theta")},
        {"num_experts", field(text_config, "num_experts")},
    });
    plan.computed("mtp/embedding_norm", nextn + "enorm.weight", {hidden}, "bf16",
                  DerivedTransform::NormCentre);
    plan.computed("mtp/hidden_norm", nextn + "hnorm.weight", {width}, "bf16",
                  DerivedTransform::NormCentre);
    plan.gathered_columns("mtp/fc_embedding", nextn + "eh_proj.weight", 0, hidden);
    plan.read_by("mtp/fc_embedding", "mtp/embedding_normalized", nextn + "eh_proj.weight");
    plan.gathered_columns("mtp/fc_hidden", nextn + "eh_proj.weight", hidden, 2 * hidden);
    plan.read_by("mtp/fc_hidden", "mtp/hidden_normalized", nextn + "eh_proj.weight");
    plan_hc(plan, geometry_of(text_config), "mtp/final_mixer/", nextn + "hc_head_", false);
    plan_hc(plan, geometry_of(text_config), "mtp/layer/attn_hc/", gguf + "hc_attn_", true);
    plan_hc(plan, geometry_of(text_config), "mtp/layer/mlp_hc/", gguf + "hc_ffn_", true);
    plan_attention(plan, geometry_of(text_config), gguf, "mtp/layer/");
    plan_moe(plan, geometry_of(text_config), gguf, "mtp/layer/");
    return plan.result();
}

artifact::LoadPlan plan_qwen4exp_dflash2(const artifact::Reader& reader,
                                         const artifact::Json& text_config) {
    if (!reader.gguf()) { refuse("Qwen4Exp DFlash2 plan: entry is not GGUF"); }
    const auto& catalog = *reader.gguf();
    if (catalog.architecture() != "dflash") {
        refuse("Qwen4Exp DFlash2 plan: expected general.architecture=dflash, got '" +
               catalog.architecture() + "'");
    }
    const auto count = [&](std::string_view key) -> std::uint64_t {
        const auto value = catalog.cardinal(key);
        if (!value || *value == 0) {
            refuse("Qwen4Exp DFlash2 plan: metadata lacks positive " + std::string(key));
        }
        return *value;
    };
    const auto real_val = [&](std::string_view key) -> double {
        const auto value = catalog.real(key);
        if (!value) {
            refuse("Qwen4Exp DFlash2 plan: metadata lacks real " + std::string(key));
        }
        return *value;
    };
    const auto layers        = count("dflash.block_count");
    const auto hidden        = count("dflash.embedding_length");
    const auto text_hidden   = field(text_config, "hidden_size");
    if (hidden != text_hidden) {
        refuse("Qwen4Exp DFlash2 plan: hidden_size mismatch with text model");
    }
    const auto intermediate  = count("dflash.feed_forward_length");
    const auto heads         = count("dflash.attention.head_count");
    const auto kv_heads      = count("dflash.attention.head_count_kv");
    const auto head_dim      = count("dflash.attention.key_length");
    if (count("dflash.attention.value_length") != head_dim) {
        refuse("Qwen4Exp DFlash2 plan: key_length and value_length differ");
    }
    const auto max_pos       = count("dflash.context_length");
    const auto rms_eps       = real_val("dflash.attention.layer_norm_rms_epsilon");
    const auto rope_theta    = real_val("dflash.rope.freq_base");
    const auto conv_kernel   = count("dflash.conv_kernel_size");
    const auto conv_group    = count("dflash.conv_group_size");
    const auto selector_rank = count("dflash.selector_rank");
    const auto selector_topk = count("dflash.selector_top_k");
    const auto mask_token    = catalog.cardinal("tokenizer.ggml.mask_token_id");
    if (!mask_token) {
        refuse("Qwen4Exp DFlash2 plan: metadata lacks tokenizer.ggml.mask_token_id");
    }
    const auto taps_arr = catalog.array("dflash.target_layers");
    if (!taps_arr || taps_arr->empty()) {
        refuse("Qwen4Exp DFlash2 plan: metadata lacks dflash.target_layers");
    }
    Json target_layer_ids = Json::array();
    for (const auto& entry : *taps_arr) {
        const auto idx = entry.cardinal();
        if (!idx || *idx == 0) {
            refuse("Qwen4Exp DFlash2 plan: invalid 1-based layer index in dflash.target_layers");
        }
        target_layer_ids.push_back(*idx - 1);
    }
    const auto pattern_arr = catalog.array("dflash.attention.sliding_window_pattern");
    if (!pattern_arr || pattern_arr->size() != layers) {
        refuse("Qwen4Exp DFlash2 plan: invalid dflash.attention.sliding_window_pattern");
    }
    Json layer_types = Json::array();
    bool has_sliding = false;
    for (const auto& entry : *pattern_arr) {
        const auto sliding = entry.flag();
        if (!sliding) {
            refuse("Qwen4Exp DFlash2 plan: non-boolean entry in sliding_window_pattern");
        }
        if (*sliding) {
            layer_types.push_back("sliding_attention");
            has_sliding = true;
        } else {
            layer_types.push_back("full_attention");
        }
    }
    Json dflash_cfg{
        {"target_layer_ids", std::move(target_layer_ids)},
        {"mask_token_id", *mask_token},
        {"conv_kernel_size", conv_kernel},
        {"conv_group_size", conv_group},
        {"selector_rank", selector_rank},
        {"selector_top_k", selector_topk},
    };
    if (const auto causal = catalog.flag("dflash.attention.causal"); causal && *causal) {
        dflash_cfg["causal"] = true;
        // SGLang/SpecForge Qwen4Exp causal DFlash2 drafters tap block l+1's HC attention read.
        dflash_cfg["target_feature"] = "attention_read";
    }
    if (const auto feat = catalog.text("dflash.target_feature"); feat && !feat->empty()) {
        dflash_cfg["target_feature"] = std::string(*feat);
    }
    Json config{
        {"architectures", Json::array({"DFlash2DraftModel"})},
        {"model_type", "qwen3"},
        {"intermediate_size", intermediate},
        {"num_attention_heads", heads},
        {"num_key_value_heads", kv_heads},
        {"head_dim", head_dim},
        {"num_hidden_layers", layers},
        {"max_position_embeddings", max_pos},
        {"rms_norm_eps", rms_eps},
        {"rope_parameters", Json{{"rope_theta", rope_theta}}},
        {"layer_types", std::move(layer_types)},
        {"dflash_config", std::move(dflash_cfg)},
    };
    if (has_sliding) {
        config["sliding_window"] = count("dflash.attention.sliding_window");
    }

    Plan plan(reader.directory(), catalog);
    plan.component("dflash2", std::move(config));

    const std::string n = "dflash2/";
    plan.whole(n + "feature_projection", "fc.weight");
    plan.read_by(n + "feature_projection", n + "target_features", "fc.weight");
    plan.computed(n + "context_norm", "enc.output_norm.weight", {hidden}, "bf16",
                  DerivedTransform::CastWidth);
    plan.computed(n + "final_norm", "output_norm.weight", {hidden}, "bf16",
                  DerivedTransform::CastWidth);

    for (std::uint64_t l = 0; l < layers; ++l) {
        const auto g = "blk." + std::to_string(l) + ".";
        const auto p = n + "layers/" + std::to_string(l) + "/";
        plan.computed(p + "input_norm", g + "attn_norm.weight", {hidden}, "bf16",
                      DerivedTransform::CastWidth);
        plan.computed(p + "post_attention_norm", g + "ffn_norm.weight", {hidden}, "bf16",
                      DerivedTransform::CastWidth);
        plan.whole(p + "attention/query", g + "attn_q.weight");
        plan.read_by(p + "attention/query", p + "query_projection_input", g + "attn_q.weight");
        plan.whole(p + "attention/key", g + "attn_k.weight");
        plan.read_by(p + "attention/key", p + "query_projection_input", g + "attn_k.weight");
        plan.whole(p + "attention/value", g + "attn_v.weight");
        plan.read_by(p + "attention/value", p + "query_projection_input", g + "attn_v.weight");
        plan.whole(p + "attention/context_key", g + "attn_k.weight");
        plan.read_by(p + "attention/context_key", n + "context_input", g + "attn_k.weight");
        plan.whole(p + "attention/context_value", g + "attn_v.weight");
        plan.read_by(p + "attention/context_value", n + "context_input", g + "attn_v.weight");
        plan.computed(p + "attention/query_norm", g + "attn_q_norm.weight", {head_dim}, "bf16",
                      DerivedTransform::CastWidth);
        plan.computed(p + "attention/key_norm", g + "attn_k_norm.weight", {head_dim}, "bf16",
                      DerivedTransform::CastWidth);
        plan.whole(p + "attention/output", g + "attn_output.weight");
        plan.read_by(p + "attention/output", p + "attention_output", g + "attn_output.weight");
        plan.whole(p + "mlp/gate", g + "ffn_gate.weight");
        plan.read_by(p + "mlp/gate", p + "mlp_input", g + "ffn_gate.weight");
        plan.whole(p + "mlp/up", g + "ffn_up.weight");
        plan.read_by(p + "mlp/up", p + "mlp_input", g + "ffn_up.weight");
        plan.whole(p + "mlp/down", g + "ffn_down.weight");
        plan.read_by(p + "mlp/down", p + "mlp_product", g + "ffn_down.weight");
        plan.computed(p + "attention_conv/base_kernel", g + "attn_conv_base",
                      {2, conv_kernel, hidden}, "bf16", DerivedTransform::CastWidth);
        plan.whole(p + "attention_conv/kernel_projection", g + "attn_conv_proj.weight");
        plan.read_by(p + "attention_conv/kernel_projection", p + "attention_conv_input",
                     g + "attn_conv_proj.weight");
        plan.computed(p + "mlp_conv/base_kernel", g + "ffn_conv_base",
                      {2, conv_kernel, hidden}, "bf16", DerivedTransform::CastWidth);
        plan.whole(p + "mlp_conv/kernel_projection", g + "ffn_conv_proj.weight");
        plan.read_by(p + "mlp_conv/kernel_projection", p + "mlp_conv_input",
                     g + "ffn_conv_proj.weight");
    }

    plan.whole(n + "candidate_selector/hidden_projection", "selector_hidden.weight");
    plan.read_by(n + "candidate_selector/hidden_projection", n + "final_hidden",
                 "selector_hidden.weight");
    plan.whole(n + "candidate_selector/predecessor_codebook", "selector_predecessor.weight");
    plan.whole(n + "candidate_selector/successor_codebook", "selector_successor.weight");
    return plan.result();
}

artifact::LoadPlan plan_qwen4exp_ngram(const artifact::Reader& reader,
                                       const artifact::Json& text_config,
                                       std::string_view table_sha256,
                                       bool full_sha256) {
    if (!reader.gguf()) { refuse("Qwen4Exp n-gram plan: entry is not GGUF"); }
    const auto text = parse_text_config(text_config);
    const auto expected = derive_ngram_hash_constants(text.ngram);
    const auto tensor = reader.find("per_layer_token_embd.weight");
    const auto& object = reader.directory().tensor(tensor);
    if (object.shape != artifact::Shape{expected.rows, text.ngram_width()}) {
        refuse("Qwen4Exp n-gram plan: the table's shape differs from the hash constants: expected " +
               std::to_string(expected.rows) + " by " + std::to_string(text.ngram_width()) +
               ", actual " + std::to_string(object.shape[0]) + " by " +
               std::to_string(object.shape[1]));
    }
    std::string digest;
    if (!table_sha256.empty()) {
        if (table_sha256.size() != 64 ||
            table_sha256.find_first_not_of("0123456789abcdef") != std::string_view::npos) {
            refuse("Qwen4Exp n-gram plan: the bundle's table SHA-256 must be 64 lowercase hex digits");
        }
        digest = table_sha256;
    } else if (full_sha256) {
        models::qwen3_5::frontend::Sha256Stream stream;
        constexpr std::size_t window_bytes = 64ULL << 20;
        artifact::Bytes window(window_bytes);
        for (std::uint64_t offset = 0; offset < object.bytes;) {
            const auto count = static_cast<std::size_t>(
                std::min<std::uint64_t>(window_bytes, object.bytes - offset));
            std::span<std::byte> destination(window.data(), count);
            reader.read_object_range(tensor, offset, destination);
            stream.update(std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(destination.data()), destination.size()));
            offset += count;
        }
        digest = models::qwen3_5::frontend::sha256_hex(stream.finish());
    } else {
        // Fast structural + head/mid/tail sampled fingerprint for native GGUF tables when no
        // expected cryptographic table_sha256 needs to be verified against a .ninfer model.
        models::qwen3_5::frontend::Sha256Stream stream;
        const auto feed_str = [&](std::string_view s) {
            stream.update(std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(s.data()), s.size()));
        };
        const auto feed_u64 = [&](std::uint64_t v) {
            std::uint8_t buf[8];
            for (int i = 0; i < 8; ++i) { buf[i] = static_cast<std::uint8_t>((v >> (i * 8)) & 0xff); }
            stream.update(buf);
        };
        feed_str("gguf-ngram-fast-v1");
        feed_str(object.format);
        feed_u64(object.shape[0]);
        feed_u64(object.shape[1]);
        feed_u64(object.bytes);
        constexpr std::uint64_t kSampleBytes = 1ULL << 20;
        if (object.bytes <= 3 * kSampleBytes) {
            artifact::Bytes buf(static_cast<std::size_t>(object.bytes));
            reader.read_object_range(tensor, 0, buf);
            stream.update(std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(buf.data()), buf.size()));
        } else {
            artifact::Bytes buf(static_cast<std::size_t>(kSampleBytes));
            const std::array<std::uint64_t, 3> offsets{
                0, (object.bytes - kSampleBytes) / 2, object.bytes - kSampleBytes};
            for (const std::uint64_t off : offsets) {
                feed_u64(off);
                reader.read_object_range(tensor, off, buf);
                stream.update(std::span<const std::uint8_t>(
                    reinterpret_cast<const std::uint8_t*>(buf.data()), buf.size()));
            }
        }
        digest = models::qwen3_5::frontend::sha256_hex(stream.finish());
    }
    Plan plan(reader.directory(), *reader.gguf());
    plan.component("ngram", Json{
        {"architectures", Json::array({"Qwen4ExpNgramTable"})},
        {"model_type", "ngram"},
        {"vocab_size", text.vocab_size},
        {"eos_token_id", text.eos_token_id},
        {"ngram_size", text.ngram.ngram_size},
        {"heads_per_ngram", text.ngram.heads_per_ngram},
        {"row_width", text.ngram_width()},
        {"rows", expected.rows},
        {"multipliers", expected.multipliers},
        {"head_vocab", expected.head_vocab},
        {"head_offset", expected.head_offset},
        {"format", object.format},
        {"table_sha256", digest},
    });
    const auto handle = plan.object("per_layer_token_embd.weight");
    const std::pair<std::uint64_t, std::uint64_t> whole[]{{0, plan.elements(handle)}};
    plan.runs("ngram/table", handle, whole);
    return plan.result();
}

artifact::LoadPlan plan_qwen4exp_vision(const artifact::Reader& reader) {
    if (!reader.gguf()) { refuse("Qwen4Exp Vision plan: entry is not GGUF"); }
    const auto& catalog = *reader.gguf();
    const auto count = [&](std::string_view key) {
        const auto value = catalog.cardinal(key);
        if (!value || *value == 0) { throw ArtifactError(catalog.entry().string() +
            ": CLIP metadata lacks " + std::string(key));
        }
        return *value;
    };
    const auto depth = count("clip.vision.block_count");
    const auto hidden = count("clip.vision.embedding_length");
    const auto intermediate = count("clip.vision.feed_forward_length");
    const auto heads = count("clip.vision.attention.head_count");
    const auto patch = count("clip.vision.patch_size");
    const auto merge = count("clip.vision.spatial_merge_size");
    const auto image = count("clip.vision.image_size");
    const auto positions = (image / patch) * (image / patch);
    Json config{{"model_type", "qwen3_5_moe_vision"},
                {"depth", depth},
                {"hidden_size", hidden},
                {"intermediate_size", intermediate},
                {"num_heads", heads},
                {"patch_size", patch},
                {"temporal_patch_size", 2},
                {"spatial_merge_size", merge},
                {"num_position_embeddings", positions},
                {"direct_format", "bf16"}};
    Plan plan(reader.directory(), catalog);
    plan.component("vision", config);

    const auto patch_width = 3 * 2 * patch * patch;
    plan.concatenated("vision/patch_embedding", "v.patch_embd.weight", "v.patch_embd.weight.1",
                      {hidden, patch_width}, patch * patch);
    plan.read_by("vision/patch_embedding", "vision/patch_input", "v.patch_embd.weight");
    plan.computed("vision/patch_embedding_bias", "v.patch_embd.bias", {hidden}, "bf16",
                  DerivedTransform::CastWidth);
    plan.computed("vision/position_embedding", "v.position_embd.weight", {positions, hidden}, "bf16",
                  DerivedTransform::CastWidth);
    for (std::uint64_t layer = 0; layer < depth; ++layer) {
        const auto g = "v.blk." + std::to_string(layer) + ".";
        const auto p = "vision/layers/" + std::to_string(layer) + "/";
        for (const auto& [suffix, role] : {std::pair{"ln1", "norm1"}, {"ln2", "norm2"}}) {
            plan.computed(p + role + "_weight", g + suffix + ".weight", {hidden}, "bf16",
                          DerivedTransform::CastWidth);
            plan.computed(p + role + "_bias", g + suffix + ".bias", {hidden}, "bf16",
                          DerivedTransform::CastWidth);
        }
        const auto qkv = g + "attn_qkv.weight";
        plan.fused_qkv(p + "attention/", qkv, hidden, hidden, false);
        plan.read_by(p + "attention/query", p + "attention_input", qkv);
        plan.read_by(p + "attention/key", p + "attention_input", qkv);
        plan.read_by(p + "attention/value", p + "attention_input", qkv);
        plan.fused_qkv(p + "attention/", g + "attn_qkv.bias", hidden, 1, true);
        const auto output = g + "attn_out.weight";
        plan.cast(p + "attention/output", output);
        plan.read_by(p + "attention/output", p + "attention_output", output);
        plan.computed(p + "attention/output_bias", g + "attn_out.bias", {hidden}, "bf16",
                      DerivedTransform::CastWidth);
        for (const auto& [tensor, role] : {std::pair{"ffn_up.weight", "mlp/fc1"},
                                           {"ffn_down.weight", "mlp/fc2"}}) {
            const auto matrix = g + tensor;
            plan.cast(p + role, matrix);
            plan.read_by(p + role, role == "mlp/fc1" ? p + "mlp_input" : p + "mlp_activation",
                         matrix);
        }
        plan.computed(p + "mlp/fc1_bias", g + "ffn_up.bias", {intermediate}, "bf16",
                      DerivedTransform::CastWidth);
        plan.computed(p + "mlp/fc2_bias", g + "ffn_down.bias", {hidden}, "bf16",
                      DerivedTransform::CastWidth);
    }
    plan.computed("vision/merger/norm_weight", "v.post_ln.weight", {hidden}, "bf16",
                  DerivedTransform::CastWidth);
    plan.computed("vision/merger/norm_bias", "v.post_ln.bias", {hidden}, "bf16",
                  DerivedTransform::CastWidth);
    const auto merger = merge * merge * hidden;
    const auto output_hidden = catalog.tensor("mm.2.weight").rows();
    plan.cast("vision/merger/fc1", "mm.0.weight");
    plan.read_by("vision/merger/fc1", "vision/merger/input", "mm.0.weight");
    plan.computed("vision/merger/fc1_bias", "mm.0.bias", {merger}, "bf16",
                  DerivedTransform::CastWidth);
    plan.cast("vision/merger/fc2", "mm.2.weight");
    plan.read_by("vision/merger/fc2", "vision/merger/activation", "mm.2.weight");
    plan.computed("vision/merger/fc2_bias", "mm.2.bias", {output_hidden}, "bf16",
                  DerivedTransform::CastWidth);
    return plan.result();
}

void adopt_qwen4exp_gguf(artifact::Reader& reader, bool include_embedded_ngram) {
    if (!reader.gguf()) { return; }
    reader.adopt_plan(plan_qwen4exp_gguf(reader));
    if (include_embedded_ngram && reader.gguf()->holds("per_layer_token_embd.weight")) {
        reader.adopt_plan(plan_qwen4exp_ngram(reader, native_qwen4exp_config(*reader.gguf())));
    }
    reader.adopt_resource_bytes(models::qwen3_5::loading::native_qwen35_frontend(*reader.gguf()));
}

} // namespace ninfer::models::qwen4_exp
