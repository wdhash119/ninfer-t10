// The real Qwen4-35B-A3B text plan, adopted by the ordinary artifact Reader without an HF checkpoint.
#include "models/qwen4_exp/load/gguf_plan.h"
#include "artifact/derived.h"
#include "artifact/reader.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

float word(const std::vector<std::byte>& bytes, std::size_t index) {
    float value;
    std::memcpy(&value, bytes.data() + index * 4, 4);
    return value;
}

} // namespace

int main() {
    const char* path = std::getenv("NINFER_TEST_GGUF");
    if (path == nullptr || *path == '\0') {
        std::cout << "skip: NINFER_TEST_GGUF is not set\n";
        return 77;
    }
    try {
        using namespace ninfer::artifact;
        Reader reader(path);
        auto plan = ninfer::models::qwen4_exp::plan_qwen4exp_gguf(reader);
        require(plan.semantics.components.contains("text"), "the plan supplies text config");
        reader.adopt_plan(plan);

        const auto& directory = reader.directory();
        require(directory.bindings.contains("text/token_embedding") &&
                    directory.bindings.contains("text/output_head") &&
                    directory.bindings.contains("text/final_mixer/norm"),
                "embedding, head and final HC are bound");
        require(directory.bindings.contains("text/layers/0/gdn/query"), "GDN is bound");
        require(directory.bindings.contains("text/layers/1/ple/key"), "PLE is bound");
        require(directory.bindings.contains("text/layers/3/attention/query"),
                "sparse-attention parameters are bound");
        const auto hc_use = directory.uses.find({"text/final_mixer/down", "text/final_mixer/normalized"});
        require(hc_use != directory.uses.end() &&
                    hc_use->second.activation_policy == ActivationPolicy::A16Only,
                "HC keeps its FP32 activation policy instead of inferring A8 from Q8_0");

        const auto& expert = directory.bindings.at("text/layers/0/moe/experts/1/gate");
        require(expert.parts.size() == 1 && expert.parts.front().begin == 512 * 2048,
                "expert 1 starts after expert 0's complete bank rows");

        const auto a_handle = reader.find("blk.0.ssm_a#log_negate_heads");
        const auto dt_handle = reader.find("blk.0.ssm_dt.bias#permute_heads");
        const auto a_source = reader.read_object(reader.find("blk.0.ssm_a"));
        const auto dt_source = reader.read_object(reader.find("blk.0.ssm_dt.bias"));
        const auto a_out = reader.read_object(a_handle);
        const auto dt_out = reader.read_object(dt_handle);
        require(a_out.size() == a_source.size() && dt_out.size() == dt_source.size(),
                "the small GDN vectors keep their element counts");
        for (std::uint64_t head = 0; head < 32; ++head) {
            const auto stored = (head % 2) * 16 + head / 2;
            require(word(a_out, head) == std::log(-word(a_source, stored)),
                    "ssm_a is log(-x) in grouped head order");
            require(word(dt_out, head) == word(dt_source, stored),
                    "ssm_dt.bias is permuted into grouped head order without changing values");
        }
        const auto spec = std::find_if(plan.derived.begin(), plan.derived.end(),
            [](const DerivedObject& object) { return object.transform == DerivedTransform::PermuteHeads; });
        require(spec != plan.derived.end() && spec->identity().find("16:1:32") != std::string::npos,
                "the new transform's cache identity includes its head widths");

        std::cout << "qwen4exp text plan checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
