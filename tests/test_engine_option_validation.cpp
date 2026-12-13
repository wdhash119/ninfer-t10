// The options an Engine refuses before it touches a device.
//
// `validate_engine_options` is the first thing `construct_model` runs, and the only place a run's
// artifact path is judged. A `.gguf` release is opened where it lies and made loadable by a plan, so a
// rule that admitted only `.ninfer` and `.ninfer-bundle` refused every direct load before the Reader
// was asked to open one -- the plan that gives a release its components, bindings and Uses was
// unreachable from the Engine. These checks pin that rule where `construct_model` calls it, together
// with a few of the bounds beside it, so widening it never widens the rest.
//
// Links ninfer::engine only: the check reads options and opens nothing.
#include "runtime/engine/model_instance.h"

#include <iostream>
#include <string>
#include <utility>

namespace {

using ninfer::EngineOptions;

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::cerr << "FAILED: " << what << '\n';
        ++failures;
    }
}

// Whether these options are ones an Engine could start with, and the reason when they are not.
bool accepts(const EngineOptions& options, std::string* why = nullptr) {
    try {
        ninfer::runtime::validate_engine_options(options);
        return true;
    } catch (const std::exception& error) {
        if (why != nullptr) { *why = error.what(); }
        return false;
    }
}

EngineOptions with_path(std::string path) {
    EngineOptions options;
    options.artifact_path = std::move(path);
    return options;
}

} // namespace

int main() {
    // The three containers a Reader can open. A release in place has to pass this check or the
    // load never reaches `adopt_gguf_plan`, which is what turns its tensors into parameters.
    check(accepts(with_path("models/qwen3.8-27b-q4_k.gguf")),
          "a .gguf release is an artifact path");
    check(accepts(with_path("models/qwen3.8-27b.ninfer")),
          "a .ninfer artifact is an artifact path");
    check(accepts(with_path("models/qwen3.8-27b.ninfer-bundle")),
          "a .ninfer-bundle manifest is one too");
    check(accepts(with_path("models/qwen4.gguf-bundle")),
          "a native multi-component .gguf-bundle manifest is also accepted");

    std::string why;
    check(!accepts(with_path("models/qwen3.8-27b.gguf.part"), &why),
          "a part-downloaded release is not an artifact path");
    check(why.find(".gguf") != std::string::npos,
          "and the refusal names the containers it accepts");
    check(!accepts(with_path("models/weights.bin")), "a bare weights file is not one either");
    check(!accepts(EngineOptions{}), "an empty path is refused");

    // The bounds this function owns beside the path, so a widening that stopped refusing anything
    // else would show here rather than at a startup that allocated the wrong thing.
    auto no_context          = with_path("model.ninfer");
    no_context.max_context   = 0;
    check(!accepts(no_context), "a zero context window is refused");
    auto no_lanes            = with_path("model.ninfer");
    no_lanes.max_concurrency = 0;
    check(!accepts(no_lanes), "a zero concurrency is refused");
    auto no_capacity         = with_path("model.ninfer");
    no_capacity.kv_capacity  = ninfer::KvCapacityPolicy::explicit_capacity(0);
    check(!accepts(no_capacity), "an explicit KV capacity of zero is refused");
    auto no_timeout            = with_path("model.ninfer");
    no_timeout.pending_timeout_ms = 0;
    check(!accepts(no_timeout), "a zero pending timeout is refused");

    // The persistent disk KV tier names its directories after the artifact's id, and a `.gguf`'s id is
    // structural -- architecture, tensor count, shard lengths -- so two releases of one shape would share
    // it and one could restore another's KV after a restart. A direct load has no content address to
    // scope it by, so the pair is refused rather than silently scoped by a name that does not identify
    // the model. Every other form of the cache is untouched, and so is the same tier on an artifact.
    {
        auto direct_disk_kv            = with_path("models/qwen3.8-27b-q4_k.gguf");
        direct_disk_kv.context_cache.disk_kv_path = "/var/cache/ninfer/kv";
        std::string refused;
        check(!accepts(direct_disk_kv, &refused),
              "a direct .gguf load with a persistent disk KV tier is refused");
        check(refused.find("--disk-kv-path") != std::string::npos &&
                  refused.find("content-addressed") != std::string::npos,
              "and the refusal names the flag and what would qualify in its place");

        auto bundle_disk_kv = direct_disk_kv;
        bundle_disk_kv.artifact_path = "models/qwen4.gguf-bundle";
        check(!accepts(bundle_disk_kv),
              "a native GGUF bundle has the same structural-id persistent-KV refusal");

        auto artifact_disk_kv = with_path("models/qwen3.8-27b.ninfer");
        artifact_disk_kv.context_cache.disk_kv_path = "/var/cache/ninfer/kv";
        check(accepts(artifact_disk_kv),
              "the same tier on a .ninfer artifact is what it exists for");

        auto gguf_without_a_tier = with_path("models/qwen3.8-27b-q4_k.gguf");
        gguf_without_a_tier.context_cache.disk_kv_capacity_bytes = 1ULL << 32;
        check(accepts(gguf_without_a_tier),
              "a capacity with no path selects no tier, so a direct load is unaffected");
    }

    if (failures != 0) {
        std::cerr << failures << " engine option checks failed\n";
        return 1;
    }
    std::cout << "engine option validation checks passed\n";
    return 0;
}
