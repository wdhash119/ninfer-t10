#include "artifact/bundle.h"
#include "artifact/xxh3.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct TemporaryDirectory {
    std::filesystem::path path;
    TemporaryDirectory() {
        path = std::filesystem::temp_directory_path() /
               ("ninfer-gguf-bundle-" + std::to_string(
                    std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TemporaryDirectory() { std::error_code error; std::filesystem::remove_all(path, error); }
};

std::string bytes_of(const std::filesystem::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    out << bytes;
    out.close();
    return ninfer::artifact::format_xxh3_hex(ninfer::artifact::xxh3_64bits(
        std::span<const std::byte>(reinterpret_cast<const std::byte*>(bytes.data()), bytes.size())));
}

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

template<typename F>
void refuses(F&& check, const char* message) {
    try {
        check();
    } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

} // namespace

int main() {
    try {
        TemporaryDirectory temp;
        const auto first = temp.path / "model-text-00001-of-00002.gguf";
        const auto second = temp.path / "model-text-00002-of-00002.gguf";
        const auto vision = temp.path / "model-vision.gguf";
        const auto first_hash = bytes_of(first, "GGUF first shard");
        const auto second_hash = bytes_of(second, "GGUF second shard");
        const auto vision_hash = bytes_of(vision, "GGUF vision");
        const auto manifest = temp.path / "model.gguf-bundle";
        write_text(manifest, R"({
  "format":"gguf-bundle-v1", "name":"model",
  "components": {
    "text": {
      "path":"model-text-00001-of-00002.gguf", "bytes":16, "xxh3":")" + first_hash + R"(",
      "shards":[
        {"path":"model-text-00001-of-00002.gguf", "bytes":16, "xxh3":")" + first_hash + R"("},
        {"path":"model-text-00002-of-00002.gguf", "bytes":17, "xxh3":")" + second_hash + R"("}
      ]
    },
    "vision": {"path":"model-vision.gguf", "bytes":11, "xxh3":")" + vision_hash + R"("}
  }
})");
        const auto loaded = ninfer::artifact::load_bundle(manifest, true);
        require(loaded.format == "gguf-bundle-v1" && loaded.components.at("text").shards.size() == 2,
                "native manifest and both shard records load with verified hashes");
        const auto resolved = ninfer::artifact::resolve_bundle(manifest, true);
        require(resolved.base_artifact == first && resolved.overlays.empty() &&
                    resolved.components.contains("vision") && resolved.ngram_table.empty(),
                "native roles stay separate rather than becoming NInfer overlays");
        require(ninfer::artifact::is_bundle_path(manifest) &&
                    ninfer::artifact::is_gguf_bundle_path(manifest) &&
                    ninfer::artifact::is_artifact_or_bundle_path(manifest),
                "the native suffix is recognized by all three path predicates");

        auto wrong = manifest;
        wrong.replace_filename("wrong.gguf-bundle");
        std::string wrong_text = R"({
          "format":"gguf-bundle-v1", "components": {
            "text": {"path":"model-text-00001-of-00002.gguf", "bytes":16,
                     "shards":[{"path":"model-text-00001-of-00002.gguf", "bytes":15}]}
          }
        })";
        write_text(wrong, wrong_text);
        refuses([&] { (void)ninfer::artifact::load_bundle(wrong); },
                "a shard's declared byte count is checked");

        const auto legacy = temp.path / "legacy.ninfer-bundle";
        write_text(legacy, R"({
          "format":"ninfer-bundle-v1", "name":"legacy",
          "components": {
            "text":{"path":"model-text-00001-of-00002.gguf"},
            "vision":{"path":"model-vision.gguf"},
            "ple":{"path":"model-text-00002-of-00002.gguf"}
          }
        })");
        const auto old = ninfer::artifact::resolve_bundle(legacy);
        require(old.base_artifact == first && old.ngram_table == second &&
                    old.overlays == std::vector<std::filesystem::path>{vision},
                "legacy resolution still produces its base, PLE path and vision overlay");
        refuses([&] {
            const auto bad = temp.path / "bad.ninfer-bundle";
            std::filesystem::copy_file(manifest, bad);
            (void)ninfer::artifact::load_bundle(bad);
        }, "format and extension must agree");

        // Slim GGUF bundle: string paths, top-level architecture, components.shards, sidecar.
        const auto ple = temp.path / "model-ple.gguf";
        const auto draft = temp.path / "model-draft.gguf";
        (void)bytes_of(ple, "GGUF ple table");
        (void)bytes_of(draft, "GGUF mtp draft");
        const auto slim = temp.path / "slim.gguf-bundle";
        write_text(slim, R"({
  "format": "gguf-bundle-v1",
  "name": "Qwen4-Slim",
  "architecture": "qwen4exp",
  "components": {
    "text": "model-text-00001-of-00002.gguf",
    "shards": [
      "model-text-00001-of-00002.gguf",
      "model-text-00002-of-00002.gguf"
    ],
    "vision": "model-vision.gguf",
    "ple": "model-ple.gguf",
    "draft": "model-draft.gguf",
    "sidecar": "cache/model-sidecar.nids"
  }
})");
        const auto slim_resolved = ninfer::artifact::resolve_bundle(slim);
        require(slim_resolved.name == "Qwen4-Slim" && slim_resolved.architecture == "qwen4exp" &&
                    slim_resolved.base_artifact == first &&
                    slim_resolved.components.at("text").shards.size() == 2 &&
                    slim_resolved.components.at("text").shards[1].path == second &&
                    slim_resolved.components.at("vision").path == vision &&
                    slim_resolved.components.at("ple").path == ple &&
                    slim_resolved.components.at("draft").path == draft &&
                    slim_resolved.sidecar == (temp.path / "cache" / "model-sidecar.nids") &&
                    !slim_resolved.components.contains("shards") &&
                    !slim_resolved.components.contains("sidecar"),
                "slim manifest resolves string paths, shards, architecture and sidecar");

        // Minimal GGUF bundle: only format + components.text, omitted name defaults to stem.
        const auto minimal = temp.path / "minimal-qwen4.gguf-bundle";
        write_text(minimal, R"({
  "format": "gguf-bundle-v1",
  "components": {
    "text": "model-text-00001-of-00002.gguf"
  }
})");
        const auto min_resolved = ninfer::artifact::resolve_bundle(minimal);
        require(min_resolved.name == "minimal-qwen4" && min_resolved.architecture.empty() &&
                    min_resolved.base_artifact == first &&
                    min_resolved.components.at("text").shards.empty() &&
                    min_resolved.sidecar.empty() && min_resolved.components.size() == 1,
                "minimal manifest defaults name to stem and keeps optional roles absent");

        // Shorthand array for text shards.
        const auto array_text = temp.path / "array-text.gguf-bundle";
        write_text(array_text, R"({
  "format": "gguf-bundle-v1",
  "components": {
    "text": [
      "model-text-00001-of-00002.gguf",
      "model-text-00002-of-00002.gguf"
    ]
  }
})");
        const auto arr_resolved = ninfer::artifact::resolve_bundle(array_text);
        require(arr_resolved.base_artifact == first &&
                    arr_resolved.components.at("text").shards.size() == 2 &&
                    arr_resolved.components.at("text").shards[1].path == second,
                "array shorthand for text component populates path and shards");

        // Reject mismatched components.shards[0] and duplicate shard declarations.
        const auto bad_shards = temp.path / "bad-shards.gguf-bundle";
        write_text(bad_shards, R"({
  "format": "gguf-bundle-v1",
  "components": {
    "text": "model-text-00001-of-00002.gguf",
    "shards": ["model-text-00002-of-00002.gguf"]
  }
})");
        refuses([&] { (void)ninfer::artifact::load_bundle(bad_shards); },
                "components.shards[0] must match components.text");

        const auto dup_shards = temp.path / "dup-shards.gguf-bundle";
        write_text(dup_shards, R"({
  "format": "gguf-bundle-v1",
  "components": {
    "text": ["model-text-00001-of-00002.gguf", "model-text-00002-of-00002.gguf"],
    "shards": ["model-text-00001-of-00002.gguf", "model-text-00002-of-00002.gguf"]
  }
})");
        refuses([&] { (void)ninfer::artifact::load_bundle(dup_shards); },
                "cannot specify shards on both components.text and components.shards");

        // Slim .ninfer-bundle: string paths, optional name/architecture, ngram alias, sidecar.
        const auto slim_ninfer = temp.path / "slim-model.ninfer-bundle";
        write_text(slim_ninfer, R"({
  "format": "ninfer-bundle-v1",
  "architecture": "qwen4exp",
  "components": {
    "text": "model-text-00001-of-00002.gguf",
    "ngram": "model-ple.gguf",
    "vision": "model-vision.gguf",
    "draft": "model-draft.gguf",
    "sidecar": "cache/sidecar"
  }
})");
        const auto slim_ninfer_resolved = ninfer::artifact::resolve_bundle(slim_ninfer);
        require(slim_ninfer_resolved.name == "slim-model" &&
                    slim_ninfer_resolved.architecture == "qwen4exp" &&
                    slim_ninfer_resolved.base_artifact == first &&
                    slim_ninfer_resolved.ngram_table == ple &&
                    slim_ninfer_resolved.overlays ==
                        std::vector<std::filesystem::path>{vision, draft} &&
                    slim_ninfer_resolved.sidecar == (temp.path / "cache" / "sidecar"),
                "slim .ninfer-bundle resolves string paths, ngram alias, overlays and sidecar");

        const auto conflict_ninfer = temp.path / "conflict.ninfer-bundle";
        write_text(conflict_ninfer, R"({
  "format": "ninfer-bundle-v1",
  "components": {
    "text": "model-text-00001-of-00002.gguf",
    "ple": "model-ple.gguf",
    "ngram": "model-ple.gguf"
  }
})");
        refuses([&] { (void)ninfer::artifact::resolve_bundle(conflict_ninfer); },
                ".ninfer-bundle rejects ple and ngram together");

        // Role mapping and skip_roles precedence for CLI component overrides.
        const auto draft_roles = ninfer::artifact::bundle_roles_for_component("dflash2");
        require(draft_roles.size() == 2 && draft_roles.contains("draft") &&
                    draft_roles.contains("mtp"),
                "dflash2 overrides both draft and mtp bundle roles");
        const auto mtp_roles = ninfer::artifact::bundle_roles_for_component("mtp");
        require(mtp_roles.size() == 2 && mtp_roles.contains("draft") &&
                    mtp_roles.contains("mtp"),
                "mtp overrides both draft and mtp bundle roles");
        const auto ple_roles = ninfer::artifact::bundle_roles_for_component("ple");
        require(ple_roles.size() == 2 && ple_roles.contains("ple") &&
                    ple_roles.contains("ngram"),
                "ple overrides both ple and ngram bundle roles");
        const auto vision_roles = ninfer::artifact::bundle_roles_for_component("vision");
        require(vision_roles.size() == 1 && vision_roles.contains("vision"),
                "vision overrides vision bundle role");

        // Skipped roles are omitted without checking file existence or hashes, while text is kept.
        const auto override_gguf = temp.path / "override.gguf-bundle";
        write_text(override_gguf, R"({
  "format": "gguf-bundle-v1",
  "components": {
    "text": "model-text-00001-of-00002.gguf",
    "vision": "missing-vision.gguf",
    "mtp": "missing-mtp.gguf",
    "ple": "missing-ple.gguf",
    "sidecar": "cache/bundle-sidecar.nids"
  }
})");
        const ninfer::artifact::BundleRoleSet skip_gguf{
            "text", "vision", "draft", "mtp", "ple", "ngram", "sidecar"};
        const auto skipped_gguf = ninfer::artifact::resolve_bundle(override_gguf, true, skip_gguf);
        require(skipped_gguf.base_artifact == first && skipped_gguf.components.size() == 1 &&
                    skipped_gguf.components.contains("text") && skipped_gguf.sidecar.empty(),
                "skip_roles omits overridden .gguf-bundle components while preserving text");

        const auto override_ninfer = temp.path / "override.ninfer-bundle";
        write_text(override_ninfer, R"({
  "format": "ninfer-bundle-v1",
  "components": {
    "text": "model-text-00001-of-00002.gguf",
    "vision": "model-vision.gguf",
    "draft": "missing-draft.ninfer",
    "ple": "missing-ple.ninfer",
    "sidecar": "cache/bundle-sidecar"
  }
})");
        const ninfer::artifact::BundleRoleSet skip_ninfer{"draft", "mtp", "ple", "ngram", "sidecar"};
        const auto skipped_ninfer =
            ninfer::artifact::resolve_bundle(override_ninfer, false, skip_ninfer);
        require(skipped_ninfer.base_artifact == first && skipped_ninfer.ngram_table.empty() &&
                    skipped_ninfer.sidecar.empty() &&
                    skipped_ninfer.overlays == std::vector<std::filesystem::path>{vision},
                "skip_roles omits overridden .ninfer-bundle roles while keeping non-overridden overlays");

        std::cout << "gguf bundle checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
