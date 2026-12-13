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

        std::cout << "gguf bundle checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
