#pragma once

#include "artifact/schema.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::artifact {

struct BundleComponent {
    std::filesystem::path path;
    std::string sha256;
    std::optional<std::uint64_t> xxh3;
    std::uint64_t bytes = 0;
};

struct BundleManifest {
    std::string name;
    std::map<std::string, BundleComponent, std::less<>> components;
    Json metadata = Json::object();
};

[[nodiscard]] bool is_bundle_path(const std::filesystem::path& path) noexcept;
[[nodiscard]] bool is_artifact_or_bundle_path(const std::filesystem::path& path) noexcept;

// Parses a `.ninfer-bundle` manifest (format `ninfer-bundle-v1`), resolves each component's path
// relative to the manifest directory, verifies file existence & exact byte sizes, and optionally
// verifies XXH3 checksums.
[[nodiscard]] BundleManifest load_bundle(const std::filesystem::path& manifest_path,
                                         bool verify_checksums = false);

// Resolves a `.ninfer-bundle` into base artifact path, optional standalone PLE table path, and
// component overlay paths (in deterministic order: vision, draft, loop, any others).
struct ResolvedBundle {
    std::filesystem::path base_artifact;
    std::filesystem::path ngram_table;
    std::vector<std::filesystem::path> overlays;
    std::string name;
};

[[nodiscard]] ResolvedBundle resolve_bundle(const std::filesystem::path& manifest_path,
                                            bool verify_checksums = false);

} // namespace ninfer::artifact
