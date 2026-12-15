#pragma once

#include "artifact/schema.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::artifact {

struct BundleComponent {
    std::filesystem::path path;
    std::string sha256;
    std::optional<std::uint64_t> xxh3;
    std::uint64_t bytes = 0;
    // GGUF split releases: every shard in order, including `path` as shards.front().
    std::vector<BundleComponent> shards;
};

using BundleComponents = std::map<std::string, BundleComponent, std::less<>>;
using BundleRoleSet    = std::set<std::string, std::less<>>;

// Maps a component name (e.g. "vision", "mtp", "dflash2", "dspark", "ple", "ngram", "loop",
// "sidecar") to the bundle manifest role(s) it overrides when explicitly provided on the CLI.
[[nodiscard]] BundleRoleSet bundle_roles_for_component(std::string_view component);

struct BundleManifest {
    std::string name;
    std::string format;
    std::string architecture;
    std::filesystem::path sidecar;
    BundleComponents components;
    Json metadata = Json::object();
};

[[nodiscard]] bool is_bundle_path(const std::filesystem::path& path) noexcept;
[[nodiscard]] bool is_gguf_bundle_path(const std::filesystem::path& path) noexcept;
[[nodiscard]] bool is_artifact_or_bundle_path(const std::filesystem::path& path) noexcept;

// Parses a `.ninfer-bundle` or `.gguf-bundle` manifest, resolves each non-skipped component's path
// relative to the manifest directory, verifies file existence & exact byte sizes, and optionally
// verifies XXH3 checksums. Roles listed in `skip_roles` (except the required `"text"` base) are
// omitted so explicit CLI component overrides take precedence without touching superseded files.
[[nodiscard]] BundleManifest load_bundle(const std::filesystem::path& manifest_path,
                                         bool verify_checksums = false,
                                         const BundleRoleSet& skip_roles = {});

// Resolves a `.ninfer-bundle` into base artifact path, optional standalone PLE table path, and
// component overlay paths (in deterministic order: vision, draft, loop, any others).
struct ResolvedBundle {
    std::filesystem::path base_artifact;
    std::filesystem::path ngram_table;
    std::filesystem::path sidecar;
    std::vector<std::filesystem::path> overlays;
    std::string name;
    std::string format;
    std::string architecture;
    // Native GGUF roles, including their complete shard records. Empty overlays for this format:
    // a second GGUF is a separately planned entry, never a NInfer overlay.
    BundleComponents components;
};

[[nodiscard]] ResolvedBundle resolve_bundle(const std::filesystem::path& manifest_path,
                                            bool verify_checksums = false,
                                            const BundleRoleSet& skip_roles = {});

} // namespace ninfer::artifact
