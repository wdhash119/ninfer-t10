#include "artifact/bundle.h"

#include "artifact/xxh3.h"

#include <algorithm>
#include <fstream>
#include <vector>

namespace ninfer::artifact {
namespace {

std::uint64_t hash_file_xxh3(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw ArtifactError(path.string() + ": cannot open bundle component"); }
    Xxh3Stream stream;
    std::vector<char> buf(4ULL << 20);
    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = in.gcount();
        if (got > 0) { stream.update(buf.data(), static_cast<std::size_t>(got)); }
    }
    if (!in.eof() && in.fail()) {
        throw ArtifactError(path.string() + ": read failed while hashing bundle component");
    }
    return stream.digest();
}

} // namespace

bool is_bundle_path(const std::filesystem::path& path) noexcept {
    return path.extension() == ".ninfer-bundle";
}

bool is_artifact_or_bundle_path(const std::filesystem::path& path) noexcept {
    const auto ext = path.extension();
    return ext == ".ninfer" || ext == ".ninfer-bundle";
}

BundleManifest load_bundle(const std::filesystem::path& manifest_path, bool verify_checksums) {
    std::ifstream in(manifest_path, std::ios::binary);
    if (!in) {
        throw ArtifactError(manifest_path.string() + ": cannot open .ninfer-bundle manifest");
    }
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const Json root = parse_json(content, manifest_path.string());
    require_members(root, {"format", "components"}, {"name", "created_by", "metadata"},
                    "ninfer-bundle");
    const std::string fmt = require_id(root.at("format"), "ninfer-bundle.format");
    if (fmt != "ninfer-bundle-v1") {
        throw ArtifactError(manifest_path.string() + ": unsupported bundle format " + fmt);
    }
    BundleManifest out;
    if (root.contains("name")) { out.name = require_id(root.at("name"), "ninfer-bundle.name"); }
    if (root.contains("metadata")) {
        if (!root.at("metadata").is_object()) {
            throw ArtifactError("ninfer-bundle.metadata must be an object");
        }
        out.metadata = root.at("metadata");
    }
    const auto& comps = root.at("components");
    if (!comps.is_object() || comps.empty()) {
        throw ArtifactError(manifest_path.string() + ": components must be a nonempty object");
    }
    const auto base_dir = manifest_path.parent_path();
    for (const auto& [role, entry] : comps.items()) {
        (void)require_id(Json(role), "bundle component role");
        require_members(entry, {"path"}, {"sha256", "xxh3", "bytes"}, "bundle component " + role);
        BundleComponent bc;
        const std::filesystem::path rel(require_id(entry.at("path"), role + ".path"));
        bc.path = rel.is_absolute() ? rel : (base_dir / rel);
        if (!std::filesystem::is_regular_file(bc.path)) {
            throw ArtifactError(manifest_path.string() + ": missing component '" + role + "' at " +
                                bc.path.string());
        }
        const std::uint64_t actual_bytes = std::filesystem::file_size(bc.path);
        if (entry.contains("bytes")) {
            bc.bytes = require_u64(entry.at("bytes"), role + ".bytes", true);
            if (bc.bytes != actual_bytes) {
                throw ArtifactError(manifest_path.string() + ": component '" + role + "' size is " +
                                    std::to_string(actual_bytes) + ", manifest expects " +
                                    std::to_string(bc.bytes));
            }
        } else {
            bc.bytes = actual_bytes;
        }
        if (entry.contains("sha256")) {
            bc.sha256 = require_id(entry.at("sha256"), role + ".sha256");
            if (bc.sha256.size() != 64 ||
                bc.sha256.find_first_not_of("0123456789abcdef") != std::string::npos) {
                throw ArtifactError(role + ".sha256 must be 64 lowercase hex digits");
            }
        }
        if (entry.contains("xxh3")) {
            const auto parsed = parse_xxh3_hex(require_id(entry.at("xxh3"), role + ".xxh3"));
            if (!parsed) {
                throw ArtifactError(role + ".xxh3 must be 16 lowercase hex digits");
            }
            bc.xxh3 = *parsed;
        }
        if (verify_checksums && bc.xxh3) {
            const std::uint64_t got = hash_file_xxh3(bc.path);
            if (got != *bc.xxh3) {
                throw ArtifactError(manifest_path.string() + ": component '" + role +
                                    "' XXH3 mismatch (got " + format_xxh3_hex(got) +
                                    ", expected " + format_xxh3_hex(*bc.xxh3) + ")");
            }
        }
        out.components.emplace(role, std::move(bc));
    }
    if (!out.components.contains("text")) {
        throw ArtifactError(manifest_path.string() + ": bundle requires a 'text' base component");
    }
    return out;
}

ResolvedBundle resolve_bundle(const std::filesystem::path& manifest_path, bool verify_checksums) {
    const BundleManifest manifest = load_bundle(manifest_path, verify_checksums);
    ResolvedBundle resolved;
    resolved.name          = manifest.name;
    resolved.base_artifact = manifest.components.at("text").path;
    if (const auto ple = manifest.components.find("ple"); ple != manifest.components.end()) {
        resolved.ngram_table = ple->second.path;
    }
    // Deterministic overlay attachment order: vision, draft/mtp, loop, then any extra components.
    const std::vector<std::string> preferred{"vision", "draft", "mtp", "loop"};
    for (const auto& role : preferred) {
        if (const auto it = manifest.components.find(role); it != manifest.components.end()) {
            resolved.overlays.push_back(it->second.path);
        }
    }
    for (const auto& [role, comp] : manifest.components) {
        if (role == "text" || role == "ple" ||
            std::find(preferred.begin(), preferred.end(), role) != preferred.end()) {
            continue;
        }
        resolved.overlays.push_back(comp.path);
    }
    return resolved;
}

} // namespace ninfer::artifact
