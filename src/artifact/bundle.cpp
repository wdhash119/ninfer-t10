#include "artifact/bundle.h"

#include "artifact/xxh3.h"

#include <algorithm>
#include <fstream>
#include <set>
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

std::filesystem::path resolve_rel_path(const std::string& raw,
                                       const std::filesystem::path& base_dir) {
    const std::filesystem::path rel(raw);
    return rel.is_absolute() ? rel : (base_dir / rel);
}

std::filesystem::path parse_sidecar_path(const Json& entry,
                                         const std::filesystem::path& base_dir) {
    if (entry.is_string()) {
        return resolve_rel_path(require_id(entry, "bundle component sidecar"), base_dir);
    }
    require_members(entry, {"path"}, {}, "bundle component sidecar");
    return resolve_rel_path(require_id(entry.at("path"), "sidecar.path"), base_dir);
}

BundleComponent parse_component(const Json& entry, const std::string& role,
                                const std::filesystem::path& base_dir,
                                const std::filesystem::path& manifest_path,
                                bool verify_checksums, bool allow_shards) {
    if (entry.is_string()) {
        BundleComponent bc;
        bc.path = resolve_rel_path(require_id(entry, role), base_dir);
        if (!std::filesystem::is_regular_file(bc.path)) {
            throw ArtifactError(manifest_path.string() + ": missing component '" + role + "' at " +
                                bc.path.string());
        }
        bc.bytes = std::filesystem::file_size(bc.path);
        return bc;
    }
    if (allow_shards && entry.is_array()) {
        if (entry.empty()) {
            throw ArtifactError(role + " must be a nonempty array of shard paths");
        }
        std::vector<BundleComponent> shards;
        shards.reserve(entry.size());
        for (std::size_t index = 0; index < entry.size(); ++index) {
            shards.push_back(parse_component(entry[index],
                                             role + "[" + std::to_string(index) + "]", base_dir,
                                             manifest_path, verify_checksums, false));
        }
        BundleComponent bc = shards.front();
        bc.shards = std::move(shards);
        return bc;
    }
    if (allow_shards) {
        require_members(entry, {"path"}, {"sha256", "xxh3", "bytes", "shards"},
                        "bundle component " + role);
    } else {
        require_members(entry, {"path"}, {"sha256", "xxh3", "bytes"},
                        "bundle component " + role);
    }
    BundleComponent bc;
    bc.path = resolve_rel_path(require_id(entry.at("path"), role + ".path"), base_dir);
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
        if (!parsed) { throw ArtifactError(role + ".xxh3 must be 16 lowercase hex digits"); }
        bc.xxh3 = *parsed;
    }
    if (verify_checksums && bc.xxh3 && !(allow_shards && entry.contains("shards"))) {
        const std::uint64_t got = hash_file_xxh3(bc.path);
        if (got != *bc.xxh3) {
            throw ArtifactError(manifest_path.string() + ": component '" + role +
                                "' XXH3 mismatch (got " + format_xxh3_hex(got) +
                                ", expected " + format_xxh3_hex(*bc.xxh3) + ")");
        }
    }
    if (entry.contains("shards")) {
        const auto& shards = entry.at("shards");
        if (!shards.is_array() || shards.empty()) {
            throw ArtifactError(role + ".shards must be a nonempty array");
        }
        for (std::size_t index = 0; index < shards.size(); ++index) {
            bc.shards.push_back(parse_component(shards[index],
                role + ".shards[" + std::to_string(index) + "]", base_dir, manifest_path,
                verify_checksums, false));
        }
        if (bc.path.lexically_normal() != bc.shards.front().path.lexically_normal()) {
            throw ArtifactError(role + ".path must be the same file as shards[0].path");
        }
        const auto& first = bc.shards.front();
        if (bc.bytes != first.bytes || (!bc.sha256.empty() && bc.sha256 != first.sha256) ||
            (bc.xxh3 && first.xxh3 && bc.xxh3 != first.xxh3)) {
            throw ArtifactError(role + ": path and shards[0] describe different bytes or hashes");
        }
    }
    return bc;
}

} // namespace

bool is_bundle_path(const std::filesystem::path& path) noexcept {
    const auto ext = path.extension();
    return ext == ".ninfer-bundle" || ext == ".gguf-bundle";
}

bool is_gguf_bundle_path(const std::filesystem::path& path) noexcept {
    return path.extension() == ".gguf-bundle";
}

bool is_artifact_or_bundle_path(const std::filesystem::path& path) noexcept {
    const auto ext = path.extension();
    return ext == ".ninfer" || ext == ".ninfer-bundle" || ext == ".gguf-bundle";
}

BundleRoleSet bundle_roles_for_component(std::string_view component) {
    if (component == "draft" || component == "mtp" || component == "dflash" ||
        component == "dflash2" || component == "dspark" || component == "dspine") {
        return {"draft", "mtp"};
    }
    if (component == "ple" || component == "ngram") {
        return {"ple", "ngram"};
    }
    if (component.empty()) { return {}; }
    return {std::string(component)};
}

BundleManifest load_bundle(const std::filesystem::path& manifest_path, bool verify_checksums,
                           const BundleRoleSet& skip_roles) {
    std::ifstream in(manifest_path, std::ios::binary);
    if (!in) {
        throw ArtifactError(manifest_path.string() + ": cannot open .ninfer-bundle manifest");
    }
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const Json root = parse_json(content, manifest_path.string());
    require_members(root, {"format", "components"},
                    {"name", "architecture", "created_by", "metadata"}, "ninfer-bundle");
    const std::string fmt = require_id(root.at("format"), "bundle.format");
    if (fmt != "ninfer-bundle-v1" && fmt != "gguf-bundle-v1") {
        throw ArtifactError(manifest_path.string() + ": unsupported bundle format " + fmt);
    }
    const bool gguf = fmt == "gguf-bundle-v1";
    if (gguf != is_gguf_bundle_path(manifest_path)) {
        throw ArtifactError(manifest_path.string() + ": bundle extension and format disagree");
    }
    BundleManifest out;
    out.format = fmt;
    if (root.contains("name")) {
        out.name = require_id(root.at("name"), "ninfer-bundle.name");
    } else {
        out.name = manifest_path.stem().string();
    }
    if (root.contains("architecture")) {
        out.architecture = require_id(root.at("architecture"), "bundle.architecture");
    }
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
    const Json* top_shards = nullptr;
    for (const auto& [role, entry] : comps.items()) {
        (void)require_id(Json(role), "bundle component role");
        if (gguf && role == "shards") {
            top_shards = &entry;
            continue;
        }
        if (role == "sidecar") {
            if (!skip_roles.contains("sidecar")) {
                out.sidecar = parse_sidecar_path(entry, base_dir);
            }
            continue;
        }
        if (role != "text" && skip_roles.contains(role)) {
            continue;
        }
        out.components.emplace(role, parse_component(entry, role, base_dir, manifest_path,
                                                     verify_checksums, gguf));
    }
    if (!out.components.contains("text")) {
        throw ArtifactError(manifest_path.string() + ": bundle requires a 'text' base component");
    }
    if (top_shards != nullptr) {
        auto& text = out.components.at("text");
        if (!text.shards.empty()) {
            throw ArtifactError(manifest_path.string() +
                                ": specify text shards either on 'components.text' or "
                                "'components.shards', not both");
        }
        if (!top_shards->is_array() || top_shards->empty()) {
            throw ArtifactError("components.shards must be a nonempty array");
        }
        for (std::size_t index = 0; index < top_shards->size(); ++index) {
            text.shards.push_back(parse_component((*top_shards)[index],
                                                  "shards[" + std::to_string(index) + "]", base_dir,
                                                  manifest_path, verify_checksums, false));
        }
        if (text.path.lexically_normal() != text.shards.front().path.lexically_normal()) {
            throw ArtifactError("components.text must be the same file as components.shards[0]");
        }
        const auto& first = text.shards.front();
        if (text.bytes != first.bytes || (!text.sha256.empty() && text.sha256 != first.sha256) ||
            (text.xxh3 && first.xxh3 && text.xxh3 != first.xxh3)) {
            throw ArtifactError("text: path and components.shards[0] describe different bytes or hashes");
        }
    }
    return out;
}

ResolvedBundle resolve_bundle(const std::filesystem::path& manifest_path, bool verify_checksums,
                              const BundleRoleSet& skip_roles) {
    const BundleManifest manifest = load_bundle(manifest_path, verify_checksums, skip_roles);
    ResolvedBundle resolved;
    resolved.name          = manifest.name;
    resolved.format        = manifest.format;
    resolved.architecture  = manifest.architecture;
    resolved.sidecar       = manifest.sidecar;
    resolved.components    = manifest.components;
    resolved.base_artifact = manifest.components.at("text").path;
    if (manifest.format == "gguf-bundle-v1") {
        static const std::set<std::string, std::less<>> roles{
            "text", "vision", "mtp", "draft", "ple", "ngram"};
        for (const auto& [role, component] : manifest.components) {
            if (!roles.contains(role)) {
                throw ArtifactError(manifest_path.string() + ": unknown GGUF component role '" +
                                    role + "'");
            }
        }
        if (manifest.components.contains("mtp") && manifest.components.contains("draft")) {
            throw ArtifactError(manifest_path.string() + ": use only one of 'mtp' and 'draft'");
        }
        if (manifest.components.contains("ple") && manifest.components.contains("ngram")) {
            throw ArtifactError(manifest_path.string() + ": use only one of 'ple' and 'ngram'");
        }
        return resolved;
    }
    if (manifest.components.contains("ple") && manifest.components.contains("ngram")) {
        throw ArtifactError(manifest_path.string() + ": use only one of 'ple' and 'ngram'");
    }
    if (manifest.components.contains("mtp") && manifest.components.contains("draft")) {
        throw ArtifactError(manifest_path.string() + ": use only one of 'mtp' and 'draft'");
    }
    if (const auto ple = manifest.components.find("ple"); ple != manifest.components.end()) {
        resolved.ngram_table = ple->second.path;
    } else if (const auto ngram = manifest.components.find("ngram");
               ngram != manifest.components.end()) {
        resolved.ngram_table = ngram->second.path;
    }
    // Deterministic overlay attachment order: vision, draft/mtp, loop, then any extra components.
    const std::vector<std::string> preferred{"vision", "draft", "mtp", "loop"};
    for (const auto& role : preferred) {
        if (const auto it = manifest.components.find(role); it != manifest.components.end()) {
            resolved.overlays.push_back(it->second.path);
        }
    }
    for (const auto& [role, comp] : manifest.components) {
        if (role == "text" || role == "ple" || role == "ngram" ||
            std::find(preferred.begin(), preferred.end(), role) != preferred.end()) {
            continue;
        }
        resolved.overlays.push_back(comp.path);
    }
    return resolved;
}

} // namespace ninfer::artifact
