#pragma once

#include "artifact/derived.h"
#include "ninfer/model_enums.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::artifact {

// Spelled unqualified so that a member declaration states a type to the C-grammar linters that read
// this header: a doubly-qualified `std::filesystem::path` is parsed there as a bit field.
using SidecarPath = std::filesystem::path;

// Where the bytes a plan computes may be kept, so that a repeat load reads them instead of computing
// them. Only computed objects live here. A weight the release already stores in the form the model
// reads is read from the release, and a cache that duplicated it would be a second copy of the model
// to keep in step -- which is the mistake the offline converter already made once, on purpose, with a
// different tradeoff. The mode is spelled once, in the public options, because the engine's flag and
// this layer's promise are the same decision and two enums would be two chances to drift.
using SidecarMode = ninfer::SidecarMode;

[[nodiscard]] std::string_view sidecar_mode_name(SidecarMode mode) noexcept;

// The mode a sidecar takes when a caller names a directory and says nothing else: read what is there,
// and fill in what is not.
inline constexpr SidecarMode kSidecarDefaultMode = SidecarMode::Auto;

// Where a cached weight's bytes begin inside its own file, which is where the Reader places a file
// record's payload so that a cached weight reads positionally like a weight of a continuation part.
inline constexpr std::uint64_t kSidecarPayloadOffset = 4096;

// Where a sidecar file records the hash of its payload. Telling a cache a lie means patching this as well
// as the bytes: a payload that disagrees with its own hash is corruption, which every mode can see, while
// a payload that agrees with a hash rewritten to cover it is a copy that vouches for itself and is still
// wrong -- which only `refresh` can tell.
inline constexpr std::uint64_t kSidecarPayloadHashOffset = 32;

// A cache directory or explicit `.nids` pack file path, what to do with it, and an optional
// progress callback for long cold-cache builds. An empty path means no cache at all, whatever the
// mode says: there is nowhere to put a byte.
struct SidecarOptions {
    SidecarPath directory;
    SidecarMode mode = kSidecarDefaultMode;
    std::function<void(std::string_view)> progress;
};

// What a cached copy is a copy of. A sidecar entry is reusable only for the same entry, the same
// source object, the same transformation with the same widths, the same declared result -- and, for a
// transformation that reads the source's values, the same source bytes: the entry's id names the
// container and not its weights, so two releases laid out and quantized alike share an id while their
// numbers differ, and a copy of one model's norm served to the other is a plausible weight. A
// transformation that reads its source's shape alone depends on nothing else, and says so in the key
// rather than digesting a matrix it never reads.
struct SidecarKey {
    // The description itself, which is what the entry's hash is taken over and what the entry stores so
    // that a byte in the wrong slot names the weight it belongs to.
    std::string text;
    // A file-name-safe prefix of the declared object's id, so whoever lists the directory can tell which
    // weight a hash belongs to without opening it.
    std::string readable;
};

// A cached copy the sidecar found inside its single-file pack, before its payload has been read.
struct SidecarHit {
    SidecarPath path;
    // Aligned byte offset where this weight's payload begins inside `path`.
    std::uint64_t payload_offset = kSidecarPayloadOffset;
    // The span this weight's payload occupies in the pack, rounded up to the object alignment.
    std::uint64_t payload_bytes = 0;
    // The declared length of the weight itself, before that rounding.
    std::uint64_t object_bytes = 0;
    // The hash of the payload, which the Reader puts on the object it materializes so that the ordinary
    // checksum path can verify the cached bytes exactly as it verifies an artifact's own.
    std::uint64_t xxh3 = 0;
    // Total payload region size of the pack file (`index_offset - kSidecarPayloadOffset`).
    std::uint64_t pack_payload_bytes = 0;
    // The whole pack file's length, header and index included.
    std::uint64_t file_bytes = 0;
};

// The counts a load accumulated against its cache, which is how "the cache was cold" is told apart from
// "the cache is not being used at all" -- the two look identical from the model's side.
struct SidecarStats {
    std::size_t looked  = 0;
    std::size_t hits    = 0;
    std::size_t writes  = 0;
    // A cached copy can vouch for its own bytes and still be a copy of what an older rule produced.
    // `refresh` is the mode that computes anyway and compares, and this counts the entries it had to
    // rebuild -- so "the cache has gone stale" becomes a number a caller can act on rather than a load
    // that fails, or worse a weight that nothing disagrees about.
    std::size_t replaced = 0;
    std::size_t failure = 0; // a cached byte that could not be used, and the load went on without it
};

// One cached computed weight, in one file: a header that says what the bytes are, then the bytes at an
// offset the materializer can read positionally. One file per object is deliberate. A single file
// holding every cached weight would have to be rewritten whole to add one entry, and a rewrite in
// progress is a torn file -- whereas a per-entry file is written under a temporary name and renamed
// into place, so a load either sees the whole entry or does not see it.
//
// A file that is not what was asked for is refused rather than quietly skipped: `refresh` exists to
// fix a cache whose contents disagree with the plan, and a load that silently recomputed instead would
// leave the wrong bytes sitting there, to be silently recomputed past forever.
class Sidecar {
public:
    // `location` is either a directory (in which one `<entry_hash>.nids` pack file is stored per
    // entry) or an explicit `.nids` pack file path (which can hold multiple entries together).
    Sidecar(std::filesystem::path location, std::string entry, SidecarMode mode);
    ~Sidecar();

    Sidecar(const Sidecar&)            = delete;
    Sidecar& operator=(const Sidecar&) = delete;
    Sidecar(Sidecar&&)                 = delete;
    Sidecar& operator=(Sidecar&&)      = delete;

    [[nodiscard]] SidecarMode mode() const noexcept { return mode_; }
    [[nodiscard]] const SidecarPath& directory() const noexcept { return directory_; }
    [[nodiscard]] const SidecarPath& pack_path() const noexcept { return pack_path_; }
    [[nodiscard]] SidecarStats stats() const noexcept { return stats_; }

    void replaced_one() const noexcept { ++stats_.replaced; }

    [[nodiscard]] SidecarKey key_for(const DerivedObject& object, std::string_view source_id,
                                     std::optional<std::uint64_t> source_xxh3,
                                     std::string_view second_source_id = {},
                                     std::optional<std::uint64_t> second_xxh3 = std::nullopt) const;

    [[nodiscard]] std::optional<SidecarHit> locate(const SidecarKey& key, std::uint64_t payload) const;

    [[nodiscard]] std::optional<Bytes> read(const SidecarHit& hit) const;

    // Stage computed bytes into the pending single-file pack. Call `commit()` after staging a
    // batch (e.g. at the end of `Reader::adopt_plan`) to atomically publish the pack file.
    bool write(const SidecarKey& key, std::span<const std::byte> bytes) const;

    // Atomically publishes all staged writes (preserving untouched entries from an existing pack).
    bool commit() const;

private:
    struct PackEntry {
        std::uint64_t payload_offset = 0;
        std::uint64_t payload_bytes  = 0;
        std::uint64_t object_bytes   = 0;
        std::uint64_t xxh3           = 0;
    };

    void ensure_loaded() const;
    void discard_staged() const noexcept;

    SidecarPath directory_;
    SidecarPath pack_path_;
    std::string entry_;
    SidecarMode mode_ = kSidecarDefaultMode;
    mutable SidecarStats stats_;

    mutable bool loaded_ = false;
    mutable std::uint64_t pack_payload_bytes_ = 0;
    mutable std::uint64_t pack_file_bytes_    = 0;
    mutable std::map<std::string, PackEntry, std::less<>> index_;

    mutable std::ofstream staged_stream_;
    mutable SidecarPath staged_tmp_path_;
    mutable std::uint64_t staged_offset_ = 0;
    mutable std::vector<std::pair<std::string, PackEntry>> staged_order_;
    mutable std::map<std::string, PackEntry, std::less<>> staged_entries_;
    mutable bool staged_failed_ = false;
    mutable bool staged_preserved_existing_ = false;
};

} // namespace ninfer::artifact
