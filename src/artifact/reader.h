#pragma once

#include "artifact/file_io.h"
#include "artifact/framing.h"
#include "artifact/schema.h"
#include "core/weight_view.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::artifact {

// Defined in artifact/gguf_catalog.h. Only a pointer crosses this header, so an includer that just
// opens artifacts pays nothing for the GGUF container's types.
struct GgufCatalog;

struct ReadSegment {
    std::size_t file_index           = 0;
    std::uint64_t file_offset        = 0;
    std::uint64_t destination_offset = 0;
    std::uint64_t bytes              = 0;
};


// Owns the cold directory and lazily opened files. Runtime views borrow materialized storage,
// never this Reader. Encodings are interpreted only for requested objects.
//
// Supports both v3 (`NINFER\0\3`) and v4 (`NINFER\0\4`: Zstd-compressed directory, 2 MiB hugepage
// alignment, structured binding/use banks, XXH3-64 checksums, seekable Zstd/LZ4 compression,
// hardware-prepacked derived views, and IO ReadSpan hints).
class Reader {
public:
    explicit Reader(const std::filesystem::path& path,
                    std::span<const std::filesystem::path> overlays = {});
    ~Reader();
    Reader(Reader&&) noexcept;
    Reader& operator=(Reader&&) noexcept;
    Reader(const Reader&)            = delete;
    Reader& operator=(const Reader&) = delete;

    [[nodiscard]] const Directory& directory() const noexcept;
    [[nodiscard]] const ArtifactId& artifact_id() const noexcept;
    [[nodiscard]] std::uint64_t file_bytes() const noexcept;
    [[nodiscard]] ObjectHandle find(std::string_view id) const;
    [[nodiscard]] const WeightGeometry& geometry(ObjectHandle handle) const;
    void validate_object(ObjectHandle handle) const;

    // The GGUF the entry was opened from, or nullptr for a `.ninfer` artifact. A GGUF states the
    // weight bytes and nothing else: no component config, no bindings, no uses, no resources. What
    // those are is the model loader's plan, and it reads them from here — the architecture and the
    // counts a config would carry, and the stored tensor directory, which still holds the tensors
    // that have no object format and so are not objects.
    [[nodiscard]] const GgufCatalog* gguf() const noexcept;






    // Look up a pre-packed derived view attached to `source` for `target_arch` (also matches
    // `"any"`) and optional `usage` / `format` / `layout`.
    [[nodiscard]] std::optional<ObjectHandle>
    find_derived_view(ObjectHandle source, std::string_view target_arch,
                      std::string_view usage = {}, std::optional<QType> format = {},
                      std::optional<QuantLayout> layout = {}) const;

    // Verifies an object's XXH3-64 checksum (if present) and per-chunk checksums (if compressed).
    // Returns true if verified, false if the object carries no checksum. Throws ArtifactError on
    // mismatch.
    bool verify_object(ObjectHandle handle) const;
    // Verifies every object carrying a checksum; returns count of verified objects.
    std::size_t verify_all() const;

    [[nodiscard]] std::vector<ReadSegment> segments(std::uint64_t offset,
                                                    std::uint64_t bytes) const;
    void read_into(std::uint64_t offset, std::span<std::byte> destination) const;
    [[nodiscard]] std::vector<std::byte> read_range(std::uint64_t offset,
                                                    std::uint64_t bytes) const;
    // Logical object reads: transparently decompresses seekable Zstd/LZ4 objects and validates
    // chunk checksums when present.
    [[nodiscard]] std::vector<std::byte> read_object(ObjectHandle handle) const;
    void read_object_range(ObjectHandle handle, std::uint64_t logical_offset,
                           std::span<std::byte> destination) const;

    [[nodiscard]] std::size_t read_direct(std::size_t file_index, std::uint64_t file_offset,
                                          std::span<std::byte> destination) const;
    [[nodiscard]] std::vector<std::size_t>
    read_direct_batch(std::size_t file_index, std::span<const DirectReadOp> ops) const;

#ifndef _WIN32
    [[nodiscard]] int direct_fd(std::size_t file_index) const;
    [[nodiscard]] bool is_o_direct(std::size_t file_index) const;
#endif

private:
    struct Impl;


    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::artifact
