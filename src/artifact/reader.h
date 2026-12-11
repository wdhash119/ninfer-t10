#pragma once

#include "artifact/derived.h"
#include "artifact/file_io.h"
#include "artifact/framing.h"
#include "artifact/sidecar.h"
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

// A model loader's plan for an entry that cannot state its own semantics: the directory parts it
// supplies, and the objects whose bytes are computed from another object's instead of read.
struct LoadPlan {
    Directory semantics;
    std::vector<DerivedObject> derived;
};

// Owns the cold directory and lazily opened files. Runtime views borrow materialized storage,
// never this Reader. Encodings are interpreted only for requested objects.
//
// Supports both v3 (`NINFER\0\3`) and v4 (`NINFER\0\4`: Zstd-compressed directory, 2 MiB hugepage
// alignment, structured binding/use banks, XXH3-64 checksums, seekable Zstd/LZ4 compression,
// hardware-prepacked derived views, and IO ReadSpan hints).
class Reader {
public:
    // `sidecar` names a directory that may hold the weights a plan computes, and what to do about it. A
    // cache is optional in every sense: an entry opened without one computes those weights on the spot,
    // an entry opened with one that holds nothing computes them too and then leaves a copy behind, and an
    // entry that computes nothing -- a `.ninfer` artifact, which states its own weights -- uses none of it
    // whatever the mode says. A cached copy joins the entry as a file of the entry, in the list that
    // `directory().files` reports and `segments()` resolves against: a weight may be read off disk rather
    // than kept resident, and that is only true of something a file offset can name.
    explicit Reader(const std::filesystem::path& path,
                    std::span<const std::filesystem::path> overlays = {},
                    SidecarOptions sidecar = {});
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

    // Semantics that the container cannot state, supplied by a model loader's plan: the component
    // config, the logical parameters, and the Uses that say what multiplies each one. A `.ninfer`
    // artifact states all three itself, so only an entry opened from a foreign container takes a
    // plan, and the plan may bring components, bindings and uses -- and objects whose bytes are
    // computed rather than stored, which is what a release that keeps a weight in another form needs.
    // A plan that brings weight bytes of its own still needs storage for them, which is a sidecar's
    // decision rather than a plan's.
    //
    // Every reference in a plan is resolved against the objects this Reader already holds: a Binding
    // that names an absent object or a resource, or a Use whose parameter stays unbound, is refused
    // here rather than at the first weight read. A derived object joins the entry's objects only once
    // its source, its shape and the bytes its transform produces have all been checked.
    void adopt_plan(const LoadPlan& plan);
    void adopt_plan(const Directory& semantics) { adopt_plan(LoadPlan{semantics, {}}); }

    // A file of the entry that is not a weight: the tokenizer, the chat template and the generation
    // config a frontend reads, and that a container of ggml blocks does not carry. Each becomes a
    // resource object of the entry -- in a file of its own, at an aligned logical offset, under the
    // checksum of the bytes it holds -- exactly as a cached computed weight does. That shape is not
    // decoration: it is what lets a resource be mapped, read positionally and verified like every other
    // object of the entry, and what keeps the bytes alive past the call that asked for them, since the
    // frontend holds views into them for the life of the model.
    struct ResourceFile {
        std::string component; // the component that takes the resource ("text")
        std::string role;      // the name the loader asks that resource by ("tokenizer.json")
        std::filesystem::path path;
    };

    // Like `adopt_plan`, this is refused for a `.ninfer` artifact: an entry that carries its own
    // semantics carries its resources with its weights, and a second copy of a tokenizer under a
    // different path is two answers to one question. The component must already exist, because a resource
    // belongs to a component and a plan is what states the components. A file that is absent, or empty, or
    // not readable whole is refused by name -- a tokenizer that silently is not there is a model that
    // starts and cannot read its own prompts.
    void adopt_resources(std::span<const ResourceFile> files);

    // Whether the object's bytes are computed from another object's rather than read from a file, in
    // which case it has no file range and cannot be mapped or read positionally. A weight the sidecar
    // already holds is not computed: it sits in a file, and reads like any other weight of one.
    [[nodiscard]] bool derived(ObjectHandle handle) const noexcept;

    // What the sidecar is doing about this entry, and what it did. A cold cache and an unused one look
    // the same from the model's side, and these are how the two are told apart.
    [[nodiscard]] SidecarMode sidecar_mode() const noexcept;
    [[nodiscard]] SidecarStats sidecar_stats() const noexcept;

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

    // The bytes of a computed object, produced once and kept: a materializer reads a weight more than
    // once, and these objects are small by construction -- a norm, a control, a convolution.
    [[nodiscard]] const Bytes& computed_bytes(ObjectHandle handle) const;

    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::artifact
