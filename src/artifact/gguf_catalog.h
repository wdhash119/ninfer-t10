#pragma once

#include "artifact/schema.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ninfer::artifact {

// A file that is not GGUF, or a GGUF whose version, records or tensor directory NInfer cannot use.
// It derives from ArtifactError so a caller that only wants "is this an artifact I can read" catches
// both; the Reader dispatches on the magic before opening either way.
class GgufError : public ArtifactError {
public:
    using ArtifactError::ArtifactError;
};

// ggml's type ids as a GGUF tensor directory spells them (`ggml.h: enum ggml_type`, at the commit
// third_party/ggml-quants vend). PTQ1_0 sits at the id of PrismML's open GGUF type (ggml-org/
// llama.cpp#29672); PQ2_0 is the pack-2 ternary tools/convert writes, which has no upstream kernel
// and a decoder in tools/convert/sources/gguf.py.
enum class GgmlType : std::uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
    TQ1_0   = 34,
    TQ2_0   = 35,
    MXFP4   = 39,
    NVFP4   = 40,
    Q1_0    = 41,
    Q2_0    = 42,
    PQ2_0   = 142,
    PTQ1_0  = 143,
};

// The GGUF spelling of a type id, empty for an id `ggml.h` does not enumerate.
[[nodiscard]] std::string_view ggml_type_name(GgmlType type) noexcept;

struct GgmlBlockShape {
    std::uint64_t elements = 1;
    std::uint64_t bytes    = 0;
};

// The ggml types NInfer stores a row of: the set of `tools/convert/sources/gguf.py:
// BLOCK_GEOMETRY`, which is the 21 `gguf_*` block formats of tools/artifact/formats.py plus the
// words and integers the container keeps as they are. Every other ggml type is absent, because no
// Op reads it — naming such a tensor's bytes a weight would only move the failure from open to a
// materializer that has nowhere to place it.
[[nodiscard]] std::optional<GgmlBlockShape> ggml_block_shape(GgmlType type) noexcept;

// The `gguf_*` artifact format whose rows a stored block type's rows already are, byte for byte
// (`gguf_blocks_v1` adds no padding and reorders nothing), or empty for a type that takes its
// parameter's direct format instead: plain words, integers, or PQ2_0, which converts decode.
[[nodiscard]] std::string_view ggml_block_format(GgmlType type) noexcept;

// How a stored tensor of a ggml type is named as an artifact object: the format its bytes are
// already in, and the layout that reads them without moving one. `gguf_blocks_v1` for a block type,
// whose rows the file holds in the order the Op wants them; `contiguous_le_v1` for the words and
// integers the container keeps as they are.
struct GgufObjectNaming {
    std::string_view format;
    std::string_view layout;
};

// nullopt for a type NInfer has no object format for — an I8 or I64 table, or PQ2_0, whose values
// only exist after a conversion decodes them. A tensor of one stays in the directory the catalogue
// reports, where a plan can name it and say why it is not a weight.
[[nodiscard]] std::optional<GgufObjectNaming> ggml_object_naming(GgmlType type) noexcept;

// One GGUF key/value record. Every integer widens to one of two ggml-neutral widths and every
// float to double, which is exact for binary32; the wire's eight integer types differ only in
// width and signedness, and keeping them apart would make each metadata read repeat the ladder.
struct GgufValue {
    using Array = std::vector<GgufValue>;
    std::variant<std::int64_t, std::uint64_t, double, bool, std::string, Array> value;

    // Each returns nullopt for a value of another shape: `integer` wants a signed value, or an
    // unsigned one that fits; `cardinal` the mirror.
    [[nodiscard]] std::optional<std::int64_t> integer() const noexcept;
    [[nodiscard]] std::optional<std::uint64_t> cardinal() const noexcept;
    [[nodiscard]] std::optional<double> real() const noexcept;
    [[nodiscard]] std::optional<bool> flag() const noexcept;
    [[nodiscard]] std::optional<std::string_view> text() const noexcept;
    [[nodiscard]] std::optional<std::span<const GgufValue>> array() const noexcept;
};

// One entry of a shard's tensor directory. `shape` is row-major: GGUF lists the fastest dimension
// first, so the catalogue reverses it, as the converter's TensorInfo does.
struct GgufTensor {
    std::string name;
    GgmlType type = GgmlType::F32;
    std::vector<std::uint64_t> shape;
    std::size_t shard = 0; // index into GgufCatalog::shards()
    // Byte offset of the tensor's rows from its shard's data section start, which is where GGUF
    // puts them: each shard's directory is relative to its own data, not to the split's.
    std::uint64_t data_offset = 0;
    std::uint64_t bytes       = 0;

    // Rows of a row-major matrix: every dimension but the last. A vector, and a tensor of no
    // dimensions, hold one row, which is how the converter's row accessors treat either rank.
    [[nodiscard]] std::uint64_t rows() const noexcept;
    // Rows of whole blocks only, so a row subset is a byte copy of a byte range.
    [[nodiscard]] std::uint64_t row_bytes() const noexcept;
};

// One GGUF file a catalogue read: a whole model, or one shard of a llama.cpp split GGUF.
struct GgufShard {
    std::filesystem::path path;
    std::uint32_t version      = 0;
    std::uint64_t bytes        = 0; // file length, which is also the window's span
    std::uint64_t alignment    = 32;
    std::uint64_t data_begin   = 0; // align_up(tensor directory end, alignment)
    std::uint64_t data_end     = 0; // one past the last byte any of its tensors names
    std::uint64_t tensor_count = 0;

    // This shard's window of the artifact's logical payload space, as a `Directory::files` record
    // spells one: the file's own bytes [0, bytes) sit at payload offsets [logical_begin,
    // logical_begin + bytes), so the record's payload_bytes is this shard's whole length. A GGUF has
    // no per-file header to step over, so a tensor's payload offset is its shard's logical begin
    // plus its own file offset, and every tensor read is one contiguous positional read of one
    // file. See GgufCatalog::payload_offset.
    std::uint64_t logical_begin = 0;
};

// GGUF metadata and the tensor directory of every shard, parsed once and held without a descriptor:
// the Reader opens the files themselves, lazily, from the FileRecords this builds.
//
// A GGUF is not an artifact. It names no components, config, bindings, uses or resources, and a
// catalogue invents none — what it holds is the weight bytes, and those need no re-encoding: a row
// of a `gguf_blocks_v1` object is the file's row, byte for byte. So this is the whole container side
// of direct GGUF loading. Which objects the bytes become, and which objects GGUF cannot express and
// have to be derived, is the model loader's plan.
class GgufCatalog {
public:
    // Reads `entry`, and when it names the first shard of a split GGUF (`NAME-00001-of-000NN.gguf`,
    // as `gguf-split` writes them) every shard that name implies. Only the header, the key/value
    // records and the tensor directory of each shard are read: no tensor byte is touched, no shard's
    // bytes are copied, and nothing stays open.
    //
    // A shard after the first that the directory lacks is recorded in missing_shards() rather than
    // refused, as the converter's GGUFSplit does for a release whose last shard belongs to another
    // source. The tensors it held are then simply absent, and the plan reports what it needs.
    explicit GgufCatalog(const std::filesystem::path& entry);

    [[nodiscard]] const std::filesystem::path& entry() const noexcept { return entry_; }
    [[nodiscard]] bool split() const noexcept { return split_; }
    [[nodiscard]] std::size_t declared_shard_count() const noexcept {
        return split_ ? shards_.size() + missing_shards_.size() : 1;
    }
    // The first shard's records, which describe the model. Each later shard carries the same ones
    // plus its own `split.*`, so the first is the one to read (`gguf-split` writes it that way).
    [[nodiscard]] const std::map<std::string, GgufValue, std::less<>>& metadata() const noexcept {
        return metadata_;
    }
    // Every tensor of every shard, by name.
    [[nodiscard]] const std::map<std::string, GgufTensor, std::less<>>& tensors() const noexcept {
        return tensors_;
    }
    [[nodiscard]] const std::vector<GgufShard>& shards() const noexcept { return shards_; }
    [[nodiscard]] const std::vector<std::uint64_t>& missing_shards() const noexcept {
        return missing_shards_;
    }
    // `general.alignment`, which every shard of a split is required to declare the same. It is the
    // alignment a tensor's stored offset honors, and so the loosest thing an object offset can be
    // checked against.
    [[nodiscard]] std::uint64_t alignment() const noexcept;
    // The tensor names, as the plan that binds them wants to see them reported.
    [[nodiscard]] std::string architecture() const;

    [[nodiscard]] bool holds(std::string_view name) const;
    // Throws ArtifactError naming the entry when the tensor is absent from every shard.
    [[nodiscard]] const GgufTensor& tensor(std::string_view name) const;

    // Metadata by key: nullopt when the key is absent or holds another shape.
    [[nodiscard]] std::optional<std::int64_t> integer(std::string_view key) const;
    [[nodiscard]] std::optional<std::uint64_t> cardinal(std::string_view key) const;
    [[nodiscard]] std::optional<double> real(std::string_view key) const;
    [[nodiscard]] std::optional<bool> flag(std::string_view key) const;
    [[nodiscard]] std::optional<std::string_view> text(std::string_view key) const;
    [[nodiscard]] std::optional<std::span<const GgufValue>> array(std::string_view key) const;

    // Artifact payload offset of a tensor's rows, or of `data_offset` bytes into them. The result
    // always lies inside one shard's window, so any range from it is one read of one file.
    [[nodiscard]] std::uint64_t payload_offset(std::string_view name,
                                               std::uint64_t data_offset = 0) const;
    // Payload offset of row `row` of a matrix whose rows are `row_bytes` wide. Passing the width
    // rather than reading GgufTensor's own keeps the check with the caller's row count: a plan that
    // pads a condensed vocabulary has more logical rows than the file holds.
    [[nodiscard]] std::uint64_t payload_row_offset(std::string_view name, std::uint64_t row,
                                                   std::uint64_t row_bytes) const;

    // Total logical payload of the whole split: what a Directory's payload_bytes must hold, and what
    // Reader::segments() bounds reads by.
    [[nodiscard]] std::uint64_t payload_bytes() const noexcept { return payload_bytes_; }

    // `Directory::files` records for the shards, in payload order. The path is the bare file name,
    // which the Reader joins to the entry's directory, where `gguf-split` writes the other shards.
    [[nodiscard]] std::vector<FileRecord> file_records() const;

private:
    std::filesystem::path entry_;
    std::map<std::string, GgufValue, std::less<>> metadata_;
    std::map<std::string, GgufTensor, std::less<>> tensors_;
    std::vector<GgufShard> shards_;
    std::vector<std::uint64_t> missing_shards_; // 1-based shard numbers absent from the directory
    std::uint64_t payload_bytes_ = 0;
    bool split_                  = false;
};

} // namespace ninfer::artifact
