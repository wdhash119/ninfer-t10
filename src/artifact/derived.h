#pragma once

#include "artifact/schema.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::artifact {

// A weight whose stored values are not the values the model reads. The offline converter computes the
// difference and writes a new tensor; an entry that reads a release directly cannot write one, so the
// object's bytes are computed from another object's bytes the first time they are asked for. Nothing
// about the release changes: the source object stays a positional read of the file, and the derived
// object is the same values the converter would have stored.
//
// Six transformations cover what a Qwen3.5 release needs, and they are spelled as operations
// on values rather than as model names, so the artifact layer can compute them and a sidecar can later
// recognize the bytes it cached: it stores what one of these produces from a named source object, and a
// cache hit is only valid while that source's bytes and the declared result are the ones it was computed
// from -- which is why the key carries a digest of the source whenever the transform reads it.
enum class DerivedTransform : std::uint32_t {
    NormCentre,   // F32 `1 + w`    -> BF16 `w`
    LogNegate,    // F32 `-exp(a)`  -> F32 `log(-x)`
    UntileTaps,   // F32 (channels, taps) with its value-head channels tiled -> BF16 (taps, channels)
    // INT32 `[K]`, the permutation a Use gathers its activation by. The exporter stores such a matrix's
    // columns in tiled value-head order and leaves the matrix itself alone, so the values the model
    // multiplies are stored columns' input elements -- an array of indices, which is what a gathered
    // input's `input_columns` auxiliary holds. Its source states whose columns these are; the numbers
    // themselves follow from the widths, so this transform reads the source's shape and not its bytes.
    TiledColumns,
    // F32 or F16 words -> BF16 words, same shape. A release is free to store a control in the width its
    // exporter chose, while the Engine reads that control as BF16 words; the numbers are the same and
    // only their storage differs, which is the one difference a host computation can undo exactly.
    CastWidth,
    // The source's rows, followed by whole rows the release does not hold at all. A condensed vocabulary
    // stores the tokens that exist; the rows between its last row and the model's index space are zeros,
    // and no selection of stored elements can say them. The produced object keeps the source's format and
    // layout -- it is the one transform whose produced format the transform itself does not name -- so
    // every row the release does hold stays one positional read of the file.
    PadRows,
    // F32 values in tiled value-head order, restored to grouped order. Qwen4Exp stores ssm_dt.bias this
    // way; ssm_a needs the same permutation followed by log(-x).
    PermuteHeads,
    LogNegateHeads,
    // The source's rows in the order the plan lists them, packed into one contiguous parent. The source
    // format/layout is preserved; only the parent addressing changes.
    GatherRows,
    // Column intervals selected from every row, packed into one contiguous parent. Intervals must end
    // on the format's element/block boundary. Format and layout are preserved.
    GatherColumns,
    // Two source tensors packed into one parent. With channels.key_rows=0 this is first followed by
    // second; otherwise equal-sized sources alternate in blocks of that many elements (Vision's
    // temporal Conv3d slices alternate every patch*patch). Both identities and the block are keyed.
    Concatenate,
};

[[nodiscard]] std::string_view derived_transform_name(DerivedTransform transform) noexcept;

// The widths that have to be undone. The exporter stores the GDN value heads tiled -- as the convolution
// channels, and as the input columns of the output projection -- while the model reads them grouped. The
// same three widths say which order both of those were stored in: `key_rows` rows of each key projection
// (`key_heads * head_dim`), `head_rows` channels per value head, and the heads to gather.
struct DerivedChannels {
    std::uint64_t key_rows    = 0; // rows of each key projection
    std::uint64_t head_rows   = 0; // channels per value head (the GDN head width)
    std::uint64_t value_heads = 0; // heads to gather
};

// One computed object: what it is (`object`, whose format, layout, shape and byte count say what the
// model reads), where its values come from (`source`), and how they are transformed.
struct DerivedObject {
    TensorObject object;
    // The handle the plan means this object to take, which is the next one the entry will assign: a
    // plan numbers its computed objects, and the Reader refuses one that guessed wrong, because a
    // swapped pair would bind two norms to each other's bytes and still add up.
    ObjectHandle handle;
    ObjectHandle source;
    // Optional second source, used only by `Concatenate`. Its default index is the invalid-handle
    // sentinel, which means no second source.
    ObjectHandle second_source;
    // Which transformation to apply. Value-initialized, which is `NormCentre` -- the first enumerator
    // and the most common case; every plan names the one it means.
    DerivedTransform transform{};
    DerivedChannels channels; // `UntileTaps` and `TiledColumns`
    // For `GatherRows`: the source element ranges to copy in order. Empty for every other transform.
    std::vector<Part> gather;

    // Stable across runs and independent of paths: the transformation's half of a cached copy's key,
    // which the sidecar pairs with the entry's id, the source object's id and -- for a transform that
    // reads its source's values -- a digest of those bytes.
    [[nodiscard]] std::string identity() const;
};

using Bytes = std::vector<std::byte>;

// Whether a transform needs the source's bytes at all. `TiledColumns` derives an index array from the
// source's *shape*, so reading a multi-megabyte projection to throw its values away would be a strange
// way to produce four bytes per column -- and an entry that opens a release lazily would pay for it.
[[nodiscard]] bool derived_reads_source(DerivedTransform transform) noexcept;

// The formats a transform accepts as its source, when the transform is not the F32-words case the other
// four read. `CastWidth` is the reason this question exists: the width a release chose for a control is
// exactly what the transform undoes, so F16 is as valid a source as F32, and a check hardcoded to F32
// would refuse the case the transform was written for.

// The bytes `object` describes, computed from the source object's bytes. `source` is passed for its
// shape and format, not read again: `source_bytes` is what was read from it. Refuses when the source
// is not in the form the transform reads, when its size does not match its own declared byte count,
// or when the result would not be `object`'s declared bytes -- a plan that paired a tensor with the
// wrong transform is named here rather than producing a plausible-looking weight.
[[nodiscard]] Bytes derive_bytes(const TensorObject& object,
                                 const TensorObject& source,
                                 std::span<const std::byte> source_bytes,
                                 DerivedTransform transform,
                                 const DerivedChannels& channels,
                                 std::span<const Part> gather = {},
                                 std::span<const std::byte> second_source_bytes = {},
                                 const TensorObject* second_source = nullptr);

} // namespace ninfer::artifact
