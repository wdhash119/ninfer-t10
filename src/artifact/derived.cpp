#include "artifact/derived.h"

#include "artifact/layouts.h"

#include <cmath>
#include <cstring>
#include <string>
#include <utility>

namespace ninfer::artifact {
namespace {

void refuse(std::string message) { throw ArtifactError(std::move(message)); }

// The same rounding `torch.Tensor.to(torch.bfloat16)` performs: the sign and exponent are kept, and
// the 7 stored mantissa bits take the 16 bits below them with ties to even. A `1 + w` norm is exact in
// F32 for every BF16 `w` (`_norm` of tools/convert/qwen4_exp_gguf.py), so this reproduces the bytes the
// converter wrote rather than an approximation of them.
std::uint16_t bf16_bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) >= 0x7f800000u) { return std::uint16_t(bits >> 16); } // inf and NaN
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return std::uint16_t(bits >> 16);
}

// The words of an F32 object. The bytes arrive in a byte buffer that no F32 alignment was promised
// for, so each word is copied rather than aliased.
float f32_at(std::span<const std::byte> bytes, std::size_t index) {
    float value = 0.0f;
    std::memcpy(&value, bytes.data() + index * 4, sizeof(value));
    return value;
}

void put_f32(std::span<std::byte> bytes, std::size_t index, float value) {
    std::memcpy(bytes.data() + index * 4, &value, sizeof(value));
}

// The words of an F16 object, decoded exactly: a control stored in half precision is what `CastWidth`
// undoes, and its small values are where a half-precision table stops being normal, so a decode that
// handled only normals would quietly zero them. Subnormals are renormalised by shifting the mantissa to
// the implicit-bit position and lowering the exponent with it; the smallest subnormal comes out at 2^-24.
float f16_at(std::span<const std::byte> bytes, std::size_t index) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, bytes.data() + index * 2, sizeof(bits));
    const std::uint32_t sign = std::uint32_t(bits & 0x8000u) << 16u;
    auto exponent              = std::uint32_t((bits >> 10) & 0x1fu);
    auto mantissa              = std::uint32_t(bits & 0x03ffu);
    std::uint32_t widened      = sign;
    if (exponent == 0u) {
        if (mantissa != 0u) {
            exponent = 113u; // 127 - 15 + 1, the biased exponent of the smallest half normal
            while ((mantissa & 0x0400u) == 0u) {
                mantissa <<= 1;
                exponent -= 1u;
            }
            mantissa &= 0x03ffu;
            widened    = sign | (exponent << 23u) | (mantissa << 13u);
        }
    } else if (exponent == 31u) {
        widened = sign | 0x7f800000u | (mantissa << 13u); // infinity, or a NaN with its payload
    } else {
        widened = sign | ((exponent + 112u) << 23u) | (mantissa << 13u);
    }
    float value = 0.0f;
    std::memcpy(&value, &widened, sizeof(value));
    return value;
}

void put_bf16(std::span<std::byte> bytes, std::size_t index, float value) {
    const auto bits = bf16_bits(value);
    bytes[index * 2]     = std::byte(bits & 0xffu);
    bytes[index * 2 + 1] = std::byte(bits >> 8);
}

// The words of an INT32 object, little-endian like every other word this layer writes.
void put_i32(std::span<std::byte> bytes, std::size_t index, std::int32_t value) {
    const auto bits = static_cast<std::uint32_t>(value);
    for (std::size_t byte = 0; byte < 4; ++byte) {
        bytes[index * 4 + byte] = std::byte((bits >> (byte * 8U)) & 0xffu);
    }
}

// The shape the value-reading transforms read from a source object: F32 words, laid out straight, with
// the byte count the object declares. The alignment passed is 1, not an object alignment: these objects are
// described for their values and not for where they sit. A source's offset has already been checked
// against the alignment the container keeps its weights at, which for a release is the file's own --
// 32 bytes, not NInfer's 256 -- and asserting 256 here would refuse a weight that is perfectly stored.
// A computed object begins at zero and carries the placement alignment when the entry materializes it,
// which is the entry's business and not this function's.
[[nodiscard]] WeightGeometry require_f32(const TensorObject& source, std::string_view for_id) {
    const auto geometry = describe_tensor(source, false, 1);
    if (geometry.format != QType::FP32 || geometry.layout != QuantLayout::Contiguous) {
        refuse(std::string(source.id) + ": " + std::string(for_id) +
               " reads F32 words in a straight layout, and this object is stored as " + source.format +
               " in " + source.layout);
    }
    return geometry;
}

// The names these messages have always used for the two word formats, plus the third one a transform
// now produces. The artifact layer's own format names are lower case, and an error that called INT32
// "BF16" would send a reader to the wrong object's bytes.
[[nodiscard]] std::string_view words_name(QType format) noexcept {
    switch (format) {
    case QType::FP32:  return "F32";
    case QType::FP16:  return "F16";
    case QType::BF16:  return "BF16";
    case QType::INT32: return "INT32";
    default:           return "word";
    }
}

[[nodiscard]] WeightGeometry require_words(const TensorObject& object, QType format,
                                           std::string_view for_id) {
    const auto geometry = describe_tensor(object, false, 1);
    if (geometry.format != format || geometry.layout != QuantLayout::Contiguous) {
        refuse(std::string(object.id) + ": " + std::string(for_id) + " produces " +
               std::string(words_name(format)) + " words in a straight layout, and this object "
               "declares " + object.format + " in " + object.layout);
    }
    return geometry;
}

} // namespace

std::string_view derived_transform_name(DerivedTransform transform) noexcept {
    switch (transform) {
    case DerivedTransform::NormCentre:   return "norm_centre";
    case DerivedTransform::LogNegate:    return "log_negate";
    case DerivedTransform::UntileTaps:   return "untile_taps";
    case DerivedTransform::TiledColumns: return "tiled_columns";
    case DerivedTransform::CastWidth:    return "cast_width";
    case DerivedTransform::PadRows:      return "pad_rows";
    }
    return "unknown";
}

std::string DerivedObject::identity() const {
    const auto name = derived_transform_name(transform);
    // The two head-order gathers are functions of these widths, so a cached copy of their bytes is only
    // reusable for the same ones; the element-wise transforms are not.
    if (transform != DerivedTransform::UntileTaps &&
        transform != DerivedTransform::TiledColumns) {
        return std::string(name) + ":v1";
    }
    return std::string(name) + ":v1:" + std::to_string(channels.key_rows) + ':' +
           std::to_string(channels.head_rows) + ':' + std::to_string(channels.value_heads);
}

bool derived_reads_source(DerivedTransform transform) noexcept {
    return transform != DerivedTransform::TiledColumns;
}

Bytes derive_bytes(const TensorObject& object, const TensorObject& source,
                   std::span<const std::byte> source_bytes, DerivedTransform transform,
                   const DerivedChannels& widths) {
    const auto name = derived_transform_name(transform);

    // `PadRows` appends rows the release does not hold. What it copies is already in the form the model
    // reads -- a condensed vocabulary table is a table, quantised however its exporter chose -- so the
    // produced object keeps the source's format and layout and only the row count differs. That is why
    // this branch sits above the produced-format decision every other transform shares, and why the byte
    // arithmetic here is in rows rather than in words: for a block format, words are not a thing.
    if (transform == DerivedTransform::PadRows) {
        const auto from = describe_tensor(source, false, 1);
        const auto to   = describe_tensor(object, false, 1);
        if (object.format != source.format || object.layout != source.layout) {
            refuse(std::string(object.id) + ": padding a table's rows does not change what its rows are, "
                   "and this object declares " + object.format + " in " + object.layout + " while " +
                   std::string(source.id) + " is stored as " + source.format + " in " + source.layout);
        }
        if (from.shape.size() != 2 || to.shape.size() != 2 || to.shape[1] != from.shape[1]) {
            refuse(std::string(object.id) + ": pad_rows appends rows to a matrix, and these two objects "
                   "are not the same width");
        }
        if (to.shape[0] <= from.shape[0]) {
            refuse(std::string(object.id) + ": pad_rows appends rows, and " + std::string(source.id) +
                   " already holds " + std::to_string(from.shape[0]) + ", where this object declares " +
                   std::to_string(to.shape[0]));
        }
        if (from.bytes % from.shape[0]) {
            refuse(std::string(source.id) + ": its " + std::to_string(from.bytes) +
                   " bytes are not a whole number of its " + std::to_string(from.shape[0]) + " rows");
        }
        const auto row_bytes = from.bytes / from.shape[0];
        const auto want      = from.bytes + (to.shape[0] - from.shape[0]) * row_bytes;
        if (to.bytes != want) {
            refuse(std::string(object.id) + ": " + std::to_string(from.shape[0]) + " rows of " +
                   std::string(source.id) + " plus " +
                   std::to_string(to.shape[0] - from.shape[0]) + " padding rows of " +
                   std::to_string(row_bytes) + " bytes each make " + std::to_string(want) +
                   " bytes, and this object declares " + std::to_string(to.bytes));
        }
        // Zero bytes are enough for either form: an all-zero block of every ggml format this layer stores
        // decodes to zero, and so does a zero word.
        Bytes out(static_cast<std::size_t>(to.bytes));
        std::memcpy(out.data(), source_bytes.data(), from.bytes);
        return out;
    }

    const auto produced_format =
        transform == DerivedTransform::LogNegate    ? QType::FP32
        : transform == DerivedTransform::TiledColumns ? QType::INT32
                                                      : QType::BF16;
    const WeightGeometry target = require_words(object, produced_format, name);
    // One transform reads the source's shape rather than its values, so its byte count is not compared
    // and its storage form does not have to be words: the matrix whose columns are gathered may be
    // quantised in any of the ggml block formats.
    const bool reads_values = derived_reads_source(transform);
    // The element-wise transforms read F32 words. `CastWidth` is the exception by construction: the width
    // a release chose for a control is what it undoes, so F16 is as valid a source as F32.
    const WeightGeometry from =
        !reads_values ? describe_tensor(source, false, 1)
        : transform == DerivedTransform::CastWidth ? describe_tensor(source, false, 1)
                                                   : require_f32(source, name);
    if (reads_values && source_bytes.size() != from.bytes) {
        refuse(std::string(source.id) + ": " + std::to_string(source_bytes.size()) +
               " bytes were read, and the object declares " + std::to_string(from.bytes));
    }
    if (transform == DerivedTransform::CastWidth) {
        if (from.format != QType::FP32 && from.format != QType::FP16) {
            refuse(std::string(source.id) + ": cast_width reads F32 or F16 words in a straight layout, "
                   "and this object is stored as " + source.format + " in " + source.layout);
        }
        if (source_bytes.size() != from.elements * (from.format == QType::FP32 ? 4 : 2)) {
            refuse(std::string(source.id) + ": " + std::to_string(from.elements) +
                   " words of the width it stores do not fit its " + std::to_string(from.bytes) +
                   " declared bytes");
        }
    }

    // `TiledColumns` states where a stored matrix's columns belong in the activation it multiplies. The
    // exporter tiled the value heads and left the matrix alone, so the numbers follow from the widths --
    // which is why the source is consulted for its column count and not for its bytes.
    if (transform == DerivedTransform::TiledColumns) {
        if (from.shape.size() != 2) {
            refuse(std::string(object.id) + ": a column gather describes a matrix, and " +
                   std::string(source.id) + " has " + std::to_string(from.shape.size()) +
                   " dimensions");
        }
        if (widths.head_rows == 0 || widths.value_heads == 0 ||
            widths.key_rows % widths.head_rows ||
            widths.value_heads % (widths.key_rows / widths.head_rows)) {
            refuse(std::string(object.id) +
                   ": its value heads are not a whole number of key heads, so there is no head order "
                   "to gather");
        }
        const auto columns = artifact::checked_mul(widths.value_heads, widths.head_rows,
                                                   "gathered columns");
        if (from.shape[1] != columns) {
            refuse(std::string(object.id) + ": " + std::string(source.id) + " has " +
                   std::to_string(from.shape[1]) + " columns, and the widths it names gather " +
                   std::to_string(columns) + " -- " + std::to_string(widths.value_heads) +
                   " value heads of " + std::to_string(widths.head_rows) + " -- so these are not that "
                   "matrix's columns");
        }
        if (target.shape.size() != 1 || target.elements != columns) {
            refuse(std::string(object.id) + ": a column gather over " + std::to_string(columns) +
                   " columns holds that many words, and this object declares " +
                   std::to_string(target.elements));
        }
        const auto key_heads = widths.key_rows / widths.head_rows;
        const auto per_key   = widths.value_heads / key_heads;
        Bytes out(static_cast<std::size_t>(target.bytes));
        // Column `c` of the stored matrix multiplies activation element `out[c]`: the head it was stored
        // under, in the grouped order the model reads.
        for (std::uint64_t column = 0; column < columns; ++column) {
            const auto head    = column / widths.head_rows;
            const auto lane    = column % widths.head_rows;
            const auto grouped = (head % key_heads) * per_key + head / key_heads;
            put_i32(out, static_cast<std::size_t>(column),
                    static_cast<std::int32_t>(grouped * widths.head_rows + lane));
        }
        return out;
    }

    // `UntileTaps` is the only transform that moves values between positions, so it is the only one
    // that has to agree with the model's widths as well as the object's shapes.
    if (transform == DerivedTransform::UntileTaps) {
        if (from.shape.size() != 2 || target.shape.size() != 2 ||
            target.shape[0] != from.shape[1] || target.shape[1] != from.shape[0]) {
            refuse(std::string(object.id) +
                   ": untile_taps turns a matrix into its transpose, and these two shapes are not "
                   "each other's transpose");
        }
        const auto taps = from.shape[1];
        if (const auto want = 2 * widths.key_rows + widths.value_heads * widths.head_rows;
            from.shape[0] != want) {
            refuse(std::string(object.id) + ": untile_taps reads " + std::to_string(want) +
                   " channels -- two key projections of " + std::to_string(widths.key_rows) +
                   " and " + std::to_string(widths.value_heads) + " value heads of " +
                   std::to_string(widths.head_rows) + " -- and " + std::string(source.id) +
                   " has " + std::to_string(from.shape[0]));
        }
        if (widths.head_rows == 0 || widths.key_rows % widths.head_rows ||
            widths.value_heads % (widths.key_rows / widths.head_rows)) {
            refuse(std::string(object.id) +
                   ": its value heads are not a whole number of key heads, so there is no head order "
                   "to undo");
        }

        // Channel `c` of the model's convolution comes from stored channel `order[c]`: the two key
        // projections first, then the value heads in the grouped order the exporter tiled.
        const auto key_heads = widths.key_rows / widths.head_rows;
        const auto per_key   = widths.value_heads / key_heads;
        Bytes out(static_cast<std::size_t>(target.bytes));
        for (std::uint64_t channel = 0; channel < from.shape[0]; ++channel) {
            std::uint64_t stored = channel;
            if (channel >= 2 * widths.key_rows) {
                const auto head = (channel - 2 * widths.key_rows) / widths.head_rows;
                const auto row  = (channel - 2 * widths.key_rows) % widths.head_rows;
                stored = 2 * widths.key_rows +
                         ((head % per_key) * key_heads + head / per_key) * widths.head_rows + row;
            }
            for (std::uint64_t tap = 0; tap < taps; ++tap) {
                put_bf16(out, tap * from.shape[0] + channel,
                         f32_at(source_bytes, static_cast<std::size_t>(stored * taps + tap)));
            }
        }
        return out;
    }

    if (target.elements != from.elements) {
        refuse(std::string(object.id) + ": it covers " + std::to_string(target.elements) +
               " elements and " + std::string(source.id) + " holds " +
               std::to_string(from.elements));
    }
    Bytes out(static_cast<std::size_t>(target.bytes));
    for (std::size_t index = 0; index < target.elements; ++index) {
        const auto value = transform == DerivedTransform::CastWidth && from.format == QType::FP16
                               ? f16_at(source_bytes, index)
                               : f32_at(source_bytes, index);
        if (transform == DerivedTransform::CastWidth) {
            // The same rule torch's `to(torch.bfloat16)` uses, applied to a value that was exact in the
            // release's own width. A control is a scale, not a quantised weight, so nothing here needs the
            // source's block scales to be read first.
            put_bf16(out, index, value);
            continue;
        }
        if (transform == DerivedTransform::NormCentre) {
            // llama.cpp stores a zero-centred gamma as `1 + w`, exact in F32 for every BF16 `w`, so
            // subtracting one recovers the value the model reads and the cast is exact.
            put_bf16(out, index, value - 1.0f);
            continue;
        }
        if (!(value < 0.0f)) {
            refuse(std::string(object.id) + ": " + std::string(source.id) +
                   " stores -exp(A_log), and element " + std::to_string(index) + " is " +
                   std::to_string(value));
        }
        put_f32(out, index, std::log(-value));
    }
    return out;
}

} // namespace ninfer::artifact
