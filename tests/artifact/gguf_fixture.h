#pragma once

// A synthetic GGUF writer for the container tests, in the shape the format specifies
// (`third_party/ggml-quants/include/gguf.h`): magic, version, counts, key/value records, a tensor
// directory, padding to `general.alignment`, then the tensor bytes. The directory's offsets are
// relative to the data section, as they are in a real file, so a shard's records and a whole
// model's are written the same way and a split is just several of these side by side.
//
// Every record field a check needs to corrupt is overridable, so the refusal cases exercise the
// reader's bounds rather than a hand-assembled byte string that could drift from the format.

#include "artifact/fixture.h"
#include "artifact/gguf_catalog.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer::test::artifact_gguf {

using ninfer::test::artifact_fixture::require;

// A tensor's dimensions, row-major, spelled the way the artifact schema spells them: a dimension list
// is a named type here rather than an inline `std::vector<...>`, because a plan compares a stored
// shape against a `Shape` and that is the comparison this fixture has to get right.
using Dims = std::vector<std::uint64_t>;

// A key/value record to emit, tagged with the `gguf.h: enum gguf_type` the test wants, so a check
// pins how a value must be read instead of trusting the writer's choice of width. `raw` is the
// escape hatch for records no well-typed factory builds: a value type the reader has never seen, a
// string that runs past the end of the file, an array length nothing could hold.
class Metadata {
public:
    enum class Kind : std::uint8_t {
        U8, I8, U16, I16, U32, I32, U64, I64, F32, F64, Bool, RawBool, Text, U32s, F32s, Texts, Raw
    };

    static Metadata u8(std::uint8_t value) { return integer(Kind::U8, value); }
    static Metadata i8(std::int8_t value) { return integer(Kind::I8, std::uint8_t(value)); }
    static Metadata u16(std::uint16_t value) { return integer(Kind::U16, value); }
    static Metadata i16(std::int16_t value) { return integer(Kind::I16, std::uint16_t(value)); }
    static Metadata u32(std::uint32_t value) { return integer(Kind::U32, value); }
    static Metadata i32(std::int32_t value) { return integer(Kind::I32, std::uint32_t(value)); }
    static Metadata u64(std::uint64_t value) { return integer(Kind::U64, value); }
    static Metadata i64(std::int64_t value) { return integer(Kind::I64, std::uint64_t(value)); }
    static Metadata f32(float value) {
        Metadata out;
        out.kind      = Kind::F32;
        out.value_f   = value;
        return out;
    }
    static Metadata f64(double value) {
        Metadata out;
        out.kind    = Kind::F64;
        out.value_f = value;
        return out;
    }
    static Metadata flag(bool value) {
        Metadata out;
        out.kind    = Kind::Bool;
        out.value_b = value;
        return out;
    }
    // A GGUF bool is an int8_t and `gguf_get_bool` reads it as `!= 0`, so a writer may store 2.
    static Metadata raw_bool(std::uint8_t value) { return integer(Kind::RawBool, value); }
    static Metadata text(std::string value) {
        Metadata out;
        out.kind        = Kind::Text;
        out.value_text  = std::move(value);
        return out;
    }
    static Metadata u32s(std::vector<std::uint32_t> values) {
        Metadata out;
        out.kind          = Kind::U32s;
        out.value_numbers = std::move(values);
        return out;
    }
    static Metadata f32s(std::vector<float> values) {
        Metadata out;
        out.kind         = Kind::F32s;
        out.value_floats = std::move(values);
        return out;
    }
    static Metadata texts(std::vector<std::string> values) {
        Metadata out;
        out.kind        = Kind::Texts;
        out.value_texts = std::move(values);
        return out;
    }
    static Metadata raw(std::uint32_t wire_type, std::vector<std::byte> body) {
        Metadata out;
        out.kind      = Kind::Raw;
        out.raw_type  = wire_type;
        out.raw_bytes = std::move(body);
        return out;
    }

    Kind kind = Kind::U32;
    std::uint64_t value_i = 0; // every integer kind, in two's complement at its own width
    double value_f        = 0;
    bool value_b          = false;
    std::string value_text;
    std::vector<std::uint32_t> value_numbers;
    std::vector<float> value_floats;
    std::vector<std::string> value_texts;
    std::uint32_t raw_type = 0;
    std::vector<std::byte> raw_bytes;

private:
    static Metadata integer(Kind kind, std::uint64_t bits) {
        Metadata out;
        out.kind    = kind;
        out.value_i = bits;
        return out;
    }
};

// One tensor directory record. `shape` is row-major, which the writer reverses the way a real
// writer does; `fastest` and `rank` replace that pair verbatim for a check that needs a record the
// model of the format would not produce.
struct Tensor {
    std::string name;
    std::uint32_t type = 0;
    Dims shape; // row-major, reversed by the writer into the wire's order
    std::vector<std::byte> rows;

    std::optional<Dims> fastest;                     // fastest-varying dimension first
    std::optional<std::uint32_t> rank;               // with `fastest`, whose size it must match
    std::optional<std::uint64_t> data_offset;        // from the data section, not the next slot
};

// The fixed-width little-endian writers. `Writer` uses them, and so do the checks that hand-build a
// header no writer would produce, so a corrupt record is assembled from the same bytes a valid one
// is made of.
inline void put_integer(std::vector<std::byte>& out, std::uint64_t bits, unsigned width) {
    for (unsigned shift = 0; shift < 8u * width; shift += 8) {
        out.push_back(std::byte((bits >> shift) & 0xffu));
    }
}
inline void put_u32(std::vector<std::byte>& out, std::uint32_t value) {
    put_integer(out, value, 4);
}
inline void put_u64(std::vector<std::byte>& out, std::uint64_t value) {
    put_integer(out, value, 8);
}
inline void put_string(std::vector<std::byte>& out, std::string_view text) {
    put_u64(out, std::uint64_t(text.size()));
    for (const char byte : text) {
        out.push_back(std::byte(std::uint8_t(byte)));
    }
}

// A deterministic tensor body: every byte a function of its index, so a read that lands at the
// wrong offset of the wrong file fails a comparison instead of matching a run of zeros.
inline std::vector<std::byte> pattern(std::size_t count, std::uint32_t seed) {
    std::vector<std::byte> bytes(static_cast<std::size_t>(count));
    for (std::size_t index = 0; index < bytes.size(); ++index) {
        bytes[index] = std::byte(std::uint8_t((index * 31u + seed * 17u + 7u) & 0xffu));
    }
    return bytes;
}

class Writer {
public:
    explicit Writer(std::filesystem::path path, std::uint32_t version = 3,
                    std::optional<std::uint32_t> alignment = std::nullopt)
        : path_(std::move(path)), version_(version), alignment_(alignment) {}

    void key(std::string name, Metadata value) {
        keys_.emplace_back(std::move(name), std::move(value));
    }
    void tensor(Tensor entry) { tensors_.push_back(std::move(entry)); }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    [[nodiscard]] std::uint64_t header_bytes() const noexcept { return header_bytes_; }
    // Where the data section begins, which the checks compare the catalogue's against.
    [[nodiscard]] std::uint64_t data_begin() const noexcept { return data_begin_; }

    // Serializes and writes the file, returning the offset its data section starts at.
    std::uint64_t write() {
        std::vector<std::byte> header;
        for (const char byte : std::array<char, 4>{'G', 'G', 'U', 'F'}) {
            header.push_back(std::byte(std::uint8_t(byte)));
        }
        put(header, std::uint32_t(version_));
        put(header, std::uint64_t(tensors_.size()));
        put(header, std::uint64_t(keys_.size() + (alignment_ ? 1 : 0)));

        // A raised alignment is a `general.alignment` record (uint32), which is how a reader learns
        // it: the data section's start is not a constant a reader may assume.
        if (alignment_) {
            artifact_gguf::put_string(header, "general.alignment");
            put(header, std::uint32_t(4)); // GGUF_TYPE_UINT32
            put(header, *alignment_);
        }

        for (const auto& [name, value] : keys_) {
            artifact_gguf::put_string(header, name);
            emit(header, value);
        }

        // The offsets are relative to the data section, so the directory's own length does not
        // depend on where that section lands and one pass places everything.
        const std::uint32_t pad = alignment_.value_or(32);
        std::uint64_t next      = 0;
        std::uint64_t end       = 0;
        std::vector<std::pair<const Tensor*, std::uint64_t>> placed; // tensor, offset
        placed.reserve(tensors_.size());
        for (const auto& tensor : tensors_) {
            const auto dims  = fastest_dims(tensor);
            const std::uint64_t offset = tensor.data_offset.value_or(next);
            const std::uint64_t span   = std::max(tensor.rows.size(), declared_bytes(tensor));
            artifact_gguf::put_string(header, tensor.name);
            const std::uint32_t rank = tensor.rank.value_or(std::uint32_t(dims.size()));
            put(header, rank);
            for (std::size_t dimension = 0; dimension < rank; ++dimension) {
                put(header, dimension < dims.size() ? dims[dimension] : std::uint64_t(0));
            }
            put(header, tensor.type);
            put(header, offset);
            placed.emplace_back(&tensor, offset);
            next = align_up(offset + span, pad);
            end  = std::max(end, offset + span);
        }

        header_bytes_ = header.size();
        data_begin_   = align_up(header.size(), pad);

        std::vector<std::byte> file(static_cast<std::size_t>(data_begin_ + end), std::byte{0});
        std::copy(header.begin(), header.end(), file.begin());
        for (const auto& [tensor, offset] : placed) {
            if (tensor->rows.empty()) { continue; }
            std::copy(tensor->rows.begin(), tensor->rows.end(),
                      file.begin() + std::ptrdiff_t(data_begin_ + offset));
        }

        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write(reinterpret_cast<const char*>(file.data()),
                  static_cast<std::streamsize>(file.size()));
        return data_begin_;
    }

private:
    [[nodiscard]] static std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
        return (value + alignment - 1) / alignment * alignment;
    }

    // The dimensions as the record stores them: GGUF puts the fastest-varying one first, a NInfer
    // shape puts it last.
    [[nodiscard]] static std::vector<std::uint64_t> fastest_dims(const Tensor& tensor) {
        if (tensor.fastest) { return *tensor.fastest; }
        return {tensor.shape.rbegin(), tensor.shape.rend()};
    }

    // The rows the catalogue would compute for the type, so a valid file's data section is long
    // enough for what its directory promises. Zero for a type NInfer keeps no rows of, where only
    // the bytes a check supplied are laid out.
    [[nodiscard]] static std::uint64_t declared_bytes(const Tensor& tensor) {
        const auto block =
            ninfer::artifact::ggml_block_shape(ninfer::artifact::GgmlType(tensor.type));
        if (!block) { return 0; }
        std::uint64_t elements = 1;
        for (const auto size : tensor.shape) {
            elements *= size;
        }
        return elements / block->elements * block->bytes;
    }

    template <class T>
    static void put(std::vector<std::byte>& out, T value) {
        static_assert(std::is_integral_v<T>, "the wire's scalars are fixed-width integers here");
        put_integer(out, std::uint64_t(value), unsigned(sizeof(T)));
    }

    static void put_float32(std::vector<std::byte>& out, float value) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof bits);
        put(out, bits);
    }

    static void put_float64(std::vector<std::byte>& out, double value) {
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof bits);
        put(out, bits);
    }

    // `gguf.h: enum gguf_type`: the type, then the value, little-endian and unpadded.
    static void emit(std::vector<std::byte>& out, const Metadata& value) {
        switch (value.kind) {
        case Metadata::Kind::U8:
            put(out, std::uint32_t(0)); // GGUF_TYPE_UINT8
            put(out, std::uint8_t(value.value_i));
            return;
        case Metadata::Kind::I8:
            put(out, std::uint32_t(1));
            put(out, std::uint8_t(value.value_i));
            return;
        case Metadata::Kind::U16:
            put(out, std::uint32_t(2));
            put(out, std::uint16_t(value.value_i));
            return;
        case Metadata::Kind::I16:
            put(out, std::uint32_t(3));
            put(out, std::uint16_t(value.value_i));
            return;
        case Metadata::Kind::U32:
            put(out, std::uint32_t(4));
            put(out, std::uint32_t(value.value_i));
            return;
        case Metadata::Kind::I32:
            put(out, std::uint32_t(5));
            put(out, std::uint32_t(value.value_i));
            return;
        case Metadata::Kind::F32:
            put(out, std::uint32_t(6));
            put_float32(out, float(value.value_f));
            return;
        case Metadata::Kind::Bool:
            put(out, std::uint32_t(7));
            put(out, std::uint8_t(value.value_b ? 1 : 0));
            return;
        case Metadata::Kind::RawBool:
            put(out, std::uint32_t(7));
            put(out, std::uint8_t(value.value_i));
            return;
        case Metadata::Kind::Text:
            put(out, std::uint32_t(8));
            artifact_gguf::put_string(out, value.value_text);
            return;
        case Metadata::Kind::U32s:
            put(out, std::uint32_t(9)); // GGUF_TYPE_ARRAY
            put(out, std::uint32_t(4));
            put(out, std::uint64_t(value.value_numbers.size()));
            for (const auto item : value.value_numbers) {
                put(out, item);
            }
            return;
        case Metadata::Kind::F32s:
            put(out, std::uint32_t(9));
            put(out, std::uint32_t(6));
            put(out, std::uint64_t(value.value_floats.size()));
            for (const auto item : value.value_floats) {
                put_float32(out, item);
            }
            return;
        case Metadata::Kind::Texts:
            put(out, std::uint32_t(9));
            put(out, std::uint32_t(8));
            put(out, std::uint64_t(value.value_texts.size()));
            for (const auto& item : value.value_texts) {
                artifact_gguf::put_string(out, item);
            }
            return;
        case Metadata::Kind::U64:
            put(out, std::uint32_t(10));
            put(out, std::uint64_t(value.value_i));
            return;
        case Metadata::Kind::I64:
            put(out, std::uint32_t(11));
            put(out, std::uint64_t(value.value_i));
            return;
        case Metadata::Kind::F64:
            put(out, std::uint32_t(12));
            put_float64(out, value.value_f);
            return;
        case Metadata::Kind::Raw:
            put(out, value.raw_type);
            out.insert(out.end(), value.raw_bytes.begin(), value.raw_bytes.end());
            return;
        }
    }

    std::filesystem::path path_;
    std::uint32_t version_;
    std::optional<std::uint32_t> alignment_;
    std::vector<std::pair<std::string, Metadata>> keys_;
    std::vector<Tensor> tensors_;
    std::uint64_t header_bytes_ = 0;
    std::uint64_t data_begin_   = 0;
};

// The formats the dense GGUF recipes store rows of, spelled as the wire spells them.
inline constexpr std::uint32_t kF32 = 0, kQ4_1 = 3, kQ8_0 = 8, kQ2_K = 10, kQ4_K = 12, kI64 = 27,
                                 kF64 = 28, kBF16 = 30, kQ8_K = 15;

struct Expected {
    std::string name;
    std::uint32_t type;
    Dims shape; // row-major: what the catalogue must report
    std::uint64_t bytes;
    std::uint64_t rows;
    std::uint64_t row_bytes;
};

// Shapes and sizes of the dense Qwen3.5 GGUF recipe (tools/convert/gguf_blocks.py's
// expected_tensors), at a scale a test can read: a block matrix per projection, the GDN controls as
// BF16 words, the norms and small controls as F32, an integer table, and a rank-3 tensor for an
// expert bank, which the plan addresses by its flattened rows.
//
// The block matrices' columns are whole blocks (256 elements for a K-quant), because that is what the
// `gguf_blocks_v1` layout requires of a matrix; `blk.0.attn_kv.weight` is deliberately 64 columns
// wide, so the tensor whose blocks straddle two rows is part of the fixture rather than a case only
// the geometry validator has ever seen. Two of these nine tensors are therefore not weights an entry
// can hold: `table` (an I64 no Op places) and that straddling matrix.
inline const std::vector<Expected> kModel = {
    {"token_embd.weight", kQ8_0, {128, 64}, 8704, 128, 68},
    {"output_norm.weight", kF32, {64}, 256, 1, 256},
    {"blk.0.attn_q.weight", kQ4_K, {128, 512}, 36864, 128, 288},
    {"blk.0.ffn_gate.weight", kQ4_K, {128, 512}, 36864, 128, 288},
    {"blk.0.ssm_alpha.weight", kBF16, {4, 64}, 512, 4, 128},
    {"blk.0.ssm_a", kF32, {8}, 32, 1, 32},
    {"blk.1.experts", kQ8_0, {2, 4, 64}, 544, 8, 68},
    {"table", kI64, {5}, 40, 1, 40},
    {"blk.0.attn_kv.weight", kQ4_K, {64, 64}, 2304, 64, 36},
};

inline const Expected* expected_for(std::string_view name) {
    for (const auto& entry : kModel) {
        if (entry.name == name) { return &entry; }
    }
    return nullptr;
}

// The tensors of `which`, in the order they go in the file, and their bodies by name.
inline std::map<std::string, std::vector<std::byte>>
write_tensors(Writer& writer, const std::vector<Expected>& which) {
    std::map<std::string, std::vector<std::byte>> bodies;
    std::uint32_t seed = 1;
    for (const auto& entry : which) {
        Tensor tensor;
        tensor.name  = entry.name;
        tensor.type  = entry.type;
        tensor.shape = entry.shape;
        tensor.rows  = pattern(std::size_t(entry.bytes), seed++);
        bodies.emplace(entry.name, tensor.rows);
        writer.tensor(std::move(tensor));
    }
    return bodies;
}

// The keys a dense Qwen3.5 release carries, including the tokenizer arrays a plan will eventually
// need a config for and the `split.count` that makes a shard set complete.
inline void model_keys(Writer& writer, std::uint32_t split_count = 0) {
    writer.key("general.architecture", Metadata::text("qwen35"));
    writer.key("general.name", Metadata::text("ninfer-gguf-fixture"));
    writer.key("qwen35.block_count", Metadata::u32(2));
    writer.key("qwen35.embedding_length", Metadata::u32(64));
    writer.key("qwen35.rope.theta", Metadata::f32(1000000.0f));
    writer.key("tokenizer.ggml.add_bos_token", Metadata::raw_bool(2));
    writer.key("tokenizer.ggml.tokens", Metadata::texts({"a", "b", "c"}));
    writer.key("tokenizer.ggml.token_type", Metadata::u32s({1, 3, 3}));
    if (split_count) { writer.key("split.count", Metadata::u32(split_count)); }
}

// One temporary directory of its own, removed with the fixture, as the artifact fixture does.
struct Scratch {
    std::filesystem::path directory;

    Scratch() {
        std::random_device entropy;
        for (int attempt = 0;; ++attempt) {
            const auto candidate = std::filesystem::temp_directory_path() /
                                   ("ninfer-gguf-" + std::to_string(entropy()) + "-" +
                                    std::to_string(entropy()));
            if (std::filesystem::create_directory(candidate)) {
                directory = candidate;
                return;
            }
            if (attempt == 16) { throw std::runtime_error("cannot create fixture directory"); }
        }
    }
    ~Scratch() {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
    Scratch(const Scratch&)            = delete;
    Scratch& operator=(const Scratch&) = delete;

    [[nodiscard]] std::filesystem::path operator/(std::string_view name) const {
        return directory / std::string(name);
    }
};

// Writes `body` over `path`, for the checks that start from bytes no GGUF writer would emit.
inline void write_bytes(const std::filesystem::path& path, const std::vector<std::byte>& body) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    if (!body.empty()) {
        file.write(reinterpret_cast<const char*>(body.data()),
                   static_cast<std::streamsize>(body.size()));
    }
}

// `bytes` of `path` from `offset`, read the way the Reader will read them: one positional read.
inline std::vector<std::byte> read_bytes(const std::filesystem::path& path, std::uint64_t offset,
                                         std::uint64_t bytes) {
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.seekg(std::streamoff(std::ptrdiff_t(offset)));
    std::vector<std::byte> body(static_cast<std::size_t>(bytes));
    file.read(reinterpret_cast<char*>(body.data()), static_cast<std::streamsize>(bytes));
    require(std::size_t(file.gcount()) == bytes, "fixture read fell short of the file");
    return body;
}

inline std::uint64_t file_bytes(const std::filesystem::path& path) {
    return std::filesystem::file_size(path);
}

} // namespace ninfer::test::artifact_gguf
