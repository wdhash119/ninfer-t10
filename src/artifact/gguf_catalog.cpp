#include "artifact/gguf_catalog.h"

#include "artifact/file_io.h"
#include "artifact/framing.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <limits>
#include <system_error>

namespace ninfer::artifact {
namespace {

// `gguf.h`'s magic and default alignment, and the versions whose records this parses: v2 and v3
// both carry 64-bit counts and 64-bit dimensions, where v1 carries 32-bit ones. gguf.h calls those
// counts int64_t, and every writer emits non-negative values, which is what `count` insists on.
constexpr std::array<std::byte, 4> kMagic{
    std::byte{'G'}, std::byte{'G'}, std::byte{'U'}, std::byte{'F'},
};
constexpr std::uint32_t kVersionMinimum = 2;
constexpr std::uint32_t kVersionMaximum = 3;
constexpr std::uint64_t kDefaultAlignment = 32; // gguf.c: GGUF_DEFAULT_ALIGNMENT
constexpr std::uint64_t kMaxAlignment     = 16ULL << 20;

// `ggml.h: GGML_MAX_DIMS`, named here instead of included so the container layer stays clear of the
// vendored ggml headers. It only bounds a record field.
constexpr std::uint32_t kMaxRank = 4;

// A GGUF string is a key, a token, a sentencepiece piece or a chat template. None runs to
// megabytes, and a corrupt 64-bit length must not decide how much memory an open allocates.
constexpr std::uint64_t kMaxStringBytes = 16ULL << 20;

// Arrays of arrays are legal and "not recommended" (`gguf.h`). Depth bounds the recursion one
// self-describing element type can otherwise force through a section.
constexpr std::size_t kMaxArrayDepth = 8;

constexpr std::size_t kWindowBytes = 128 * 1024;

// `gguf.h: enum gguf_type`, the wire numbering, which starts at UINT8 and puts BOOL at 7. Not the
// older in-memory enumeration that starts at BOOL.
enum GgufValueType : std::uint32_t {
    kTypeUInt8   = 0,
    kTypeInt8    = 1,
    kTypeUInt16  = 2,
    kTypeInt16   = 3,
    kTypeUInt32  = 4,
    kTypeInt32   = 5,
    kTypeFloat32 = 6,
    kTypeBool    = 7,
    kTypeString  = 8,
    kTypeArray   = 9,
    kTypeUInt64  = 10,
    kTypeInt64   = 11,
    kTypeFloat64 = 12,
};
constexpr std::uint32_t kValueTypeCount = 13;

// The fewest bytes an element of the type occupies, which is what bounds a declared element count
// against the bytes left in the file. A string pays its 64-bit length; a nested array, its element
// type and its count.
constexpr std::uint64_t type_minimum_bytes(std::uint32_t type) noexcept {
    switch (type) {
    case kTypeUInt8:
    case kTypeInt8:
    case kTypeBool: return 1;
    case kTypeUInt16:
    case kTypeInt16: return 2;
    case kTypeUInt32:
    case kTypeInt32:
    case kTypeFloat32: return 4;
    case kTypeUInt64:
    case kTypeInt64:
    case kTypeFloat64: return 8;
    case kTypeString: return 8;
    case kTypeArray: return 12;
    default: return 0;
    }
}

// One row per type id the vendored `ggml.h: enum ggml_type` enumerates, in its order. A row here
// lets a diagnostic name the type; a row with non-zero elements and bytes is one NInfer stores —
// the 21 `gguf_*` block formats of tools/artifact/formats.py, and the F32/F16/BF16/I8/I32/I64 and
// PQ2_0 rows that tools/convert/sources/gguf.py's BLOCK_GEOMETRY also lists. `format` is the
// artifact format whose rows a stored row already is; `direct` is the one a word or integer tensor
// takes. Where both are empty the type has no object format: no Op reads an I8 or I64 table, and
// PQ2_0's values exist only after a conversion decodes them.
struct GgmlEntry {
    std::uint32_t id;
    std::string_view name;
    std::string_view format;
    std::string_view direct;
    std::uint64_t elements;
    std::uint64_t bytes;
};

constexpr std::array<GgmlEntry, 37> kGgmlTypes{{
    {0, "F32", {}, "fp32", 1, 4},       {1, "F16", {}, "fp16", 1, 2},
    {2, "Q4_0", "gguf_q4_0", {}, 32, 18},    {3, "Q4_1", {}, {}, 0, 0},
    {6, "Q5_0", "gguf_q5_0", {}, 32, 22},    {7, "Q5_1", {}, {}, 0, 0},
    {8, "Q8_0", "gguf_q8_0", {}, 32, 34},    {9, "Q8_1", {}, {}, 0, 0},
    {10, "Q2_K", "gguf_q2_k", {}, 256, 84},  {11, "Q3_K", "gguf_q3_k", {}, 256, 110},
    {12, "Q4_K", "gguf_q4_k", {}, 256, 144}, {13, "Q5_K", "gguf_q5_k", {}, 256, 176},
    {14, "Q6_K", "gguf_q6_k", {}, 256, 210}, {15, "Q8_K", {}, {}, 0, 0},
    {16, "IQ2_XXS", "gguf_iq2_xxs", {}, 256, 66}, {17, "IQ2_XS", "gguf_iq2_xs", {}, 256, 74},
    {18, "IQ3_XXS", "gguf_iq3_xxs", {}, 256, 98}, {19, "IQ1_S", "gguf_iq1_s", {}, 256, 50},
    {20, "IQ4_NL", "gguf_iq4_nl", {}, 32, 18},     {21, "IQ3_S", "gguf_iq3_s", {}, 256, 110},
    {22, "IQ2_S", "gguf_iq2_s", {}, 256, 82},      {23, "IQ4_XS", "gguf_iq4_xs", {}, 256, 136},
    {24, "I8", {}, {}, 1, 1},              {25, "I16", {}, {}, 0, 0},
    {26, "I32", {}, "int32", 1, 4},       {27, "I64", {}, {}, 1, 8},
    {28, "F64", {}, {}, 0, 0},            {29, "IQ1_M", "gguf_iq1_m", {}, 256, 56},
    {30, "BF16", {}, "bf16", 1, 2},       {34, "TQ1_0", {}, {}, 0, 0},
    {35, "TQ2_0", {}, {}, 0, 0},          {39, "MXFP4", "gguf_mxfp4", {}, 32, 17},
    {40, "NVFP4", "gguf_nvfp4", {}, 64, 36}, {41, "Q1_0", {}, {}, 0, 0},
    {42, "Q2_0", "gguf_q2_0", {}, 64, 18},   {142, "PQ2_0", {}, {}, 128, 34},
    {143, "PTQ1_0", "gguf_ptq1_0", {}, 128, 28},
}};

const GgmlEntry* ggml_entry(std::uint32_t id) noexcept {
    const auto found = std::lower_bound(
        kGgmlTypes.begin(), kGgmlTypes.end(), id,
        [](const GgmlEntry& entry, std::uint32_t want) { return entry.id < want; });
    return found == kGgmlTypes.end() || found->id != id ? nullptr : &*found;
}

std::string id_name(std::uint32_t id) {
    if (const GgmlEntry* entry = ggml_entry(id)) { return std::string(entry->name); }
    return "ggml type " + std::to_string(id);
}

[[noreturn]] void reject(const std::filesystem::path& file, std::string_view what,
                         std::uint64_t position) {
    throw GgufError(file.string() + ": " + std::string(what) + " at byte " +
                    std::to_string(position));
}

// Little-endian reads of one file, bounded by a section end, refilled in 128 KiB windows.
//
// A GGUF header is small, but a 405B release's split shard names a fifth of a million tensors, and
// the converter slurps up to 64 MiB to parse one (tools/convert/sources/gguf.py). Offline that
// hardly matters; in an engine that opens a model on a service path it is a transient allocation
// the size of a header, so the window rolls instead of the file being read whole.
class Cursor {
public:
    Cursor(const InputFile& file, std::string_view section)
        : file_(file), section_(section), limit_(file.bytes()) {
        if (limit_ < kMagic.size()) { reject(file.path(), "file is shorter than the magic", 0); }
    }

    [[nodiscard]] std::uint64_t position() const noexcept { return position_; }

    void magic();
    [[nodiscard]] std::uint32_t u32();
    // A declared quantity — a count, a length, a dimension. gguf.h spells these int64_t, so a set
    // sign bit is damage, and taking it for a quantity would size a loop or an allocation.
    [[nodiscard]] std::uint64_t quantity(std::string_view what);
    // Any 64 bits, sign included: a stored int64 value is allowed to be negative.
    [[nodiscard]] std::uint64_t raw64();
    [[nodiscard]] std::string string();
    [[nodiscard]] GgufValue value(std::uint32_t type, std::size_t depth);

private:
    void take(std::byte* out, std::uint64_t n);
    void pull();
    [[nodiscard]] std::uint64_t unsigned_by(std::size_t width);
    [[nodiscard]] double floating(std::size_t width);
    void append_scalar(GgufValue& out, std::uint32_t type);

    const InputFile& file_;
    std::string_view section_;
    std::uint64_t position_ = 0;
    std::uint64_t limit_    = 0;
    std::vector<std::byte> window_;
    std::size_t window_at_  = 0;
    std::size_t window_end_ = 0;
};

void Cursor::magic() {
    std::array<std::byte, kMagic.size()> head{};
    take(head.data(), head.size());
    if (!std::equal(head.begin(), head.end(), kMagic.begin())) {
        reject(file_.path(), "not a GGUF file (the first four bytes are not \"GGUF\")", 0);
    }
}

void Cursor::take(std::byte* out, std::uint64_t count) {
    if (count > limit_ - position_) {
        reject(file_.path(), "truncated " + std::string(section_), position_);
    }
    while (count) {
        if (window_at_ == window_end_) { pull(); }
        const std::size_t have =
            static_cast<std::size_t>(std::min<std::uint64_t>(count, window_end_ - window_at_));
        std::memcpy(out, window_.data() + window_at_, have);
        window_at_ += have;
        position_ += have;
        out += have;
        count -= have;
    }
}

// Refill at the current position, so the window's own indices stay relative to `position_` and no
// partial-consumption state has to be tracked.
void Cursor::pull() {
    const std::uint64_t want = std::min<std::uint64_t>(kWindowBytes, limit_ - position_);
    if (!want) { reject(file_.path(), "truncated " + std::string(section_), position_); }
    window_.resize(static_cast<std::size_t>(want));
    window_at_  = 0;
    window_end_ = static_cast<std::size_t>(want);
    file_.read_exact(position_, window_);
}

std::uint32_t Cursor::u32() {
    std::array<std::byte, 4> raw{};
    take(raw.data(), raw.size());
    return read_u32_le(raw.data());
}

std::uint64_t Cursor::raw64() {
    std::array<std::byte, 8> raw{};
    take(raw.data(), raw.size());
    return read_u64_le(raw.data());
}

std::uint64_t Cursor::quantity(std::string_view what) {
    const std::uint64_t value = raw64();
    if (value > std::uint64_t(std::numeric_limits<std::int64_t>::max())) {
        reject(file_.path(), std::string(what) + " has its sign bit set", position_ - 8);
    }
    return value;
}

std::uint64_t Cursor::unsigned_by(std::size_t width) {
    std::array<std::byte, 8> raw{};
    take(raw.data(), width);
    return read_u64_le(raw.data()) & (width == 8 ? ~0ULL : (1ULL << (8 * width)) - 1);
}

double Cursor::floating(std::size_t width) {
    if (width == 4) {
        const std::uint32_t bits = u32();
        float value;
        std::memcpy(&value, &bits, sizeof value);
        return static_cast<double>(value);
    }
    std::array<std::byte, 8> raw{};
    take(raw.data(), raw.size());
    const std::uint64_t bits = read_u64_le(raw.data());
    double value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

void Cursor::append_scalar(GgufValue& out, std::uint32_t type) {
    switch (type) {
    case kTypeUInt8: out.value = unsigned_by(1); break;
    case kTypeInt8: out.value = std::int64_t(std::int8_t(unsigned_by(1))); break;
    case kTypeUInt16: out.value = unsigned_by(2); break;
    case kTypeInt16: out.value = std::int64_t(std::int16_t(unsigned_by(2))); break;
    case kTypeUInt32: out.value = unsigned_by(4); break;
    case kTypeInt32: out.value = std::int64_t(std::int32_t(u32())); break;
    case kTypeFloat32: out.value = floating(4); break;
    // A uint64 metadata value may hold more than 2^63-1; an int64 one may be negative. Only the
    // quantities above are held to gguf.h's signed range, because those drive loops and sizes.
    case kTypeUInt64: out.value = raw64(); break;
    case kTypeInt64: out.value = std::int64_t(raw64()); break;
    case kTypeFloat64: out.value = floating(8); break;
    case kTypeBool:
        // A GGUF bool is an int8_t (`gguf.h`) and `gguf_get_bool` reads it as `!= 0`, so a writer
        // that stores 2 is well formed. Refusing it here would reject a file llama.cpp loads.
        out.value = unsigned_by(1) != 0;
        break;
    default: break;
    }
}

std::string Cursor::string() {
    const std::uint64_t length = quantity("string length");
    if (length > kMaxStringBytes || length > limit_ - position_) {
        reject(file_.path(), "string of " + std::to_string(length) + " bytes does not fit",
               position_ - 8);
    }
    std::string text(static_cast<std::size_t>(length), '\0');
    take(reinterpret_cast<std::byte*>(text.data()), length);
    return text;
}

GgufValue Cursor::value(std::uint32_t type, std::size_t depth) {
    GgufValue out;
    if (type == kTypeString) {
        out.value = string();
        return out;
    }
    if (type == kTypeArray) {
        const std::uint32_t element = u32();
        const std::uint64_t length  = quantity("array length");
        const std::uint64_t each    = type_minimum_bytes(element);
        if (!each) {
            reject(file_.path(), "array of unknown element type " + std::to_string(element),
                   position_ - 4);
        }
        // The declared length has to be payable in bytes that exist, or a corrupt count would size
        // the vector below before the first read failed.
        if (length > (limit_ - position_) / each) {
            reject(file_.path(),
                   "array of " + std::to_string(length) + " elements does not fit the file",
                   position_ - 4);
        }
        if (element == kTypeArray && depth >= kMaxArrayDepth) {
            reject(file_.path(), "array nested deeper than 8", position_ - 4);
        }
        GgufValue::Array items;
        items.resize(static_cast<std::size_t>(length));
        for (auto& item : items) { item = value(element, depth + 1); }
        out.value = std::move(items);
        return out;
    }
    append_scalar(out, type);
    return out;
}

// `general.alignment`, which the spec allows a file to raise from the default. It must be a power
// of two: the data section starts at the tensor directory aligned up to it, and a value like 6
// would silently put every tensor read off its rows.
std::uint64_t shard_alignment(const std::map<std::string, GgufValue, std::less<>>& metadata,
                              const std::filesystem::path& path) {
    const auto found = metadata.find("general.alignment");
    if (found == metadata.end()) { return kDefaultAlignment; }
    const auto declared = found->second.cardinal();
    if (!declared) { reject(path, "general.alignment is not an integer", 0); }
    if (*declared == 0 || *declared > kMaxAlignment || (*declared & (*declared - 1)) != 0) {
        reject(path, "general.alignment must be a power of two of at most " +
                         std::to_string(kMaxAlignment) + " bytes, got " + std::to_string(*declared),
               0);
    }
    return *declared;
}

// One shard's header, records and tensor directory. Tensor bytes are never read: the file is open
// only while this runs, and the catalogue keeps no descriptor.
struct ParsedShard {
    GgufShard shard;
    // The 1-based place in the split the name gave this file, which is what its own `split.no` is
    // checked against; 1 for a release that is one file.
    std::uint64_t number = 1;
    std::map<std::string, GgufTensor, std::less<>> tensors;
    std::map<std::string, GgufValue, std::less<>> metadata;
};

// A `split.*` count this shard states, or nullopt where it states none: `gguf-split` writes its own
// place into every shard, while a file split by another tool states only what that tool chose to. An
// absent key is a shard that says nothing about this; a key that is present and holds something other
// than a nonnegative integer is a shard that says something this catalogue cannot read, which is a
// refusal rather than a silence.
std::optional<std::uint64_t> split_count(const ParsedShard& part, std::string_view key) {
    const auto found = part.metadata.find(std::string(key));
    if (found == part.metadata.end()) { return std::nullopt; }
    const auto stated = found->second.cardinal();
    if (!stated) {
        throw GgufError(part.shard.path.string() + ": " + std::string(key) +
                        " is not a nonnegative integer");
    }
    return stated;
}

ParsedShard parse_shard(const std::filesystem::path& path) {
    const InputFile file(path); // throws for a missing or unreadable file, with the path in it
    ParsedShard parsed;
    parsed.shard.path  = path;
    parsed.shard.bytes = file.bytes();

    Cursor cursor(file, "header");
    cursor.magic();
    const std::uint32_t version = cursor.u32();
    if (version < kVersionMinimum || version > kVersionMaximum) {
        reject(path, "GGUF version " + std::to_string(version) +
                         " records are not the v2/v3 layout this reads",
               4);
    }
    parsed.shard.version = version;
    const std::uint64_t tensor_count = cursor.quantity("tensor count");
    const std::uint64_t record_count = cursor.quantity("key/value count");

    for (std::uint64_t record = 0; record < record_count; ++record) {
        auto key = cursor.string();
        if (key.empty()) { reject(path, "key/value record with an empty key", cursor.position()); }
        const std::uint32_t type = cursor.u32();
        if (type >= kValueTypeCount) {
            reject(path, "value type " + std::to_string(type) + " of " + key, cursor.position());
        }
        GgufValue value = cursor.value(type, 0);
        // Checked before the move: an emplace that fails has already moved from its argument, which
        // would leave the message with no key to name.
        if (parsed.metadata.contains(key)) {
            reject(path, "key/value record " + key + " repeats", cursor.position());
        }
        parsed.metadata.emplace(std::move(key), std::move(value));
    }

    // The tensor directory. A tensor with a zero dimension holds no bytes, which is legal and
    // leaves its rows to the plan that asks for them.
    std::vector<std::pair<std::uint64_t, const GgufTensor*>> laid_out; // sorted by data offset
    laid_out.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(tensor_count, 1u << 16)));
    for (std::uint64_t index = 0; index < tensor_count; ++index) {
        GgufTensor tensor;
        tensor.name = cursor.string();
        const std::uint32_t rank = cursor.u32();
        if (rank > kMaxRank) {
            reject(path, tensor.name + " has " + std::to_string(rank) + " dimensions",
                   cursor.position());
        }
        std::uint64_t elements = 1;
        tensor.shape.resize(rank);
        for (std::uint32_t dimension = 0; dimension < rank; ++dimension) {
            // GGUF stores the fastest dimension first; NInfer shapes are row-major.
            const std::uint64_t size      = cursor.quantity("dimension");
            tensor.shape[rank - 1 - dimension] = size;
            elements = checked_mul(elements, size, (tensor.name + ": elements").c_str());
        }
        const std::uint32_t type_id = cursor.u32();
        const GgmlEntry* entry      = ggml_entry(type_id);
        if (!entry) {
            reject(path, tensor.name + " is " + id_name(type_id) + ", which ggml.h does not name",
                   cursor.position());
        }
        if (!entry->elements) {
            reject(path, tensor.name + " is " + id_name(type_id) +
                             ", which NInfer stores no rows of",
                   cursor.position());
        }
        if (elements % entry->elements) {
            reject(path,
                   tensor.name + ": " + std::to_string(elements) + " elements are not whole " +
                       std::string(entry->name) + " blocks",
                   cursor.position());
        }
        tensor.data_offset = cursor.quantity("tensor data offset");
        tensor.type        = static_cast<GgmlType>(type_id);
        tensor.bytes       = elements / entry->elements * entry->bytes;
        if (parsed.tensors.contains(tensor.name)) {
            reject(path, "tensor " + tensor.name + " repeats", cursor.position());
        }
        parsed.tensors.emplace(tensor.name, std::move(tensor));
    }

    parsed.shard.alignment   = shard_alignment(parsed.metadata, path);
    parsed.shard.data_begin  = align_up(cursor.position(), parsed.shard.alignment, "data offset");
    parsed.shard.tensor_count = parsed.tensors.size();

    // Tensor ranges may not overlap. Writers lay them out in directory order with alignment
    // padding between, so a collision means the directory lies about the file, and an overlap would
    // read one tensor's bytes for another's without any read ever failing.
    for (const auto& [name, tensor] : parsed.tensors) {
        laid_out.emplace_back(tensor.data_offset, &tensor);
    }
    std::sort(laid_out.begin(), laid_out.end(),
              [](const auto& left, const auto& right) {
                  return left.first < right.first ||
                         (left.first == right.first && left.second->name < right.second->name);
              });
    std::uint64_t end           = 0;
    const GgufTensor* owner     = nullptr; // the tensor whose rows reach `end`
    for (std::size_t index = 0; index < laid_out.size(); ++index) {
        const auto& [offset, tensor] = laid_out[index];
        if (index && offset < end) {
            reject(path, "tensor " + tensor->name + " at " + std::to_string(offset) +
                             " overlaps " + owner->name + ", which reaches " + std::to_string(end),
                   offset);
        }
        const std::uint64_t reaches =
            checked_add(offset, tensor->bytes, "tensor end");
        if (reaches > end) {
            end   = reaches;
            owner = tensor;
        }
    }
    parsed.shard.data_end = end;
    if (checked_add(parsed.shard.data_begin, end, "data section") > file.bytes()) {
        reject(path, "the data section is truncated: the directory names " +
                         std::to_string(end) + " bytes from byte " +
                         std::to_string(parsed.shard.data_begin) + " of a file of " +
                         std::to_string(file.bytes()),
               0);
    }
    return parsed;
}

// `tools/convert/sources/gguf.py: SPLIT_NAME` matches the same shape: `NAME-0000k-of-0000n.gguf`,
// five digits each, which is what llama.cpp's `gguf-split` and `llama-quantize --split-size` write.
bool parse_split_name(std::string_view file, std::string_view& base, std::uint64_t& index,
                      std::uint64_t& count) {
    constexpr std::string_view suffix = ".gguf";
    if (!file.ends_with(suffix)) { return false; }
    const std::string_view stem = file.substr(0, file.size() - suffix.size());
    // The least a shard name can be: one base byte, then -NNNNN-of-NNNNN.
    if (stem.size() < 16) { return false; }
    const std::size_t count_begin = stem.size() - 5;
    if (stem.substr(count_begin - 4, 4) != "-of-") { return false; }
    const std::size_t index_begin = count_begin - 9;
    if (stem[index_begin - 1] != '-') { return false; }
    // Both digit runs on their own: the four bytes between them are the literal "-of-", which the
    // line above already checked, so a single range over the tail would refuse every real name.
    const auto digits = [](std::string_view run) {
        return std::all_of(run.begin(), run.end(),
                           [](char digit) { return digit >= '0' && digit <= '9'; });
    };
    if (!digits(stem.substr(index_begin, 5)) || !digits(stem.substr(count_begin, 5))) {
        return false;
    }
    const std::from_chars_result parsed_index =
        std::from_chars(stem.data() + index_begin, stem.data() + index_begin + 5, index);
    const std::from_chars_result parsed_count =
        std::from_chars(stem.data() + count_begin, stem.data() + count_begin + 5, count);
    if (parsed_index.ec != std::errc{} || parsed_count.ec != std::errc{}) { return false; }
    if (index < 1 || count < index) { return false; }
    base = stem.substr(0, index_begin - 1); // the model's own name, before its shard suffix
    return true;
}

std::string shard_name(std::string_view base, std::uint64_t index, std::uint64_t count) {
    const auto pad = [](std::uint64_t value) {
        std::string digits = std::to_string(value);
        return std::string(5 - std::min<std::size_t>(digits.size(), 5), '0') + digits;
    };
    return std::string(base) + "-" + pad(index) + "-of-" + pad(count) + ".gguf";
}

} // namespace

std::string_view ggml_type_name(GgmlType type) noexcept {
    const GgmlEntry* entry = ggml_entry(std::uint32_t(type));
    return entry ? entry->name : std::string_view{};
}

std::optional<GgmlBlockShape> ggml_block_shape(GgmlType type) noexcept {
    const GgmlEntry* entry = ggml_entry(std::uint32_t(type));
    if (!entry || !entry->elements) { return std::nullopt; }
    return GgmlBlockShape{.elements = entry->elements, .bytes = entry->bytes};
}

std::string_view ggml_block_format(GgmlType type) noexcept {
    const GgmlEntry* entry = ggml_entry(std::uint32_t(type));
    return entry ? entry->format : std::string_view{};
}

std::optional<GgufObjectNaming> ggml_object_naming(GgmlType type) noexcept {
    const GgmlEntry* entry = ggml_entry(std::uint32_t(type));
    if (!entry) { return std::nullopt; }
    // A block type's rows are already the layout an Op wants, in the order the file holds them; the
    // words and integers take the plain little-endian layout. Neither moves a byte.
    if (!entry->format.empty()) {
        return GgufObjectNaming{.format = entry->format, .layout = "gguf_blocks_v1"};
    }
    if (!entry->direct.empty()) {
        return GgufObjectNaming{.format = entry->direct, .layout = "contiguous_le_v1"};
    }
    return std::nullopt;
}

std::optional<std::int64_t> GgufValue::integer() const noexcept {
    if (const auto* held = std::get_if<std::int64_t>(&value)) { return *held; }
    // An unsigned count that fits is still an integer count: which of the two the wire used is a
    // writer's choice, and a config field's meaning does not change with it.
    if (const auto* held = std::get_if<std::uint64_t>(&value)) {
        if (*held <= std::uint64_t(std::numeric_limits<std::int64_t>::max())) {
            return std::int64_t(*held);
        }
    }
    return std::nullopt;
}

std::optional<std::uint64_t> GgufValue::cardinal() const noexcept {
    if (const auto* held = std::get_if<std::uint64_t>(&value)) { return *held; }
    if (const auto* held = std::get_if<std::int64_t>(&value)) {
        if (*held >= 0) { return std::uint64_t(*held); }
    }
    return std::nullopt;
}

std::optional<double> GgufValue::real() const noexcept {
    if (const auto* held = std::get_if<double>(&value)) { return *held; }
    return std::nullopt;
}

std::optional<bool> GgufValue::flag() const noexcept {
    if (const auto* held = std::get_if<bool>(&value)) { return *held; }
    return std::nullopt;
}

std::optional<std::string_view> GgufValue::text() const noexcept {
    if (const auto* held = std::get_if<std::string>(&value)) { return std::string_view(*held); }
    return std::nullopt;
}

std::optional<std::span<const GgufValue>> GgufValue::array() const noexcept {
    if (const auto* held = std::get_if<GgufValue::Array>(&value)) {
        return std::span<const GgufValue>(*held);
    }
    return std::nullopt;
}

std::uint64_t GgufTensor::rows() const noexcept {
    // No overflow check: the catalogue only accepts a tensor whose elements count already fits, and
    // the leading dimensions' product is never more than that.
    std::uint64_t rows = 1;
    for (std::size_t dimension = 0; dimension + 1 < shape.size(); ++dimension) {
        rows *= shape[dimension];
    }
    return rows;
}

std::uint64_t GgufTensor::row_bytes() const noexcept {
    const std::uint64_t row_count = rows();
    return row_count ? bytes / row_count : 0;
}

GgufCatalog::GgufCatalog(const std::filesystem::path& entry) : entry_(entry) {
    // `filename()` returns a path by value, so its native string has to be held: `base` is a view
    // into it and names every shard the constructor goes on to open.
    const std::string name = entry.filename().string();
    std::string_view base;
    std::uint64_t index = 1;
    std::uint64_t count = 1;
    split_              = parse_split_name(name, base, index, count);
    if (split_ && index != 1) {
        reject(entry, "name the first shard of the split GGUF " + std::string(base), 0);
    }

    std::vector<ParsedShard> parsed;
    if (!split_) {
        parsed.push_back(parse_shard(entry));
    } else {
        const auto directory = entry.parent_path();
        for (std::uint64_t shard = 1; shard <= count; ++shard) {
            auto path = directory / shard_name(base, shard, count);
            std::error_code status;
            if (shard != 1 && !std::filesystem::exists(path, status)) {
                missing_shards_.push_back(shard);
                continue;
            }
            // Placed by the name's ordinal, not by its position in `parsed`: a shard missing from the
            // directory leaves a gap the next one's `split.no` must still agree with.
            parsed.push_back(parse_shard(path));
            parsed.back().number = shard;
        }
    }

    // Each shard states where it belongs: GGUF_KEY_SPLIT_NO (0-based) and GGUF_KEY_SPLIT_COUNT are
    // what llama.cpp's `gguf-split` writes into every one of them. A shard whose own number, or whose
    // count, disagrees with the name it was opened by was renamed, rebuilt or assembled from another
    // split -- and reading it as one model would mix unrelated tensors, silently, because each shard's
    // window still resolves and each tensor's bytes are still whole.
    if (split_) {
        for (const auto& part : parsed) {
            const std::string where = part.shard.path.string();
            const auto number = split_count(part, "split.no");
            const auto total = split_count(part, "split.count");
            // Some Unsloth releases write exactly this legacy pair in their last shard, while the
            // filename and the first shard still describe the complete split correctly. Tolerate only
            // that observed pair, not a general mismatch of shard ordinals or counts.
            const bool legacy_last = part.number > 1 && number && total && *number == 0 && *total == 1;
            if (number && *number != part.number - 1 && !legacy_last) {
                throw GgufError(where + ": split.no is " + std::to_string(*number) +
                                ", and the name makes this shard " + std::to_string(part.number) +
                                " of " + std::to_string(count));
            }
            if (total && *total != count && !legacy_last) {
                throw GgufError(where + ": split.count is " + std::to_string(*total) +
                                ", the name says " + std::to_string(count));
            }
        }
    }
    // The first shard's records describe the model; a later shard repeats them with its own
    // `split.*` added, so the first one's are the model's.
    metadata_ = std::move(parsed.front().metadata);
    const std::uint64_t alignment = parsed.front().shard.alignment;

    for (auto& part : parsed) {
        if (part.shard.alignment != alignment) {
            throw GgufError(part.shard.path.string() + ": general.alignment is " +
                            std::to_string(part.shard.alignment) + ", the first shard's is " +
                            std::to_string(alignment));
        }
        const std::size_t number = shards_.size();
        for (auto& [name, tensor] : part.tensors) {
            tensor.shard = number;
            if (tensors_.contains(name)) {
                throw GgufError(part.shard.path.string() + ": tensor " + name +
                                " repeats another shard's");
            }
            tensors_.emplace(name, std::move(tensor));
        }
        shards_.push_back(std::move(part.shard));
    }

    // GGUF_KEY_SPLIT_TENSOR_COUNT, the number of tensors the whole split holds. It is only a claim
    // about a complete set: a shard the directory lacks makes the count this catalogue holds a
    // smaller one for reasons the release is not wrong about, which `missing_shards()` already names.
    // A key of another type is refused either way -- that is a record nothing can compare, not a
    // record a missing shard explains.
    if (split_) {
        if (const auto found = metadata_.find("split.tensors.count"); found != metadata_.end()) {
            const auto declared = found->second.cardinal();
            if (!declared) {
                throw GgufError(entry_.string() +
                                ": split.tensors.count is not a nonnegative integer");
            }
            if (missing_shards_.empty() && *declared != tensors_.size()) {
                throw GgufError(entry_.string() + ": split.tensors.count is " +
                                std::to_string(*declared) + ", and the " +
                                std::to_string(shards_.size()) + " shards hold " +
                                std::to_string(tensors_.size()) + " tensors");
            }
        }
    }

    // Windows back to back, starting at zero. `Reader::segments()` maps a payload offset to
    // `payload_starts[file] + (offset - logical_begin)`, and a GGUF file has no header of its own to
    // step over, so a shard whose window begins at its logical begin and spans its whole length
    // makes a tensor's payload offset its own byte offset in that shard. For a single-file GGUF the
    // first shard's logical begin is zero, so a payload offset is exactly the file offset a
    // diagnostic would quote.
    std::uint64_t running = 0;
    for (auto& shard : shards_) {
        shard.logical_begin = running;
        running             = checked_add(running, shard.bytes, "payload bytes");
    }
    payload_bytes_ = running;
}

std::uint64_t GgufCatalog::alignment() const noexcept {
    // Every shard of a split is required to declare the same alignment, so the first one's is the
    // alignment every stored offset in the catalogue honors.
    return shards_.empty() ? 0 : shards_.front().alignment;
}

std::string GgufCatalog::architecture() const {
    const auto found = text("general.architecture");
    return found ? std::string(*found) : std::string{};
}

bool GgufCatalog::holds(std::string_view name) const {
    return tensors_.find(std::string(name)) != tensors_.end();
}

const GgufTensor& GgufCatalog::tensor(std::string_view name) const {
    const auto found = tensors_.find(std::string(name));
    if (found == tensors_.end()) {
        throw ArtifactError(entry_.string() + ": tensor " + std::string(name) + " is absent");
    }
    return found->second;
}

std::optional<std::int64_t> GgufCatalog::integer(std::string_view key) const {
    const auto found = metadata_.find(std::string(key));
    return found == metadata_.end() ? std::nullopt : found->second.integer();
}

std::optional<std::uint64_t> GgufCatalog::cardinal(std::string_view key) const {
    const auto found = metadata_.find(std::string(key));
    return found == metadata_.end() ? std::nullopt : found->second.cardinal();
}

std::optional<double> GgufCatalog::real(std::string_view key) const {
    const auto found = metadata_.find(std::string(key));
    return found == metadata_.end() ? std::nullopt : found->second.real();
}

std::optional<bool> GgufCatalog::flag(std::string_view key) const {
    const auto found = metadata_.find(std::string(key));
    return found == metadata_.end() ? std::nullopt : found->second.flag();
}

std::optional<std::string_view> GgufCatalog::text(std::string_view key) const {
    const auto found = metadata_.find(std::string(key));
    return found == metadata_.end() ? std::nullopt : found->second.text();
}

std::optional<std::span<const GgufValue>> GgufCatalog::array(std::string_view key) const {
    const auto found = metadata_.find(std::string(key));
    return found == metadata_.end() ? std::nullopt : found->second.array();
}

std::uint64_t GgufCatalog::payload_offset(std::string_view name, std::uint64_t data_offset) const {
    const GgufTensor& held = tensor(name);
    if (data_offset > held.bytes) {
        throw ArtifactError(entry_.string() + ": " + std::string(name) + " holds " +
                            std::to_string(held.bytes) + " bytes, offset " +
                            std::to_string(data_offset) + " is past them");
    }
    const auto& shard = shards_[held.shard];
    // A tensor's bytes sit at its own offset from its shard's data section, and a request is an
    // offset into those rows. Both terms are needed: dropping the first would resolve every tensor
    // in a file to the start of the data section — a plausible-looking weight and the wrong one.
    const std::uint64_t file_offset =
        checked_add(shard.data_begin, held.data_offset, "tensor data offset");
    return checked_add(shard.logical_begin,
                       checked_add(file_offset, data_offset, "offset into the tensor"),
                       "payload offset");
}

std::uint64_t GgufCatalog::payload_row_offset(std::string_view name, std::uint64_t row,
                                              std::uint64_t row_bytes) const {
    const GgufTensor& held = tensor(name);
    if (row_bytes == 0) {
        throw ArtifactError(entry_.string() + ": " + std::string(name) + " rows are 0 bytes wide");
    }
    if (row > held.bytes / row_bytes) {
        throw ArtifactError(entry_.string() + ": " + std::string(name) + " holds " +
                            std::to_string(held.bytes / row_bytes) + " rows of " +
                            std::to_string(row_bytes) + " bytes, row " + std::to_string(row) +
                            " is past them");
    }
    return payload_offset(name, row * row_bytes);
}

std::vector<FileRecord> GgufCatalog::file_records() const {
    std::vector<FileRecord> records;
    records.reserve(shards_.size());
    for (const auto& shard : shards_) {
        // The Reader joins a relative path to the entry's directory, which is where `gguf-split`
        // writes the other shards; the absolute path stays in GgufShard for diagnostics.
        records.push_back(FileRecord{.path          = shard.path.filename().string(),
                                     .payload_bytes = shard.bytes,
                                     .logical_begin = shard.logical_begin});
    }
    return records;
}

} // namespace ninfer::artifact
