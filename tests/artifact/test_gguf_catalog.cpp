// The container side of reading a GGUF directly: which bytes of which file hold which tensor, and
// what a file must not be allowed to claim.
//
// The property every check here protects is that a payload offset resolves to one contiguous range
// of one real file, so the Reader can read a model's weights where they lie instead of copying them
// somewhere. Everything the format leaves out — components, config, bindings, uses, resources — is
// the model loader's plan, not the catalogue's, and no check here asks for it.

#include "artifact/fixture.h"
#include "artifact/gguf_catalog.h"
#include "artifact/gguf_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test::artifact_fixture;
using namespace ninfer::test::artifact_gguf;

// The synthetic dense model these checks read is described once, in gguf_fixture.h, so the Reader
// checks open the very file the catalogue checks parse: `kModel`, `expected_for`, `write_tensors`
// and `model_keys` come from there, along with the ggml type constants.

// The ggml type table, which the plan uses to name an object's format without a lookup into the
// converter. The numbers are the `gguf_*` rows of tools/artifact/formats.py; a row of either table
// that drifts from the other fails here.
void type_table() {
    struct Row {
        std::uint32_t type;
        std::string_view name;
        std::string_view format; // empty when the parameter's direct format applies
        std::uint64_t elements;
        std::uint64_t bytes;
    };
    constexpr Row rows[] = {
        {kF32, "F32", {}, 1, 4},
        {kBF16, "BF16", {}, 1, 2},
        {kI64, "I64", {}, 1, 8},
        {kQ8_0, "Q8_0", "gguf_q8_0", 32, 34},
        {2, "Q4_0", "gguf_q4_0", 32, 18},
        {6, "Q5_0", "gguf_q5_0", 32, 22},
        {kQ2_K, "Q2_K", "gguf_q2_k", 256, 84},
        {11, "Q3_K", "gguf_q3_k", 256, 110},
        {kQ4_K, "Q4_K", "gguf_q4_k", 256, 144},
        {13, "Q5_K", "gguf_q5_k", 256, 176},
        {14, "Q6_K", "gguf_q6_k", 256, 210},
        {16, "IQ2_XXS", "gguf_iq2_xxs", 256, 66},
        {17, "IQ2_XS", "gguf_iq2_xs", 256, 74},
        {18, "IQ3_XXS", "gguf_iq3_xxs", 256, 98},
        {19, "IQ1_S", "gguf_iq1_s", 256, 50},
        {20, "IQ4_NL", "gguf_iq4_nl", 32, 18},
        {21, "IQ3_S", "gguf_iq3_s", 256, 110},
        {22, "IQ2_S", "gguf_iq2_s", 256, 82},
        {23, "IQ4_XS", "gguf_iq4_xs", 256, 136},
        {29, "IQ1_M", "gguf_iq1_m", 256, 56},
        {39, "MXFP4", "gguf_mxfp4", 32, 17},
        {40, "NVFP4", "gguf_nvfp4", 64, 36},
        {42, "Q2_0", "gguf_q2_0", 64, 18},
        {142, "PQ2_0", {}, 128, 34}, // converts decoded, so it has no row format of its own
        {143, "PTQ1_0", "gguf_ptq1_0", 128, 28},
    };
    for (const auto& row : rows) {
        const auto shape = ggml_block_shape(GgmlType(row.type));
        require(shape.has_value(), "a type the GGUF recipes store must have a row");
        require(shape->elements == row.elements && shape->bytes == row.bytes,
                "a ggml row must be the size tools/artifact/formats.py says it is");
        require(ggml_type_name(GgmlType(row.type)) == row.name, "a type must be named as GGUF does");
        require(ggml_block_format(GgmlType(row.type)) == row.format,
                "a stored block type must name the artifact format its rows already are");
    }

    // Types ggml.h enumerates and no NInfer Op reads. They stay in the table so a refusal can say
    // which one a file used, and carry no row so no plan can ask for bytes with no destination.
    for (const std::uint32_t unsupported : {kQ4_1, std::uint32_t(7), std::uint32_t(9), kQ8_K,
                                            std::uint32_t(25), kF64, std::uint32_t(34),
                                            std::uint32_t(35), std::uint32_t(41)}) {
        require(ggml_type_name(GgmlType(unsupported)) != std::string_view{},
                "a refused type still has to be named in the refusal");
        require(!ggml_block_shape(GgmlType(unsupported)).has_value(),
                "a type no Op reads has no rows to store");
    }
    // An id the header does not enumerate is indistinguishable from a corrupt record, and says so.
    require(ggml_type_name(GgmlType(100)).empty() &&
                !ggml_block_shape(GgmlType(100)).has_value(),
            "an id ggml.h does not enumerate has no name and no row");
}

void single_file() {
    Scratch scratch;
    Writer writer(scratch / "model.gguf");
    model_keys(writer);
    const auto bodies = write_tensors(writer, kModel);
    const auto begin  = writer.write();

    const GgufCatalog catalog(writer.path());
    require(catalog.entry() == writer.path(), "the entry is the file that was opened");
    require(!catalog.split(), "a whole model is not a split");
    require(catalog.shards().size() == 1, "a whole model is one shard");
    require(catalog.missing_shards().empty(), "a whole model holds nothing elsewhere");

    const auto& shard = catalog.shards()[0];
    require(shard.version == 3, "the version arrives as the file states it");
    require(shard.bytes == file_bytes(writer.path()), "a shard's length is its file's length");
    require(shard.alignment == 32, "a GGUF without general.alignment takes the default 32");
    // The data section has to begin where the writer began it. Every payload offset is built from
    // this one, so a disagreement would read the wrong bytes for every tensor in the file, and no
    // read would ever fail to say so.
    require(shard.data_begin == begin, "the data section follows the tensor directory");
    require(shard.data_begin == (writer.header_bytes() + 31) / 32 * 32,
            "the data section is aligned up to general.alignment");
    require(shard.data_begin < shard.bytes, "a model's bytes have to be in the file");
    require(shard.tensor_count == kModel.size(), "every tensor of the directory is counted");
    require(shard.logical_begin == 0, "a single file's window begins at zero");
    require(catalog.payload_bytes() == shard.bytes, "a single file's payload is its own length");

    require(catalog.tensors().size() == kModel.size(), "every tensor must be reachable");
    // The directory is keyed and walked by name, which is what lets a plan report a missing tensor by
    // name instead of by position. Pinned as an ordering over the map rather than against whichever
    // name the fixture happens to sort first.
    bool         ordered   = true;
    std::string  previous;
    for (const auto& [name, tensor] : catalog.tensors()) {
        if (!previous.empty() && !(previous < name)) { ordered = false; }
        previous = name;
    }
    require(ordered && catalog.tensors().count("blk.0.attn_q.weight") == 1,
            "tensors are indexed and ordered by name");

    for (const auto& [name, tensor] : catalog.tensors()) {
        const Expected* want = expected_for(name);
        require(want != nullptr, "an unexpected tensor arrived");
        require(tensor.shape == want->shape,
                "GGUF stores the fastest dimension first, a NInfer shape last");
        require(tensor.type == GgmlType(want->type), "the type arrives as the wire id");
        require(tensor.bytes == want->bytes, "a tensor's bytes are whole blocks of its type");
        require(tensor.rows() == want->rows, "rows are every dimension but the last");
        require(tensor.row_bytes() == want->row_bytes, "one row is whole blocks of the type");
        require(tensor.shard == 0, "every tensor of one file belongs to that file");

        // The property the rest of the design rests on: for a GGUF that is one file, a payload
        // offset *is* that file's byte offset. Nothing translates it, so nothing can mistranslate
        // it, and the Reader's positional read needs no bounce buffer and no copy.
        const auto offset = catalog.payload_offset(name);
        require(offset == shard.data_begin + tensor.data_offset,
                "a payload offset is the shard's own byte offset");
        require(read_bytes(writer.path(), offset, tensor.bytes) == bodies.at(name),
                "reading a tensor's payload range returns the tensor");

        // Row by row as well: a plan takes row ranges, and a row of a block matrix is a byte range
        // of it. A row that needed re-encoding to reach would fail here as one that is misplaced.
        for (std::uint64_t row = 0; row < want->rows; ++row) {
            const auto row_offset = catalog.payload_row_offset(name, row, want->row_bytes);
            require(row_offset == offset + row * want->row_bytes,
                    "a row is a byte range of its tensor, not a seek through it");
            const auto& body = bodies.at(name);
            const auto got   = read_bytes(writer.path(), row_offset, want->row_bytes);
            require(std::equal(got.begin(), got.end(),
                               body.begin() + std::ptrdiff_t(row * want->row_bytes)),
                    "a row read alone is the file's row");
        }
    }

    // The metadata is the config source a direct GGUF load reads, so it has to survive intact.
    require(catalog.text("general.architecture") == "qwen35",
            "the architecture names the plan the loader picks");
    require(catalog.cardinal("qwen35.block_count") == 2, "a block count is a count");
    require(catalog.integer("qwen35.embedding_length") == 64,
            "a signed read of an unsigned count is still the count");
    require(catalog.real("qwen35.rope.theta") == double(1000000.0f),
            "a binary32 theta widens exactly to double");
    require(catalog.flag("tokenizer.ggml.add_bos_token") == true,
            "a GGUF bool is an int8_t, and any non-zero byte is true");
    const auto tokens = catalog.array("tokenizer.ggml.tokens");
    require(tokens && tokens->size() == 3 && (*tokens)[2].text() == "c",
            "a tokenizer's tokens arrive as the file's array");
    const auto kinds = catalog.array("tokenizer.ggml.token_type");
    require(kinds && kinds->size() == 3 && (*kinds)[1].cardinal() == 3,
            "a tokenizer's token types arrive as the file's array");
}

// Every wire value type, read through each accessor, and each accessor asked for a shape the value
// does not have. A config parser that guessed widths would agree with a writer that guessed them
// back; pinning the pair here is what keeps that from going unnoticed.
void metadata_ladder() {
    Scratch scratch;
    Writer writer(scratch / "model.gguf");
    writer.key("u8", Metadata::u8(200));
    writer.key("i8", Metadata::i8(-3));
    writer.key("u16", Metadata::u16(65535));
    writer.key("i16", Metadata::i16(-2));
    writer.key("u32", Metadata::u32(3));
    writer.key("i32", Metadata::i32(-7));
    writer.key("u64", Metadata::u64(std::uint64_t(1) << 40));
    writer.key("i64", Metadata::i64(-1));
    writer.key("f32", Metadata::f32(0.5f));
    writer.key("f64", Metadata::f64(0.25));
    writer.key("yes", Metadata::flag(true));
    writer.key("no", Metadata::flag(false));
    writer.key("two", Metadata::raw_bool(2));
    writer.key("text", Metadata::text("hello"));
    writer.key("numbers", Metadata::u32s({1, 2, 3}));
    writer.key("floats", Metadata::f32s({0.5f, 0.25f}));
    writer.key("strings", Metadata::texts({"a", "bb"}));
    Tensor tensor;
    tensor.name  = "table";
    tensor.type  = kI64;
    tensor.shape = {5};
    tensor.rows  = pattern(40, 4);
    writer.tensor(std::move(tensor));
    writer.write();

    const GgufCatalog catalog(writer.path());
    require(catalog.cardinal("u8") == 200 && catalog.integer("u8") == 200, "a u8 is a count");
    require(catalog.integer("i8") == -3, "an i8 keeps its sign");
    require(!catalog.cardinal("i8").has_value(), "a negative value is not a count");
    require(catalog.cardinal("u16") == 65535, "a u16 keeps its width");
    require(catalog.integer("i16") == -2, "an i16 keeps its sign");
    require(catalog.integer("i32") == -7, "an i32 keeps its sign");
    require(catalog.cardinal("u64") == (std::uint64_t(1) << 40), "a u64 keeps its width");
    require(!catalog.cardinal("i64").has_value(), "a negative i64 is not a count");
    require(catalog.real("f32") == 0.5 && catalog.real("f64") == 0.25,
            "a float is read as a float, exactly");
    require(catalog.integer("f32") == std::nullopt && catalog.cardinal("f64") == std::nullopt,
            "a float is not an integer");
    require(catalog.integer("u32") == 3 && catalog.text("u32") == std::nullopt &&
                catalog.flag("u32") == std::nullopt && catalog.real("u32") == std::nullopt,
            "an integer is not a string, a flag or a float");
    require(catalog.flag("yes") == true && catalog.flag("no") == false, "a bool is a bool");
    require(catalog.flag("two") == true, "a non-zero bool byte is true, as gguf_get_bool reads it");
    require(catalog.flag("u8") == std::nullopt, "an integer is not a flag");
    require(catalog.text("text") == "hello", "a string is a string");
    require(catalog.array("numbers") && catalog.array("numbers")->size() == 3,
            "an array of integers is an array");
    require(catalog.array("u32") == std::nullopt, "a scalar is not an array");
    const auto floats = catalog.array("floats");
    require(floats && (*floats)[1].real() == 0.25, "an array of floats keeps its values");
    const auto strings = catalog.array("strings");
    require(strings && (*strings)[1].text() == "bb" && (*strings)[0].text() == "a",
            "an array of strings keeps its values");
    require(catalog.integer("absent") == std::nullopt && catalog.text("absent") == std::nullopt &&
                catalog.array("absent") == std::nullopt,
            "a key a file does not have is absent, not an error");
}

// A release may raise `general.alignment`, and the file's data section begins at the directory's end
// aligned up to it. A reader that took the default would put every tensor out of place while reading
// a file that never looks truncated.
void raised_alignment() {
    Scratch scratch;
    Writer writer(scratch / "model.gguf", 3, std::optional<std::uint32_t>(64));
    model_keys(writer);
    const auto bodies = write_tensors(writer, {kModel[5], kModel[0]});
    const auto begin  = writer.write();
    const GgufCatalog catalog(writer.path());
    const auto& shard = catalog.shards()[0];
    require(shard.alignment == 64, "general.alignment is the file's own alignment");
    require(shard.data_begin == begin, "the data section follows a raised alignment");
    require(shard.data_begin % 64 == 0, "the data section begins on the alignment it declared");
    for (const auto& [name, body] : bodies) {
        const auto& tensor = catalog.tensor(name);
        require(read_bytes(writer.path(), catalog.payload_offset(name), tensor.bytes) == body,
                "a raised alignment moves every tensor with it");
    }
}

// A llama.cpp split: each shard holds the whole metadata and a slice of the tensors, and each
// tensor's offset is relative to *its own* shard's data section. Reading one therefore needs the
// shard as well as the offset, which is what the payload windows carry.
void split_shards() {
    Scratch scratch;
    const auto first = scratch / "model-00001-of-00003.gguf";
    Writer one(first);
    model_keys(one, 3);
    auto bodies = write_tensors(one, {kModel[0]});
    one.write();

    Writer two(scratch / "model-00002-of-00003.gguf");
    model_keys(two, 3);
    for (auto& [name, body] : write_tensors(two, {kModel[2], kModel[3]})) {
        bodies.emplace(name, std::move(body));
    }
    two.write();

    Writer three(scratch / "model-00003-of-00003.gguf");
    model_keys(three, 3);
    for (auto& [name, body] : write_tensors(three, {kModel[1], kModel[7]})) {
        bodies.emplace(name, std::move(body));
    }
    three.write();

    const GgufCatalog catalog(first);
    require(catalog.split(), "a shard name makes a split");
    require(catalog.shards().size() == 3, "every shard the name implies is read");
    require(catalog.missing_shards().empty(), "nothing of this split is missing");
    require(catalog.tensors().size() == 5, "a split's tensors are one directory");

    const auto records = catalog.file_records();
    require(records.size() == 3, "every shard becomes a file record");
    for (std::size_t index = 0; index < records.size(); ++index) {
        const auto& shard = catalog.shards()[index];
        require(records[index].path == shard.path.filename().string(),
                "a record names the file beside the entry, which is where gguf-split writes it");
        require(records[index].payload_bytes == shard.bytes,
                "a record's payload is the whole file, whose own offsets it keeps");
        require(records[index].logical_begin == shard.logical_begin,
                "a record's begin is the window the catalogue computed");
        // Adjacent and ascending, which is the shape `Reader::segments()` walks with an
        // upper_bound: a gap or an inversion there would resolve a read to the wrong file.
        if (index) {
            require(shard.logical_begin ==
                        catalog.shards()[index - 1].logical_begin +
                            catalog.shards()[index - 1].bytes,
                    "shard windows are adjacent, with no overlap and no gap");
        }
    }
    std::uint64_t total = 0;
    for (const auto& record : records) {
        total += record.payload_bytes;
    }
    require(catalog.payload_bytes() == total, "the payload spans every shard");

    for (const auto& [name, tensor] : catalog.tensors()) {
        const auto& shard = catalog.shards()[tensor.shard];
        require(tensor.shape == expected_for(name)->shape, "a split keeps a shape intact");
        const auto offset = catalog.payload_offset(name);
        require(offset >= shard.logical_begin && offset < shard.logical_begin + shard.bytes,
                "a payload offset lies inside the window of the shard that holds the tensor");
        // The mapping `Reader::segments()` performs, read backwards. A GGUF file has no per-file
        // header of its own to step over, so the file's offset is the payload offset less the
        // window's begin, and the tensor's own offset is relative to its shard's data section.
        require(offset - shard.logical_begin == shard.data_begin + tensor.data_offset,
                "a shard's tensor offsets are relative to that shard's data section");
        const auto path = catalog.entry().parent_path() / *records[tensor.shard].path;
        require(read_bytes(path, offset - shard.logical_begin, tensor.bytes) == bodies.at(name),
                "a split's tensor reads from the shard that holds it");
    }

    // Two shards may each hold a tensor at the offset their own data section begins at. The windows
    // are what keeps those apart: without them, one tensor's bytes would answer for the other's.
    require(catalog.tensor("token_embd.weight").data_offset == 0 &&
                catalog.tensor("output_norm.weight").data_offset == 0,
            "both tensors start their shard's data section");
    require(catalog.payload_offset("token_embd.weight") !=
                catalog.payload_offset("output_norm.weight"),
            "the same offset in two shards is not the same weight");
}

// A release whose last shard is a table another source names opens without it, as the converter's
// GGUFSplit does. The shard is reported missing and its tensors are simply absent, so the plan can
// say what it needs instead of the container refusing a model that runs.
void missing_shard() {
    Scratch scratch;
    const auto first = scratch / "model-00001-of-00003.gguf";
    Writer one(first);
    model_keys(one, 3);
    write_tensors(one, {kModel[0]});
    one.write();
    Writer two(scratch / "model-00002-of-00003.gguf");
    model_keys(two, 3);
    write_tensors(two, {kModel[2]});
    two.write();

    const GgufCatalog catalog(first);
    require(catalog.split(), "a shard name still makes a split");
    require(catalog.shards().size() == 2, "only the shards that exist are read");
    require(catalog.missing_shards() == std::vector<std::uint64_t>({3}),
            "the shard that is absent is the one the plan needs to explain");
    require(catalog.tensors().size() == 2, "a missing shard holds none of the tensors");
    require(!catalog.holds("output_norm.weight"), "a tensor of a missing shard is absent");
    rejects([&] { (void) catalog.tensor("output_norm.weight"); },
            "an absent tensor is named as absent, not resolved to another shard's");
}

// A shard states its own place in the split: `split.no` is its 0-based ordinal, `split.count` the
// whole split's size, and the first shard's `split.tensors.count` how many tensors the split holds --
// what `gguf-split` writes into every file it produces. A shard whose numbers disagree with the name
// it was opened by was renamed, rebuilt or assembled from another split, and reading it as one model
// would mix unrelated tensors silently: every window still resolves and every tensor's bytes are
// still whole.
void split_records_are_checked_per_shard() {
    Scratch scratch;
    const auto refuse = [&](const char* what, const std::filesystem::path& path) {
        rejects<GgufError>([&] { GgufCatalog catalog(path); }, what);
    };

    // One shard, naming its own place: the ordinal it states, the split's size as it states it, and --
    // in the first shard -- how many tensors it says the whole split holds.
    const auto write_shard = [&](const std::filesystem::path& path, std::uint32_t stated_number,
                                 std::uint32_t stated_count, const Expected& tensor,
                                 std::optional<std::uint64_t> tensors = std::nullopt) {
        Writer writer(path);
        model_keys(writer, stated_count);
        writer.key("split.no", Metadata::u32(stated_number));
        if (tensors) { writer.key("split.tensors.count", Metadata::u64(*tensors)); }
        write_tensors(writer, {tensor});
        writer.write();
        return writer.path();
    };

    {
        const auto first = write_shard(scratch / "bad-no-00001-of-00002.gguf", 0, 2, kModel[0]);
        write_shard(scratch / "bad-no-00002-of-00002.gguf", 2, 2, kModel[2]);
        refuse("a shard whose split.no is not its place in the name is refused", first);
    }
    {
        const auto first = write_shard(scratch / "bad-count-00001-of-00002.gguf", 0, 2, kModel[0]);
        write_shard(scratch / "bad-count-00002-of-00002.gguf", 1, 3, kModel[2]);
        refuse("a later shard whose split.count disagrees with the name is refused", first);
    }
    {
        // A complete set that holds more tensors than the first shard says: the count is a claim about
        // the split, and one that does not match is a file that replaced another.
        const auto first = write_shard(scratch / "bad-total-00001-of-00002.gguf", 0, 2,
                                       kModel[0], std::uint64_t(3));
        write_shard(scratch / "bad-total-00002-of-00002.gguf", 1, 2, kModel[2]);
        refuse("a complete split whose split.tensors.count disagrees with its tensors is refused",
               first);
    }
    {
        // The same records on a set the directory has lost a shard of: the count is short for a reason
        // the release is not wrong about, so it is reported with the missing shard rather than refused.
        const auto first = write_shard(scratch / "short-00001-of-00003.gguf", 0, 3, kModel[0],
                                       std::uint64_t(3));
        const GgufCatalog catalog(first);
        require(catalog.split(), "a shard name still makes a split");
        require(catalog.missing_shards() == std::vector<std::uint64_t>({2, 3}),
                "the shards the directory lacks are the ones it reports");
        require(catalog.tensors().size() == 1,
                "and a tensor count that only a complete set could meet is not held against it");
    }
    {
        // The exact legacy pair written by an Unsloth final shard. It is not a general license for a
        // wrong number or count: only this observed pair is accepted.
        const auto first = write_shard(scratch / "legacy-00001-of-00002.gguf", 0, 2, kModel[0],
                                       std::uint64_t(2));
        write_shard(scratch / "legacy-00002-of-00002.gguf", 0, 1, kModel[1]);
        const GgufCatalog catalog(first);
        require(catalog.shards().size() == 2 && catalog.tensors().size() == 2,
                "the real final-shard legacy metadata still resolves as one complete split");
    }
    {
        // A shard that states its place in a form that is not a count. That is not a shard that says
        // nothing -- an absent key is -- and reading it as silence would accept a record the catalogue
        // could not compare with the name it opened the file by.
        const auto refused_key = [&](const std::filesystem::path& path, std::string_view names) {
            try {
                const GgufCatalog catalog(path);
            } catch (const GgufError& error) {
                const std::string text = error.what();
                require(text.find(std::string(names)) != std::string::npos,
                        ("expected a refusal naming " + std::string(names) + ", got: " + text)
                            .c_str());
                return;
            }
            require(false, "a record of the wrong type was read as if it had said nothing");
        };

        {
            Writer one(scratch / "wrong-no-00001-of-00002.gguf");
            model_keys(one, 2);
            one.key("split.no", Metadata::text("0"));
            write_tensors(one, {kModel[0]});
            one.write();
            Writer two(scratch / "wrong-no-00002-of-00002.gguf");
            model_keys(two, 2);
            two.key("split.no", Metadata::u32(1));
            write_tensors(two, {kModel[2]});
            two.write();
            refused_key(one.path(), "split.no");
        }
        {
            // A negative count is a count `cardinal()` cannot read either: the wire may carry it, and a
            // split of a negative size describes nothing. The shard states its own `split.count` here, so
            // the fixture's default record is not written beside it.
            Writer one(scratch / "negative-count-00001-of-00002.gguf");
            model_keys(one);
            one.key("split.no", Metadata::u32(0));
            one.key("split.count", Metadata::i32(-2));
            write_tensors(one, {kModel[0]});
            one.write();
            Writer two(scratch / "negative-count-00002-of-00002.gguf");
            model_keys(two, 2);
            two.key("split.no", Metadata::u32(1));
            write_tensors(two, {kModel[2]});
            two.write();
            refused_key(one.path(), "split.count");
        }
        {
            // The tensor count is read from the first shard's records, so a record of another type is
            // refused even where a missing shard makes its value a question nobody can answer.
            Writer one(scratch / "wrong-total-00001-of-00003.gguf");
            model_keys(one, 3);
            one.key("split.no", Metadata::u32(0));
            one.key("split.tensors.count", Metadata::text("3"));
            write_tensors(one, {kModel[0]});
            one.write();
            refused_key(one.path(), "split.tensors.count");
        }
    }
}

// A plan pads a condensed vocabulary past the rows the file holds, so the row accessor is where the
// padding becomes the caller's business: one row too far is refused, rather than reading into the
// next tensor and getting weights that look plausible.
void row_bounds() {
    Scratch scratch;
    Writer writer(scratch / "model.gguf");
    model_keys(writer);
    write_tensors(writer, {kModel[0], kModel[1]});
    writer.write();
    const GgufCatalog catalog(writer.path());

    const auto& embedding = catalog.tensor("token_embd.weight");
    require(catalog.payload_offset("token_embd.weight", embedding.bytes) ==
                catalog.payload_offset("token_embd.weight") + embedding.bytes,
            "one past a tensor's last byte is a valid offset, which is where a read ends");
    rejects([&] { (void) catalog.payload_offset("token_embd.weight", embedding.bytes + 1); },
            "an offset inside no tensor at all is refused");
    require(catalog.payload_row_offset("token_embd.weight", embedding.rows(), 68) ==
                catalog.payload_offset("token_embd.weight", embedding.bytes),
            "the row after the last is the tensor's end");
    rejects(
        [&] { (void) catalog.payload_row_offset("token_embd.weight", embedding.rows() + 1, 68); },
        "a row past the file's rows is padding, and the caller must supply it");
    rejects([&] { (void) catalog.payload_row_offset("token_embd.weight", 0, 0); },
            "a row of no width has no offset");
    rejects([&] { (void) catalog.tensor("token_embd.weightz"); }, "a name a file lacks is absent");
}

// What a file may not claim. Each case is a real corruption mode, not a random byte: the failure is
// that a read returns the wrong weights while looking like it worked.
void refusals() {
    Scratch scratch;
    const auto refuse = [&](const char* what, const std::filesystem::path& path) {
        rejects<GgufError>([&] { GgufCatalog catalog(path); }, what);
    };
    const auto one_tensor = [&](const std::filesystem::path& path, const Tensor& tensor,
                                std::uint32_t version = 3) {
        Writer writer(path, version);
        model_keys(writer);
        writer.tensor(tensor);
        writer.write();
        return writer.path();
    };
    const auto simple = [](std::string name, std::uint32_t type, std::vector<std::uint64_t> shape,
                           std::size_t bytes) {
        Tensor tensor;
        tensor.name  = std::move(name);
        tensor.type  = type;
        tensor.shape = std::move(shape);
        tensor.rows  = pattern(bytes, 11);
        return tensor;
    };

    // A `.ninfer` artifact: the same directory holds both kinds of file, and the Reader has to tell
    // them apart without mistaking one for a damaged version of the other.
    {
        const auto path = scratch / "artifact.ninfer";
        std::vector<std::byte> body;
        for (const char byte : std::string("NINFER\0\3", 8)) {
            body.push_back(std::byte(std::uint8_t(byte)));
        }
        write_bytes(path, body);
        refuse("an artifact is not GGUF", path);
    }
    {
        const auto path = scratch / "short.gguf";
        write_bytes(path, std::vector<std::byte>(3));
        refuse("a file shorter than the magic is not GGUF", path);
    }
    // v1's counts and dimensions are 32-bit, so reading them as v2/v3 widths would shift every
    // record that follows. v4 is not a GGUF anyone has written.
    for (const std::uint32_t version : {std::uint32_t(1), std::uint32_t(4)}) {
        const auto path = one_tensor(scratch / ("version" + std::to_string(version) + ".gguf"),
                                     simple("table", kI64, {5}, 40), version);
        refuse("a record layout this reader does not have is refused", path);
    }

    // A type no NInfer Op reads has no destination for its bytes, so open is where the refusal
    // belongs; a materializer would otherwise be handed a tensor it cannot place.
    refuse("a ggml id the header does not enumerate is refused",
           one_tensor(scratch / "id999.gguf", simple("table", 999, {5}, 64)));
    for (const std::uint32_t type : {kQ4_1, std::uint32_t(9), kQ8_K, kF64, std::uint32_t(34)}) {
        refuse("a ggml type NInfer stores no rows of is refused",
               one_tensor(scratch / ("type" + std::to_string(type) + ".gguf"),
                          simple("table", type, {8}, 64)));
    }

    // More dimensions than ggml has: the record would be read for two dimensions and the two left
    // over would be taken for the type and the offset.
    {
        Tensor tensor       = simple("table", kF32, {1, 1}, 4);
        tensor.rank         = 5;
        tensor.fastest      = std::vector<std::uint64_t>{1, 1, 1, 1, 1};
        refuse("a rank past GGML_MAX_DIMS is refused",
               one_tensor(scratch / "rank5.gguf", tensor));
    }

    // A row of a block matrix is whole blocks or it is not a row: a kernel would multiply part of a
    // block's scale group.
    refuse("elements that are not whole blocks are refused",
           one_tensor(scratch / "halfblock.gguf", simple("table", kQ8_0, {1, 33}, 18)));

    // A directory that names bytes the file does not hold. The converter tolerates a header-only
    // sample so a release can be inspected offline; an engine reading the same file would hand a
    // plan short reads against tensors it expects to be whole, so open is where this belongs.
    {
        Writer writer(scratch / "truncated.gguf");
        model_keys(writer);
        write_tensors(writer, {kModel[0], kModel[2]});
        const auto data = writer.write();
        // Cut the file inside the second tensor's rows. Every offset still resolves and no read is
        // out of bounds; only the file's length says the weights are not all there.
        write_bytes(writer.path(), read_bytes(writer.path(), 0, data + 4096));
        refuse("a data section shorter than the directory names is refused", writer.path());
    }

    // Two tensors over the same bytes: every read succeeds, and one of the two weights is wrong.
    {
        Writer writer(scratch / "overlap.gguf");
        model_keys(writer);
        Tensor first          = simple("a.weight", kF32, {64}, 256);
        Tensor second         = simple("b.weight", kF32, {64}, 256);
        second.data_offset    = 0; // same slot as `a.weight`, which the writer laid out first
        writer.tensor(std::move(first));
        writer.tensor(std::move(second));
        writer.write();
        refuse("tensors that overlap are refused", writer.path());
    }

    // A name twice, in one directory and across a split. Either way one copy of the weights silently
    // wins.
    {
        Writer writer(scratch / "dupe.gguf");
        model_keys(writer);
        writer.tensor(simple("table", kI64, {5}, 40));
        writer.tensor(simple("table", kI64, {5}, 40));
        writer.write();
        refuse("a tensor named twice is refused", writer.path());
    }
    {
        const auto first = scratch / "model-00001-of-00002.gguf";
        Writer one(first);
        model_keys(one, 2);
        write_tensors(one, {kModel[0]});
        one.write();
        Writer two(scratch / "model-00002-of-00002.gguf");
        model_keys(two, 2);
        write_tensors(two, {kModel[0]}); // the same tensor in two shards
        two.write();
        refuse("a tensor in two shards is refused", first);
    }

    {
        Writer writer(scratch / "dupekey.gguf");
        model_keys(writer);
        writer.key("qwen35.block_count", Metadata::u32(2));
        writer.tensor(simple("table", kI64, {5}, 40));
        writer.write();
        refuse("a key twice is refused", writer.path());
    }
    {
        Writer writer(scratch / "emptykey.gguf");
        writer.key("", Metadata::u32(1));
        writer.tensor(simple("table", kI64, {5}, 40));
        writer.write();
        refuse("a key with no name is refused", writer.path());
    }

    // An alignment that is not a power of two would begin the data section where no writer put it.
    for (const std::uint32_t alignment : {std::uint32_t(48), std::uint32_t(33)}) {
        Writer writer(scratch / ("align" + std::to_string(alignment) + ".gguf"), 3,
                      std::optional<std::uint32_t>(alignment));
        model_keys(writer);
        writer.tensor(simple("table", kI64, {5}, 40));
        writer.write();
        refuse("an alignment that is not a power of two is refused", writer.path());
    }
    // Two shards that disagree about it cannot share one payload window computation.
    {
        const auto first = scratch / "model-00001-of-00002.gguf";
        Writer one(first, 3, std::optional<std::uint32_t>(32));
        model_keys(one, 2);
        write_tensors(one, {kModel[0]});
        one.write();
        Writer two(scratch / "model-00002-of-00002.gguf", 3, std::optional<std::uint32_t>(64));
        model_keys(two, 2);
        write_tensors(two, {kModel[2]});
        two.write();
        refuse("shards that disagree about alignment are refused", first);
    }

    // gguf.h calls the counts and dimensions int64_t. A set sign bit taken for a count turns a
    // damaged header into a loop over an absurd number of records.
    {
        const auto path   = scratch / "negative.gguf";
        std::vector<std::byte> header;
        for (const char byte : std::array<char, 4>{'G', 'G', 'U', 'F'}) {
            header.push_back(std::byte(std::uint8_t(byte)));
        }
        put_u32(header, 3);
        put_u64(header, ~std::uint64_t(0)); // tensor count, with the sign bit set
        put_u64(header, 0);
        write_bytes(path, header);
        refuse("a count with its sign bit set is refused", path);
    }

    // A value type, an array length or a string length the file cannot pay for. Each is allocated or
    // looped over before the first read would fail, so the bound has to come first.
    {
        Writer writer(scratch / "badtype.gguf");
        writer.key("bad", Metadata::raw(13, {}));
        writer.tensor(simple("table", kI64, {5}, 40));
        writer.write();
        refuse("a value type gguf.h does not have is refused", writer.path());
    }
    {
        std::vector<std::byte> body;
        put_u32(body, 4); // an array of u32
        put_u64(body, std::uint64_t(1) << 40);
        Writer writer(scratch / "badarray.gguf");
        writer.key("bad", Metadata::raw(9, body));
        writer.tensor(simple("table", kI64, {5}, 40));
        writer.write();
        refuse("an array longer than the file is refused", writer.path());
    }
    {
        std::vector<std::byte> body;
        put_u64(body, std::uint64_t(1) << 40);
        Writer writer(scratch / "badstring.gguf");
        writer.key("bad", Metadata::raw(8, body));
        writer.tensor(simple("table", kI64, {5}, 40));
        writer.write();
        refuse("a string longer than the file is refused", writer.path());
    }

    // A split read from the wrong shard mixes two shards' directories, and one whose count disagrees
    // with its name was renamed or rebuilt: its tensors would be read beside unrelated ones.
    {
        Writer one(scratch / "model-00001-of-00003.gguf");
        model_keys(one, 3);
        write_tensors(one, {kModel[0]});
        one.write();
        Writer two(scratch / "model-00002-of-00003.gguf");
        model_keys(two, 3);
        write_tensors(two, {kModel[2]});
        two.write();
        refuse("a split must be opened at its first shard",
               scratch / "model-00002-of-00003.gguf");
    }
    {
        Writer writer(scratch / "model-00001-of-00003.gguf");
        model_keys(writer, 4); // the name says three shards
        writer.tensor(simple("token_embd.weight", kQ8_0, {128, 64}, 8704));
        writer.write();
        refuse("a split whose count disagrees with its name is refused", writer.path());
    }

    // A name that only looks like a shard: five digits, or it is a model called `-00001-of-00002`.
    {
        Writer writer(scratch / "model-0001-of-00002.gguf");
        model_keys(writer);
        writer.tensor(simple("table", kI64, {5}, 40));
        writer.write();
        const GgufCatalog catalog(writer.path());
        require(!catalog.split(), "a four-digit index is part of a model's name");
        require(catalog.shards().size() == 1, "a name that only looks like a shard is one file");
    }
}

} // namespace

int main() {
    try {
        type_table();
        single_file();
        metadata_ladder();
        raised_alignment();
        split_shards();
        missing_shard();
        row_bounds();
        split_records_are_checked_per_shard();
        refusals();
        std::cout << "gguf catalog checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
