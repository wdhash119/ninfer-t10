// The Reader side of reading a GGUF directly: the payload windows a catalogue computed become the
// objects, segment maps, geometry and identity that every consumer of a `.ninfer` artifact already
// expects, and it costs the release neither a copied byte nor a rewritten one.
//
// The catalogue checks established where the bytes are. These check that the Reader agrees with the
// catalogue, because the Reader is where a window becomes a read. Two assumptions a `.ninfer` file
// earns and a GGUF does not are load-bearing here, so each is pinned against the file itself rather
// than against the code that made it:
//
//   * A GGUF file has no per-file payload header of its own, so a payload offset inside a shard's
//     window is that shard's own byte offset, and a split's total length is the sum of its shards'
//     lengths with nothing added between them.
//   * A GGUF leaves each weight at the offset its release gave it, aligned only to the file's
//     `general.alignment` (32 unless raised), while a `.ninfer` writer starts every object at 256.
//     An object must validate against the alignment its container keeps, and still be materialized
//     into the placement a kernel expects.
//
// Everything a GGUF cannot state — components, config, bindings, uses, resources — is the model
// loader's plan, and no check here asks the Reader to invent it.
//
// Links ninfer_artifact only.

#include "artifact/fixture.h"
#include "artifact/gguf_fixture.h"
#include "artifact/layouts.h"
#include "artifact/reader.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test::artifact_fixture;
using namespace ninfer::test::artifact_gguf;

// The fixture model as one file, which is what a release that was never split leaves.
std::filesystem::path write_model(const Scratch& scratch, std::string_view name,
                                  std::map<std::string, std::vector<std::byte>>& bodies,
                                  const std::vector<Expected>& model = kModel,
                                  std::uint32_t alignment = 0) {
    Writer writer(scratch / name, 3,
                  alignment ? std::optional<std::uint32_t>{alignment} : std::nullopt);
    model_keys(writer);
    for (auto& [tensor, body] : write_tensors(writer, model)) {
        bodies.emplace(std::move(tensor), std::move(body));
    }
    writer.write();
    return writer.path();
}

// The same model as a llama.cpp split: whole metadata in every shard, the tensors divided among
// them, each shard's offsets relative to its own data section.
std::filesystem::path write_split(const Scratch& scratch,
                                  std::map<std::string, std::vector<std::byte>>& bodies) {
    const auto first = scratch / "model-00001-of-00003.gguf";
    Writer one(first);
    model_keys(one, 3);
    for (auto& [tensor, body] : write_tensors(one, {kModel[0]})) {
        bodies.emplace(std::move(tensor), std::move(body));
    }
    one.write();

    Writer two(scratch / "model-00002-of-00003.gguf");
    model_keys(two, 3);
    for (auto& [tensor, body] : write_tensors(two, {kModel[2], kModel[3]})) {
        bodies.emplace(std::move(tensor), std::move(body));
    }
    two.write();

    Writer three(scratch / "model-00003-of-00003.gguf");
    model_keys(three, 3);
    for (auto& [tensor, body] : write_tensors(three, {kModel[1], kModel[7]})) {
        bodies.emplace(std::move(tensor), std::move(body));
    }
    three.write();
    return first;
}

std::vector<std::byte> bytes_of(const std::vector<std::byte>& body, std::uint64_t offset,
                                std::uint64_t length) {
    return {body.begin() + std::ptrdiff_t(offset), body.begin() + std::ptrdiff_t(offset + length)};
}

std::size_t count_files(const Scratch& scratch) {
    return std::size_t(std::distance(std::filesystem::directory_iterator(scratch.directory),
                                     std::filesystem::directory_iterator{}));
}

template <class Body>
void refuses(std::string_view because_of, Body&& body) {
    try {
        body();
    } catch (const ArtifactError& error) {
        const std::string text = error.what();
        require(text.find(std::string(because_of)) != std::string::npos,
                ("expected a refusal naming " + std::string(because_of) + ", got: " + text)
                    .c_str());
        return;
    }
    require(false, "a refusal was expected, and the read succeeded");
}

// A GGUF becomes an entry the way an artifact is: object ids, formats, layouts and shapes that a
// consumer already knows how to read, over the bytes the release already holds.
void objects_are_the_tensors() {
    Scratch scratch;
    std::map<std::string, std::vector<std::byte>> bodies;
    const auto path = write_model(scratch, "model.gguf", bodies);

    const Reader reader(path);
    require(reader.gguf() != nullptr, "a GGUF entry reports the catalogue it opened");
    require(reader.gguf()->architecture() == "qwen35",
            "the metadata a plan needs is readable from the entry");
    require(reader.gguf()->holds("table"), "and it still reports the tensors that are not objects");

    // The objects an entry can hold are the tensors whose bytes an Op can address: one with an object
    // format, and a block tensor whose columns are whole blocks. Two of the fixture's nine fail one
    // of those, and the Reader must leave both out rather than build an object that cannot be read.
    std::size_t storable = 0;
    for (const auto& entry : kModel) {
        const auto type = GgmlType(entry.type);
        if (!ggml_object_naming(type)) { continue; }
        const auto block = ggml_block_shape(type);
        if (block && entry.shape.back() % block->elements) { continue; }
        ++storable;
    }
    require(storable + 2 == kModel.size(),
            "the fixture keeps one unplaceable type and one tensor whose blocks straddle its rows");
    // An I64 table is a tensor no Op can place. It stays in the catalogue, where a plan can name it
    // and say why it is absent, rather than becoming an object that would materialize into nothing.
    require(reader.directory().objects.size() == storable,
            "every tensor with an object format becomes one, and only those");

    std::uint64_t previous_end = 0;
    for (const auto& stored : reader.directory().objects) {
        const auto& object = std::get<TensorObject>(stored);
        const Expected* want = expected_for(object.id);
        require(want != nullptr, "an object is named for a tensor the file holds");

        // The format and layout are the bytes' own, spelled in the artifact's vocabulary, so an Op
        // that reads `gguf_q4_k` rows reads these without ever learning where they came from.
        const auto naming = ggml_object_naming(GgmlType(want->type));
        require(object.format == std::string(naming->format), "the format is the one the rows are in");
        require(object.layout == std::string(naming->layout), "the layout moves no byte");
        require(object.bytes == want->bytes, "an object is a whole tensor, not a slice of one");

        const auto handle = reader.find(object.id);
        if (naming->layout == "gguf_blocks_v1") {
            // A block layout describes a matrix. A GGUF stack of them -- an expert bank -- is
            // addressed by its flattened rows, matrix-major, which is the order the file holds them.
            require(object.shape == Shape{want->rows, want->shape.back()},
                    "a block tensor becomes the matrix its rows already are");
            const auto& geometry = reader.geometry(handle);
            require(geometry.bytes == want->bytes, "geometry accounts for every row");
            require(geometry.elements == want->rows * want->shape.back(),
                    "and it counts the tensor's own elements");
            // The object sits in its file at the file's alignment; the storage it is materialized
            // into is still NInfer's, aligned as an artifact aligns it. Loosening one must not
            // loosen the other.
            require(geometry.alignment == kObjectAlignment,
                    "a looser stored offset does not loosen a materialized placement");
        } else {
            require(object.shape == Shape(want->shape.begin(), want->shape.end()),
                    "a word or integer tensor keeps the rank its file states");
        }

        // Ascending by offset and disjoint, as a writer leaves the objects it lays out; a consumer
        // that walks objects by offset therefore sees this directory in the shape it already handles.
        require(object.offset >= previous_end, "objects ascend by offset and never overlap");
        previous_end = object.offset + object.bytes;

        require(reader.read_object(handle) == bodies.at(object.id),
                "an object reads as the bytes the release holds, converted by nothing");
        reader.validate_object(handle);
    }

    // The read a materializer issues for one resident slice of a large weight: a row at its own
    // offset, not the object re-read from its start.
    const auto handle = reader.find("token_embd.weight");
    const Expected* token = expected_for("token_embd.weight");
    for (const std::uint64_t row : {std::uint64_t{0}, token->rows / 2, token->rows - 1}) {
        std::vector<std::byte> slice(std::size_t(token->row_bytes));
        reader.read_object_range(handle, row * token->row_bytes, slice);
        require(slice == bytes_of(bodies.at("token_embd.weight"), row * token->row_bytes,
                                  token->row_bytes),
                "a row reads whole, at its own offset, row after row");
    }
    refuses("read range exceeds logical object length", [&] {
        std::vector<std::byte> slice(1);
        reader.read_object_range(handle, token->bytes, slice);
    });

    // A GGUF carries no checksums and no pre-packed views, and says so instead of failing or
    // inventing either.
    require(reader.verify_all() == 0, "a GGUF carries no checksums to verify");
    require(!reader.find_derived_view(handle, "sm90").has_value(),
            "a GGUF carries no derived views");

    // A K-quant block spans 256 elements, so a 64-column matrix has blocks that straddle four of its
    // rows: the file holds whole blocks, and no row geometry can say which row each block's bytes
    // belong to. Padding such a tensor is the converter's job, so the Reader leaves it in the
    // catalogue, where a plan can name it and say why it is not a weight.
    require(reader.gguf()->holds("blk.0.attn_kv.weight"),
            "a tensor whose blocks straddle its rows is still in the file");
    refuses("missing object blk.0.attn_kv.weight",
            [&] { (void)reader.find("blk.0.attn_kv.weight"); });
}

// The invariant every other read leans on: for a single-file GGUF, a payload offset *is* the file's
// own byte offset, because a GGUF file has no payload header of its own to step over.
void payload_offsets_are_file_offsets() {
    Scratch scratch;
    std::map<std::string, std::vector<std::byte>> bodies;
    const auto path = write_model(scratch, "model.gguf", bodies);

    const Reader reader(path);
    require(reader.directory().files.size() == 1, "one file is one payload file");
    require(reader.file_bytes() == file_bytes(path),
            "a GGUF's bytes are its own bytes, with no artifact header implied");
    require(reader.directory().payload_bytes == file_bytes(path),
            "and its whole payload window is that file");

    for (const auto& stored : reader.directory().objects) {
        const auto& object = std::get<TensorObject>(stored);
        const auto parts = reader.segments(object.offset, object.bytes);
        require(parts.size() == 1, "one tensor lies in one contiguous range of one file");
        require(parts[0].file_index == 0, "which is the entry");
        require(parts[0].bytes == object.bytes, "the whole object, unsplit");
        require(parts[0].file_offset == object.offset,
                "a payload offset is the file's own byte offset, with nothing added");
        require(reader.read_range(object.offset, object.bytes) ==
                    read_bytes(path, object.offset, object.bytes),
                "the bytes the Reader returns are the file's bytes at that offset");
    }

    // A release that raised its alignment moves every tensor with it. The Reader follows the file
    // rather than assuming where a data section starts.
    std::map<std::string, std::vector<std::byte>> raised;
    const auto wide = write_model(scratch, "wide.gguf", raised, kModel, 4096);
    const Reader reader2(wide);
    require(reader2.gguf()->alignment() == 4096, "a raised alignment is the file's, not a default");
    for (const auto& stored : reader2.directory().objects) {
        const auto& object = std::get<TensorObject>(stored);
        require(reader2.read_object(reader2.find(object.id)) == raised.at(object.id),
                "and every object still reads whole where the file moved it");
    }
}

// A split is one model in several files, and each tensor's offset is relative to its own shard's
// data section. Resolving a read therefore needs the window the catalogue computed; getting it wrong
// by one shard's length reads plausible bytes from the wrong file.
void a_split_resolves_to_its_shard() {
    Scratch scratch;
    std::map<std::string, std::vector<std::byte>> bodies;
    const auto first = write_split(scratch, bodies);

    const Reader reader(first);
    const auto& files = reader.directory().files;
    require(files.size() == 3, "a split is three payload files");

    std::uint64_t shards_bytes = 0;
    for (const auto& record : files) {
        shards_bytes += file_bytes(scratch / *record.path);
    }
    // The length a Reader reports is what a residency planner sizes its reads against. A `.ninfer`
    // continuation part contributes a header of its own; a GGUF shard contributes exactly its bytes.
    require(reader.file_bytes() == shards_bytes,
            "a split's bytes are its shards' bytes, with no headers counted between them");
    require(reader.directory().payload_bytes == shards_bytes,
            "and one payload window spans all three, adjacently");

    // Where the fixture put each tensor, so a resolution to the entry file instead of the shard that
    // holds it could not pass by accident.
    const std::map<std::string, std::size_t> in_shard = {
        {"token_embd.weight", 0}, {"blk.0.attn_q.weight", 1},
        {"blk.0.ffn_gate.weight", 1}, {"output_norm.weight", 2},
    };
    require(in_shard.size() == reader.directory().objects.size(),
            "every object of the split is accounted for by shard");

    for (const auto& stored : reader.directory().objects) {
        const auto& object = std::get<TensorObject>(stored);
        const auto parts = reader.segments(object.offset, object.bytes);
        require(parts.size() == 1, "a tensor lies wholly inside one shard");
        require(parts[0].file_index == in_shard.at(object.id),
                "and in the shard that holds it, not the one the entry was opened from");
        const auto shard_path = scratch / *files[parts[0].file_index].path;
        require(parts[0].file_offset + parts[0].bytes <= file_bytes(shard_path),
                "the range lies inside that shard's own length");
        // Two independent routes to the same bytes: the Reader's, and a positional read of the shard
        // at the segment's offset. They must agree, and both must be what was written.
        require(reader.read_object(reader.find(object.id)) ==
                    read_bytes(shard_path, parts[0].file_offset, object.bytes),
                "the shard's bytes at the segment's offset are the tensor");
        require(reader.read_object(reader.find(object.id)) == bodies.at(object.id),
                "which are the bytes the release was written with");
    }

    // A row of a tensor in the last shard, read without crossing into a neighbouring window.
    const auto norm = reader.find("output_norm.weight");
    std::vector<std::byte> slice(64);
    reader.read_object_range(norm, 0, slice);
    require(slice == bytes_of(bodies.at("output_norm.weight"), 0, 64),
            "a shard's first tensor reads from its own data section, not the model's");
}

// What a GGUF must not be allowed to become.
void refusals() {
    Scratch scratch;
    std::map<std::string, std::vector<std::byte>> bodies;
    const auto path = write_model(scratch, "model.gguf", bodies);

    // Choosing the container by magic must not swallow what is neither GGUF nor a supported
    // artifact: the messages those users get have to stay the messages they got. A file too short to
    // hold a header is refused for its length, and one long enough is refused for its magic -- both
    // checks now sit behind the peek that looks for "GGUF".
    std::vector<std::byte> notes;
    for (const char note : std::string_view("this is not a model, and it is far too small one")) {
        notes.push_back(std::byte(std::uint8_t(note)));
    }
    write_bytes(scratch / "tiny.txt", {notes.begin(), notes.begin() + 19});
    refuses("file is smaller than an artifact header",
            [&] { (void)Reader(scratch / "tiny.txt"); });

    write_bytes(scratch / "notes.txt", notes);
    refuses("expected NInfer v3/v4 entry magic",
            [&] { (void)Reader(scratch / "notes.txt"); });

    std::vector<std::byte> legacy;
    for (const char magic : std::string_view("NINFER")) {
        legacy.push_back(std::byte(std::uint8_t(magic)));
    }
    legacy.push_back(std::byte{0});
    legacy.push_back(std::byte{2}); // the v2 magic, `NINFER\0\2`
    legacy.resize(64, std::byte{0});
    write_bytes(scratch / "v2.ninfer", legacy);
    refuses("v2 artifact is not supported", [&] { (void)Reader(scratch / "v2.ninfer"); });

    refuses("No such file or directory", [&] { (void)Reader(scratch / "absent.gguf"); });

    // A GGUF the container refuses stays a container refusal. Reporting "expected NInfer v3/v4 entry
    // magic" for a truncated weight file would send a user to the converter for a file that needs no
    // conversion.
    const auto whole = read_bytes(path, 0, file_bytes(path));
    write_bytes(scratch / "short.gguf", {whole.begin(), whole.begin() + 512});
    try {
        (void)Reader(scratch / "short.gguf");
        require(false, "a file whose tensors run past its end is refused");
    } catch (const ArtifactError& error) {
        const std::string text = error.what();
        require(text.find("expected NInfer") == std::string::npos,
                "a GGUF refusal names the GGUF, not the artifact magic it was never expected to carry");
    }

    // An overlay is a NInfer artifact layer. Nothing in this tree writes one against a GGUF's tensor
    // names, so a request that asks for one is refused rather than quietly dropped.
    const std::vector<std::filesystem::path> overlays{path};
    refuses("does not take overlays", [&] { (void)Reader(path, overlays); });

    const Reader reader(path);
    refuses("missing object", [&] { (void)reader.find("blk.0.attn_q.bias"); });
    refuses("missing object table", [&] { (void)reader.find("table"); });
}

// A model keys a loaded instance by `artifact_id()`. A `.ninfer` writer stamps one; a GGUF has no
// such field, so the Reader derives it from what the model holds -- which means a rename, the thing
// a release directory does most often, must not change it.
void identity_comes_from_the_model() {
    Scratch scratch;
    std::map<std::string, std::vector<std::byte>> bodies;
    const auto path = write_model(scratch, "model.gguf", bodies);

    const Reader here(path);
    require(std::any_of(here.artifact_id().begin(), here.artifact_id().end(),
                        [](std::byte byte) { return byte != std::byte{0}; }),
            "a derived identity is never the all-zero id an unset one would look like");

    std::filesystem::copy_file(path, scratch / "renamed.gguf");
    const Reader renamed(scratch / "renamed.gguf");
    require(here.artifact_id() == renamed.artifact_id(),
            "the same model keeps its identity across a rename");

    std::map<std::string, std::vector<std::byte>> fewer;
    const auto smaller = write_model(scratch, "half.gguf", fewer, {kModel[0], kModel[1], kModel[2]});
    const Reader other(smaller);
    require(here.artifact_id() != other.artifact_id(), "two different models get different ids");

    // A split opened at its first shard is the whole model, so it carries one identity; and opening
    // the same split twice gives the same one, which is what makes a plan's cache keys stable.
    std::map<std::string, std::vector<std::byte>> split_bodies;
    const auto first = write_split(scratch, split_bodies);
    const Reader split(first);
    const Reader again(first);
    require(split.artifact_id() == again.artifact_id(), "a split's identity is stable across opens");
    require(split.artifact_id() != here.artifact_id(),
            "and is not the same model's, even with the same tensors in another layout");
}

// The promise a direct load exists for: the release is read where it lies. Every read the Reader
// offers runs against every shard, and the files are left as they were found -- no converted copy,
// no sidecar, no patched header.
void a_release_is_read_not_rewritten() {
    Scratch scratch;
    std::map<std::string, std::vector<std::byte>> bodies;
    const auto first = write_split(scratch, bodies);

    std::vector<std::pair<std::filesystem::path, std::vector<std::byte>>> before;
    for (const auto& entry : std::filesystem::directory_iterator(scratch.directory)) {
        before.emplace_back(entry.path(),
                            read_bytes(entry.path(), 0, file_bytes(entry.path())));
    }
    const std::size_t files_before = count_files(scratch);
    require(files_before == 3, "three shards went in");

    {
        const Reader reader(first);
        const auto& files = reader.directory().files;
        for (const auto& stored : reader.directory().objects) {
            const auto& object = std::get<TensorObject>(stored);
            const auto handle = reader.find(object.id);
            (void)reader.read_object(handle);
            (void)reader.read_range(object.offset, object.bytes);
            // The range a residency path would issue straight against the file it maps to.
            for (const auto& part : reader.segments(object.offset, object.bytes)) {
                std::vector<std::byte> slice(std::size_t(part.bytes));
                reader.read_into(object.offset, slice);
                require(slice == read_bytes(scratch / *files[part.file_index].path, part.file_offset,
                                            part.bytes),
                        "a segment read returns the shard's own bytes at the mapped offset");
            }
        }
        require(reader.gguf()->tensors().size() == 5, "the whole split's directory was read");
    }

    std::vector<std::pair<std::filesystem::path, std::vector<std::byte>>> after;
    for (const auto& entry : std::filesystem::directory_iterator(scratch.directory)) {
        after.emplace_back(entry.path(), read_bytes(entry.path(), 0, file_bytes(entry.path())));
    }
    require(after == before, "every shard is byte for byte what was written to it");
    require(count_files(scratch) == files_before, "and a direct read leaves no file behind");
}

// A resource's path is absolute from the moment the entry adopts it.
//
// The Reader opens a record's path relative to the entry's own directory, which is where a later GGUF
// shard sits. A checkpoint directory is not there: `--gguf-hf-dir` may name any directory, and a path
// relative to the process would be read once when the checksum is taken and then resolved from
// somewhere else on the first lazy read -- two answers to which file the resource is, one of them a
// different tokenizer. So the record the Reader keeps is absolute, and the file the entry measured and
// the file a read opens are the same one by construction. The relative path here is the shape a caller
// passes; the process's own directory is never changed, which is what keeps this check parallel-safe.
void a_resource_is_named_by_an_absolute_path() {
    Scratch scratch;
    std::map<std::string, std::vector<std::byte>> bodies;
    const auto release = write_model(scratch, "model.gguf", bodies);
    // The checkpoint is not beside the release, which is the arrangement a direct load exists for.
    const auto checkpoint = scratch / "checkpoint";
    std::filesystem::create_directories(checkpoint);
    const auto file = checkpoint / "tokenizer.json";
    const std::vector<std::byte> bytes = pattern(96, 11);
    write_bytes(file, bytes);

    Reader reader(release);
    artifact::Directory semantics;
    semantics.components.emplace("text", Component{.config = Json::object(),
                                                    .target = std::string("text")});
    reader.adopt_plan(LoadPlan{std::move(semantics), {}});

    // A path relative to the process, as a caller's own option may be. `proximate` computes the spelling
    // that resolves back to this file from here, so the file exists either way and only the record's
    // form is under test.
    const auto relative = std::filesystem::proximate(file);
    require(!relative.is_absolute(), "the fixture passes a relative path");
    const std::array<Reader::ResourceFile, 1> resources{Reader::ResourceFile{
        .component = "text", .role = "tokenizer.json", .path = relative}};
    reader.adopt_resources(resources);

    const auto& record = reader.directory().files.back();
    require(record.path.has_value() && std::filesystem::path(*record.path).is_absolute(),
            "the entry records an absolute path, so a lazy open resolves to the file it measured");
    require(std::filesystem::equivalent(std::filesystem::path(*record.path), file),
            "and it is the file the checksum was taken from, however the caller spelled it");

    const auto handle       = reader.find("resource/text/tokenizer.json");
    const auto& object      = std::get<ResourceObject>(reader.directory().object(handle));
    const auto read_back    = reader.read_object(handle);
    require(read_back == bytes, "a resource reads back as the file's own bytes");
    require(reader.verify_object(handle), "and the checksum the entry holds verifies through it");
    const auto ranges = reader.segments(object_offset(object), object_bytes(object));
    require(ranges.size() == 1 && ranges.front().file_index == reader.directory().files.size() - 1,
            "the resource is one range of the file it names");

    // A path that names no file is refused with the file named: a tokenizer that is silently absent is
    // a model that starts and cannot read its own prompts.
    Reader another(release);
    artifact::Directory other;
    other.components.emplace("text", Component{.config = Json::object(),
                                               .target = std::string("text")});
    another.adopt_plan(LoadPlan{std::move(other), {}});
    const std::array<Reader::ResourceFile, 1> absent{
        Reader::ResourceFile{.component = "text",
                             .role = "tokenizer.json",
                             .path = std::filesystem::path("no-such-checkpoint/tokenizer.json")}};
    refuses("is not there to be read", [&] { another.adopt_resources(absent); });

    Reader batch(release);
    artifact::Directory batch_semantics;
    batch_semantics.components.emplace("text", Component{.config = Json::object()});
    batch.adopt_plan(LoadPlan{std::move(batch_semantics), {}});
    const auto objects_before = batch.directory().objects.size();
    const auto files_before = batch.directory().files.size();
    const auto bytes_before = batch.file_bytes();
    const std::array<Reader::ResourceFile, 2> partial{
        Reader::ResourceFile{.component = "text", .role = "tokenizer.json", .path = file},
        Reader::ResourceFile{.component = "text", .role = "generation_config.json",
                             .path = scratch / "missing-generation.json"}};
    refuses("is not there to be read", [&] { batch.adopt_resources(partial); });
    require(batch.directory().objects.size() == objects_before &&
                batch.directory().files.size() == files_before && batch.file_bytes() == bytes_before &&
                !batch.directory().object_index.contains("resource/text/tokenizer.json"),
            "a missing later file leaves no half-adopted frontend or file accounting");
}

void a_second_entry_joins_with_shifted_handles() {
    Scratch scratch;
    std::map<std::string, std::vector<std::byte>> bodies;
    const auto release = write_model(scratch, "first.gguf", bodies, {kModel[0]});
    Reader first(release);
    artifact::Directory text;
    text.components.emplace("text", Component{.config = Json::object()});
    first.adopt_plan(LoadPlan{std::move(text), {}});
    Reader second(write_model(scratch, "second.gguf", bodies, {kModel[1]}));
    artifact::Directory mtp;
    mtp.components.emplace("mtp", Component{.config = Json::object()});
    second.adopt_plan(LoadPlan{std::move(mtp), {}});
    const std::vector<Reader::ResourceBytes> resources{{"mtp", "tokenizer.json", {
        std::byte{'{'}, std::byte{'}'}}}};
    second.adopt_resource_bytes(resources);

    const auto first_objects = first.directory().objects.size();
    const auto second_objects = second.directory().objects.size();
    const auto first_bytes = first.file_bytes();
    const auto second_bytes = second.file_bytes();
    const auto second_tensor = second.find("output_norm.weight");
    const auto expected = second.read_object(second_tensor);
    const auto combined = second.artifact_id();
    first.adopt_entry(second);

    require(first.directory().objects.size() == first_objects + second_objects,
            "the second entry's objects join once");
    require(first.file_bytes() == first_bytes + second_bytes,
            "file lengths, not in-memory resources, make up the merged total");
    require(first.artifact_id() != combined, "the merged identity includes both entries");
    require(first.read_object(ObjectHandle{second_tensor.index + first_objects}) == expected,
            "the shifted tensor handle reads the second entry's original bytes");
    const auto resource = first.find("resource/mtp/tokenizer.json");
    require(first.in_memory(resource) && first.read_object(resource) == resources[0].bytes,
            "the shifted in-memory resource handle reads its own bytes");
    require(first.directory().files.front().path &&
                !std::filesystem::path(*first.directory().files.front().path).is_absolute(),
            "the first entry keeps its own relative shard name");
    for (std::size_t index = 1; index < first.directory().files.size(); ++index) {
        const auto& record = first.directory().files[index];
        require(record.path && std::filesystem::path(*record.path).is_absolute(),
                "a merged file record never depends on the first entry's directory");
    }
}

void a_ninfer_first_file_survives_adoption() {
    Scratch scratch;
    std::map<std::string, std::vector<std::byte>> bodies;
    Reader first(write_model(scratch, "base.gguf", bodies, {kModel[0]}));
    Fixture fixture;
    fixture.write();
    Reader second(fixture.entry);
    const auto asset = second.find("asset");
    const auto divisors = second.find("divisors");
    const auto expected_asset = second.read_object(asset);
    const auto expected_divisors = second.read_object(divisors);
    const auto base_objects = first.directory().objects.size();
    first.adopt_entry(second);
    require(first.read_object(ObjectHandle{base_objects + asset.index}) == expected_asset &&
                first.read_object(ObjectHandle{base_objects + divisors.index}) == expected_divisors,
            "the adopted v3 first file and its continuation part retain their payload headers and bytes");
    for (std::size_t index = 1; index < first.directory().files.size(); ++index) {
        const auto& record = first.directory().files[index];
        require(record.path && std::filesystem::path(*record.path).is_absolute(),
                "a null first-file path becomes the source artifact's absolute path, not the destination's");
    }
}

// Metadata can supply a frontend without a checkpoint file: the Reader owns the bytes, gives them the
// same resource id and checksum as a file-backed resource, and does not invent a payload file for them.
void resource_bytes_stay_in_the_entry() {
    Scratch scratch;
    std::map<std::string, std::vector<std::byte>> bodies;
    const auto release = write_model(scratch, "model.gguf", bodies);
    Reader reader(release);
    artifact::Directory semantics;
    semantics.components.emplace("text", Component{.config = Json::object(),
                                                    .target = std::string("text")});
    reader.adopt_plan(LoadPlan{std::move(semantics), {}});

    const auto file_count = reader.directory().files.size();
    const auto byte_count = reader.file_bytes();
    std::vector<Reader::ResourceBytes> resources(2);
    resources[0].component = resources[1].component = "text";
    resources[0].role = "tokenizer.json";
    resources[1].role = "generation_config.json";
    for (const char symbol : std::string_view("{}") ) {
        resources[0].bytes.push_back(std::byte(std::uint8_t(symbol)));
        resources[1].bytes.push_back(std::byte(std::uint8_t(symbol)));
    }
    reader.adopt_resource_bytes(resources);

    require(reader.directory().files.size() == file_count && reader.file_bytes() == byte_count,
            "an in-memory resource is not a file of the load");
    const auto handle = reader.find("resource/text/tokenizer.json");
    require(reader.in_memory(handle) && !reader.derived(handle),
            "the object is owned, not a derived weight");
    require(reader.read_object(handle) == resources[0].bytes && reader.verify_object(handle),
            "the resource reads and verifies like a file-backed one");
    std::vector<std::byte> suffix(1);
    reader.read_object_range(handle, 1, suffix);
    require(suffix == std::vector<std::byte>{resources[0].bytes[1]},
            "a resource range is a range of the adopted bytes");

    const auto objects = reader.directory().objects.size();
    refuses("already holds an object", [&] { reader.adopt_resource_bytes(resources); });
    require(reader.directory().objects.size() == objects,
            "a rejected duplicate batch leaves the entry untouched");

    Reader fresh(release);
    artifact::Directory other;
    other.components.emplace("text", Component{.config = Json::object(),
                                               .target = std::string("text")});
    fresh.adopt_plan(LoadPlan{std::move(other), {}});
    const auto before = fresh.directory().objects.size();
    resources[1].role = resources[0].role;
    refuses("names it twice", [&] { fresh.adopt_resource_bytes(resources); });
    require(fresh.directory().objects.size() == before,
            "a duplicate role inside one batch cannot adopt its first resource");
}

} // namespace

int main() {
    try {
        objects_are_the_tensors();
        payload_offsets_are_file_offsets();
        a_split_resolves_to_its_shard();
        refusals();
        identity_comes_from_the_model();
        a_release_is_read_not_rewritten();
        a_resource_is_named_by_an_absolute_path();
        a_second_entry_joins_with_shifted_handles();
        a_ninfer_first_file_survives_adoption();
        resource_bytes_stay_in_the_entry();
        std::cout << "gguf reader checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
