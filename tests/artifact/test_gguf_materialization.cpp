// The last link a direct GGUF load has to survive: `Binder -> Materializer -> WeightView`.
//
// A computed weight (one whose bytes the entry derives from another object's) and a cached weight (the
// same bytes, read back from a sidecar file) both lack something every other weight has -- a range in a
// file of the release that a segment describes. So the materializer routes them the way it routes a
// compressed object: through `Reader::read_object_range`, into device or pinned staging. That is a small
// branch with a large blast radius: get it wrong and the model reads a weight that has the right shape,
// the right length, and someone else's values, which no shape check questions.
//
// These checks therefore compare bytes rather than counts, in three arrangements: computed at open, held
// in memory, uploaded to a device; the same weight pinned in host memory; and served from a sidecar,
// where it is a weight in a file again and travels the positional path. All three must produce the bytes
// the transform states -- and the release's own weights alongside them must be unaffected, because the
// same code decides both.
#include "artifact/binder.h"
#include "artifact/derived.h"
#include "artifact/fixture.h"
#include "artifact/gguf_fixture.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test;
using namespace ninfer::test::artifact_fixture;
using namespace ninfer::test::artifact_gguf;

// The type ids come from the fixture, which spells them the way `gguf.h: enum gguf_type` numbers them:
// F32 is what a release stores its norms as, and Q8_0 is the smallest block type whose block (32
// elements) is a whole row here, so the matrix beside the norm becomes an object the ordinary path reads.
// A block type whose block straddles the row is not an object at all -- which is exactly what happened
// when this fixture was written with the wrong id, and the entry refused the tensor instead of lying.
constexpr std::uint64_t kNormWords = 8;
constexpr std::uint64_t kMatrixRows = 8, kMatrixColumns = 32;
constexpr std::uint64_t kQ8BlockBytes = 34; // 32 quants and one F16 scale, per the catalogue's Q8_0 block

// A run of the matrix's rows, which is the shape a routed expert is: not an object of its own, but one
// contiguous selection of a bank. Two rows in from a bank of eight, three rows long -- long enough that
// a selection based on the wrong row is a different set of bytes, and short enough that the whole object
// around it is still placed once.
constexpr std::uint64_t kRunRow = 2, kRunRows = 3;

// A control the release stored in half precision, which is the one decode in the artifact layer written
// by hand -- including the subnormal case, where a half's mantissa has to be renormalised before its
// exponent can be biased. The six words below are chosen so each value is exact in BF16 as well, so the
// expectation is a bit pattern and not a second rounding: 1, -2, 0.5, the smallest subnormal half
// (2^-24), +0 and -0. The zero pair is not filler -- a decode that computed through subtraction would
// erase the sign of -0, and a decode that only handled normals would turn 2^-24 into zero.
constexpr std::uint32_t kControlWords = 6;
constexpr std::uint16_t kControlHalves[kControlWords] = {0x3c00u, 0xc000u, 0x3800u, 0x0001u, 0x0000u,
                                                         0x8000u};
constexpr std::uint16_t kControlBf16[kControlWords]   = {0x3f80u, 0xc000u, 0x3f00u, 0x3380u, 0x0000u,
                                                        0x8000u};

// The same rounding `torch.Tensor.to(torch.bfloat16)` performs, restated here on purpose: the expectation
// has to come from the rule and not from the code under test, or a transform that rounds differently
// would be checked against itself.
float as_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u); // round to nearest, ties to even
    const std::uint32_t kept = bits & 0xffff0000u;
    float rounded            = 0.0f;
    std::memcpy(&rounded, &kept, sizeof(rounded));
    return rounded;
}

// The values the model reads for the fixture's norm: `w`, not the `1 + w` the file holds.
std::vector<float> expected_norm() {
    std::vector<float> out;
    out.reserve(kNormWords);
    for (std::uint64_t word = 0; word < kNormWords; ++word) {
        out.push_back(as_bf16(float(word) / 8.0f));
    }
    return out;
}

// A release with the two weights this test needs: the F32 norm a transform centres, and a Q8_0 matrix the
// release already stores in the form the Engine reads -- the pair every materialization has to tell apart.
std::filesystem::path write_release(const Scratch& scratch, std::string_view name) {
    Writer writer(scratch / name, 3);
    writer.key("general.architecture", Metadata::text("materialize me"));
    writer.key("general.name", Metadata::text("fixture"));

    std::vector<std::byte> words(kNormWords * 4);
    for (std::uint64_t word = 0; word < kNormWords; ++word) {
        const float stored = 1.0f + float(word) / 8.0f;
        std::memcpy(words.data() + std::ptrdiff_t(word * 4), &stored, sizeof(stored));
    }
    // One Q8_0 block per row: 32 quantised bytes and an F16 scale. The values do not matter here -- this
    // weight is only ever read back as the bytes the file holds -- but a block has to be a whole block,
    // or the tensor is not an object at all.
    std::vector<std::byte> matrix(kMatrixRows * kQ8BlockBytes);
    for (std::size_t byte = 0; byte < matrix.size(); ++byte) {
        matrix[byte] = std::byte(std::uint8_t(byte * 7U + 3U));
    }

    writer.tensor(ninfer::test::artifact_gguf::Tensor{
        .name = "norm.weight", .type = kF32, .shape = Dims{kNormWords}, .rows = std::move(words)});
    writer.tensor(ninfer::test::artifact_gguf::Tensor{
        .name  = "matrix.weight",
        .type  = kQ8_0,
        .shape = Dims{kMatrixRows, kMatrixColumns},
        .rows  = std::move(matrix),
    });
    // Hand-written half patterns rather than a generated fill: what is under test is the decode of a
    // particular bit pattern, and producing the halves from floats with a helper would be the code under
    // test written twice. F16 is 1 in the ggml type table, one two-byte word per element.
    std::vector<std::byte> control(kControlWords * 2);
    for (std::size_t word = 0; word < kControlWords; ++word) {
        control[word * 2]     = std::byte(kControlHalves[word] & 0xffu);
        control[word * 2 + 1] = std::byte(kControlHalves[word] >> 8);
    }
    writer.tensor(ninfer::test::artifact_gguf::Tensor{
        .name  = "control.weight",
        .type  = 1,
        .shape = Dims{kControlWords},
        .rows  = std::move(control),
    });
    writer.write();
    return writer.path();
}

// The semantics a GGUF cannot state, spelled without a model in sight: one stored matrix, one weight the
// entry computes from another object's words, and a parameter for each.
LoadPlan build_plan(const Reader& reader) {
    const auto norm   = reader.find("norm.weight");
    const auto matrix = reader.find("matrix.weight");
    require(matrix.index == norm.index + 1, "the fixture orders its objects by payload offset");
    // The handle a computed object takes is the next one the entry assigns -- after every object it
    // opened, which is not the same as the source's number plus one. Getting that wrong is not caught by
    // a shape check: the entry refuses a plan that numbers its objects wrongly, precisely because a
    // swapped pair would bind two weights to each other's bytes at the right shapes.
    const auto stored = reader.directory().objects.size();
    require(stored == 3, "every fixture tensor became an object of the entry");
    const auto handle = ObjectHandle{stored};

    Directory semantics;
    semantics.bindings.emplace("fixture/norm",
                               Binding{.whole_object = true,
                                       .parts        = {Part{handle, 0, kNormWords}},
                                       .elements     = kNormWords});
    semantics.bindings.emplace("fixture/matrix",
                               Binding{.whole_object = true,
                                       .parts        = {Part{matrix, 0, kMatrixRows * kMatrixColumns}},
                                       .elements     = kMatrixRows * kMatrixColumns});
    // The expert-shaped parameter: rows [2, 5) of the same object. Nothing about it is a new weight --
    // and that is the claim: it must be placed by way of the parent the release already provides, not
    // assembled from pieces or uploaded a second time.
    semantics.bindings.emplace(
        "fixture/bank_rows",
        Binding{.whole_object = false,
                .parts        = {Part{matrix, kRunRow * kMatrixColumns, kRunRows * kMatrixColumns}},
                .elements     = kRunRows * kMatrixColumns});
    // The control the entry recomputes from half precision, bound to the second of the two computed
    // objects -- which is the handle the entry assigns, because handles follow listing order.
    semantics.bindings.emplace("fixture/control",
                               Binding{.whole_object = true,
                                       .parts        = {Part{ObjectHandle{stored + 1}, 0, kControlWords}},
                                       .elements     = kControlWords});

    TensorObject produced;
    produced.id      = "norm.weight#norm_centre";
    produced.shape   = {kNormWords};
    produced.format  = "bf16";
    produced.layout  = "contiguous_le_v1";
    produced.bytes   = kNormWords * 2;
    produced.offset  = 0;

    // The control's computed twin, listed second because the entry assigns handles in listing order and
    // refuses a plan that numbers them otherwise.
    TensorObject cast;
    cast.id      = "control.weight#cast_width";
    cast.shape   = {kControlWords};
    cast.format  = "bf16";
    cast.layout  = "contiguous_le_v1";
    cast.bytes   = kControlWords * 2;
    cast.offset  = 0;
    return LoadPlan{
        .semantics = std::move(semantics),
        .derived   = {DerivedObject{.object    = std::move(produced),
                                    .handle    = handle,
                                    .source    = norm,
                                    .transform = DerivedTransform::NormCentre},
                      DerivedObject{.object    = std::move(cast),
                                    .handle    = ObjectHandle{stored + 1},
                                    .source    = reader.find("control.weight"),
                                    .transform = DerivedTransform::CastWidth}}};
}

// One loaded entry, with the plan adopted and both parameters demanded. The residency is the caller's:
// a device placement uploads the computed bytes, a pinned placement reads them into host staging, and
// neither path has a file range to follow.
struct Arranged {
    std::shared_ptr<Reader> reader;
    MaterializationPlan plan;
    ObjectHandle norm, matrix, rows, control;
};

Arranged arrange(const std::filesystem::path& release, const Residency residency,
                 const SidecarOptions& sidecar = {}) {
    Arranged arranged;
    arranged.reader = std::make_shared<Reader>(release, std::span<const std::filesystem::path>{},
                                              sidecar);
    arranged.reader->adopt_plan(build_plan(*arranged.reader));
    Binder binder(*arranged.reader);
    const auto norm   = binder.parameter("fixture/norm", Shape{kNormWords}, residency);
    const auto matrix = binder.parameter("fixture/matrix",
                                         Shape{kMatrixRows, kMatrixColumns}, residency);
    const auto rows   = binder.parameter("fixture/bank_rows",
                                         Shape{kRunRows, kMatrixColumns}, residency);
    require(rows.binding.parts.size() == 1,
            "a run of a bank is one part, so it is one read of the release");
    arranged.norm   = norm.binding.parts.front().object;
    arranged.matrix = matrix.binding.parts.front().object;
    arranged.rows   = rows.binding.parts.front().object;
    const auto control = binder.parameter("fixture/control", Shape{kControlWords}, residency);
    arranged.control   = control.binding.parts.front().object;
    require(arranged.rows == arranged.matrix,
            "and the parameter names the object the release holds, not a copy of it");
    arranged.plan   = std::move(binder).finish();
    return arranged;
}

// The bytes of a materialized object, wherever it landed: a device copy back, or the host span. Compared
// word by word against the rule, because a weight of the right length and wrong values is the failure
// this file exists to catch.
void require_norm_bytes(const MaterializedArtifact& backing, const Reader& reader,
                        ObjectHandle handle, const char* because) {
    const auto& object = reader.directory().tensor(handle);
    require(object.bytes == kNormWords * 2, "a computed norm is BF16 words");
    std::vector<std::byte> bytes(static_cast<std::size_t>(object.bytes));
    if (backing.has_device(handle)) {
        CUDA_CHECK(cudaMemcpy(bytes.data(), backing.device_parent(handle).data, bytes.size(),
                              cudaMemcpyDeviceToHost));
    } else if (backing.pinned(handle)) {
        std::memcpy(bytes.data(), backing.pinned_parent(handle).data, bytes.size());
    } else {
        const auto span = backing.host_bytes(handle);
        require(span.size() == bytes.size(), "a host copy is as large as the object declares");
        std::memcpy(bytes.data(), span.data(), bytes.size());
    }
    const auto want = expected_norm();
    for (std::size_t word = 0; word < want.size(); ++word) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, bytes.data() + std::ptrdiff_t(word * 2 + 1), 1);
        bits <<= 8;
        bits |= std::uint8_t(bytes[word * 2]);
        float value = 0.0f;
        const std::uint32_t widened = bits << 16u;
        std::memcpy(&value, &widened, sizeof(value));
        require(value == want[word], because);
    }
}

// A computed weight, placed on a device: the entry holds its bytes, the materializer uploads them, and
// what comes back is the centred norm rather than the `1 + w` the file still holds beside it.
void a_computed_weight_reaches_the_device(DeviceContext& device) {
    Scratch scratch;
    const auto release  = write_release(scratch, "computed.gguf");
    auto arranged = arrange(release, Residency::Device);
    require(arranged.plan.device_objects.size() == 3,
            "the Binder places every weight, the computed ones among them");
    require(arranged.reader->derived(arranged.norm),
            "and the one it computes has no file range to be read by");

    auto backing = materialize(*arranged.reader, std::move(arranged.plan), device);
    require(backing.stats().device_object_count == 3, "all three are uploaded");
    require_norm_bytes(backing, *arranged.reader, arranged.norm,
                       "a computed weight arrives as the centred w the model reads");

    // The stored weight beside it is unaffected: the same run, the same code, and the file's own bytes.
    const auto stored = arranged.reader->read_object(arranged.matrix);
    std::vector<std::byte> on_device(stored.size());
    CUDA_CHECK(cudaMemcpy(on_device.data(), backing.device_parent(arranged.matrix).data,
                          on_device.size(), cudaMemcpyDeviceToHost));
    require(on_device == stored, "a release's own weight is still copied byte for byte");

    // The control the release stored in half precision, which is the artifact layer's hand-written
    // decode: what comes back is the same value in a BF16 word, bit pattern for bit pattern, including the
    // subnormal half and the signed zero. Either mistake is a wrong value at the right length -- a decode
    // that skipped renormalisation gives zero, and one that lost the sign gives a positive zero.
    std::vector<std::byte> control(static_cast<std::size_t>(kControlWords) * 2);
    CUDA_CHECK(cudaMemcpy(control.data(), backing.device_parent(arranged.control).data, control.size(),
                          cudaMemcpyDeviceToHost));
    for (std::size_t word = 0; word < kControlWords; ++word) {
        const auto bits = static_cast<std::uint16_t>(
            static_cast<std::uint8_t>(control[word * 2]) |
            (static_cast<std::uint16_t>(static_cast<std::uint8_t>(control[word * 2 + 1])) << 8u));
        require(bits == kControlBf16[word],
                "an F16 word arrives as the BF16 word naming the same value");
    }

    // The run of those rows the expert-shaped parameter selects. Wherever it landed -- inside the
    // parent's region, or in a region of exactly its own -- its bytes are the parent's rows from the row
    // it claims to begin at, and it did not cause a second upload of what is already resident.
    const auto run_at   = static_cast<std::size_t>(kRunRow) * kQ8BlockBytes;
    const auto run_bytes = static_cast<std::size_t>(kRunRows) * kQ8BlockBytes;
    const auto& parent  = backing.device_parent(arranged.rows);
    std::vector<std::byte> selected(run_bytes);
    if (parent.data == backing.device_parent(arranged.matrix).data) {
        require(backing.stats().device_object_count == 3,
                "a selection of a placed parent does not take an upload of its own");
        CUDA_CHECK(cudaMemcpy(selected.data(),
                              static_cast<const std::byte*>(parent.data) + run_at, run_bytes,
                              cudaMemcpyDeviceToHost));
    } else {
        CUDA_CHECK(cudaMemcpy(selected.data(), parent.data, run_bytes, cudaMemcpyDeviceToHost));
    }
    require(std::equal(selected.begin(), selected.end(), stored.begin() + std::ptrdiff_t(run_at)),
            "the selection is the release's own rows, based at the row the Binding names -- a bank read "
            "from the wrong expert base binds the right number of wrong rows");

    // And the source is still the source: computing a weight does not move or rewrite what the release
    // holds, which is the promise the whole direct-load path rests on.
    const auto source = arranged.reader->read_object(arranged.reader->find("norm.weight"));
    require(source.size() == kNormWords * 4, "the F32 words stay where they were");
    float first = 0.0f;
    std::memcpy(&first, source.data(), sizeof(first));
    require(first == 1.0f, "the first stored word is still the uncentred 1 + w");
}

// The same weight, placed in host memory: the other indirect branch of the materializer, the one a
// host-resident Op or a pinned staging block uses.
void a_computed_weight_reaches_the_host(DeviceContext& device) {
    Scratch scratch;
    const auto release  = write_release(scratch, "host.gguf");
    auto arranged = arrange(release, Residency::Host);
    auto backing        = materialize(*arranged.reader, std::move(arranged.plan), device);
    require_norm_bytes(backing, *arranged.reader, arranged.norm,
                       "a computed weight reads into host bytes as the centred w");
    require(backing.host_bytes(arranged.matrix).size() == kMatrixRows * kQ8BlockBytes,
            "and so does the stored one beside it, at its block size");
}

// The sidecar's half of the story. A cached copy is not a special case in the materializer: it is a
// weight in a file, with an offset, a length and a checksum, so it should travel the ordinary positional
// path and arrive with the same values. If it did not, the cache would be a second model -- which is the
// thing the design was arranged to avoid.
void a_cached_weight_is_materialized_like_a_weight(DeviceContext& device) {
    Scratch scratch;
    const auto release = write_release(scratch, "cached.gguf");
    const auto cache   = scratch / "cache";

    // Cold: computed, and a copy left behind.
    {
        auto cold   = arrange(release, Residency::Device, SidecarOptions{cache});
        auto backing      = materialize(*cold.reader, std::move(cold.plan), device);
        require_norm_bytes(backing, *cold.reader, cold.norm,
                           "a cold cache computes the weight it is asked for");
        require(cold.reader->sidecar_stats().writes == 2,
                "and keeps a copy of each weight it computed");
    }

    // Warm: read from the cache, and no longer computed.
    auto warm   = arrange(release, Residency::Device, SidecarOptions{cache});
    require(warm.reader->sidecar_stats().hits == 2,
            "the next load finds both, and neither is computed again");
    require(!warm.reader->derived(warm.norm),
            "and a cached copy is a weight in a file, not bytes the Reader holds");
    const auto& object = warm.reader->directory().tensor(warm.norm);
    const auto ranges  = warm.reader->segments(object.offset, object.bytes);
    require(ranges.size() == 1, "one positional range covers it");

    auto backing = materialize(*warm.reader, std::move(warm.plan), device);
    require_norm_bytes(backing, *warm.reader, warm.norm,
                       "and it materializes to the bytes the transform would have produced -- a "
                       "preprocessed copy is the same model, or it is a defect");

    // The same weight pinned in host memory, which is the residency a Host/Disk expert would ask for.
    auto pinned   = arrange(release, Residency::PinnedOrFiles, SidecarOptions{cache});
    auto pinned_backing = materialize(*pinned.reader, std::move(pinned.plan), device);
    require(pinned_backing.pinned(pinned.norm), "the cached weight pins like any other weight");
    require_norm_bytes(pinned_backing, *pinned.reader, pinned.norm,
                       "with the same values, read positionally out of the cache");

    // The release itself is still untouched, with the cache in use and afterwards.
    std::vector<std::byte> before, after;
    {
        std::ifstream in(release, std::ios::binary);
        before.resize(std::filesystem::file_size(release));
        in.read(reinterpret_cast<char*>(before.data()),
                static_cast<std::streamsize>(before.size()));
        after = before;
    }
    auto again = arrange(release, Residency::Device, SidecarOptions{cache});
    (void) materialize(*again.reader, std::move(again.plan), device);
    {
        std::ifstream in(release, std::ios::binary);
        after.resize(std::filesystem::file_size(release));
        in.read(reinterpret_cast<char*>(after.data()), static_cast<std::streamsize>(after.size()));
    }
    require(before == after, "a sidecar leaves every byte of the release where it found it");
}

} // namespace

int main() {
    try {
        int count         = 0;
        const auto result = cudaGetDeviceCount(&count);
        if (ninfer::test::cuda_unavailable(result) || (result == cudaSuccess && count == 0)) {
            return 77;
        }
        CUDA_CHECK(result);
        DeviceContext device;
        a_computed_weight_reaches_the_device(device);
        a_computed_weight_reaches_the_host(device);
        a_cached_weight_is_materialized_like_a_weight(device);
        device.bind_to_current_thread();
        std::cout << "gguf materialization checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
