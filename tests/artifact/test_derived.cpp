#include "artifact/derived.h"
#include "artifact/sidecar.h"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::artifact::Bytes;
using ninfer::artifact::DerivedTransform;
using ninfer::artifact::ObjectHandle;
using ninfer::artifact::Part;
using ninfer::artifact::TensorObject;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

TensorObject tensor(std::string id, ninfer::artifact::Shape shape, std::string format,
                    std::uint64_t bytes, std::string layout = "contiguous_le_v1") {
    TensorObject out;
    out.id = std::move(id);
    out.shape = std::move(shape);
    out.format = std::move(format);
    out.layout = std::move(layout);
    out.bytes = bytes;
    return out;
}

Bytes f32(std::initializer_list<float> values) {
    Bytes out(values.size() * 4);
    std::size_t index = 0;
    for (const float value : values) {
        std::memcpy(out.data() + index++ * 4, &value, 4);
    }
    return out;
}

std::uint16_t u16(const Bytes& bytes, std::size_t index) {
    return std::uint16_t(bytes[index * 2]) | (std::uint16_t(bytes[index * 2 + 1]) << 8);
}

std::uint32_t u32(const Bytes& bytes, std::size_t index) {
    std::uint32_t out = 0;
    std::memcpy(&out, bytes.data() + index * 4, 4);
    return out;
}

template<typename F>
void refuses(F&& check, const char* message) {
    try {
        check();
    } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

} // namespace

int main() {
    try {
        const auto source_vector = tensor("vector", {6}, "fp32", 24);
        const auto target_vector = tensor("slice", {2}, "bf16", 4);
        const auto source_values = f32({0, 1, 2, 3, 4, 5});
        const std::vector<Part> slice{Part{ObjectHandle{0}, 2, 4}};
        const auto sliced = ninfer::artifact::derive_bytes(
            target_vector, source_vector, source_values, DerivedTransform::GatherRows, {}, slice);
        require(sliced.size() == 4 && u16(sliced, 0) == 0x4000 && u16(sliced, 1) == 0x4040,
                "rank-one F32 slices become the selected BF16 words without shape[1] access");

        const auto matrix = tensor("matrix", {4, 2}, "bf16", 16);
        const auto gathered_matrix = tensor("bad", {2, 2}, "bf16", 8);
        const Bytes matrix_values(16);
        const std::vector<Part> partial_rows{Part{ObjectHandle{0}, 0, 3},
                                             Part{ObjectHandle{0}, 3, 4}};
        refuses([&] {
            (void)ninfer::artifact::derive_bytes(gathered_matrix, matrix, matrix_values,
                DerivedTransform::GatherRows, {}, partial_rows);
        }, "row gathers that start or end in the middle of a row are refused");

        const auto columns_source = tensor("columns", {2, 4}, "fp32", 32);
        const auto columns_target = tensor("selected", {2, 3}, "fp32", 24);
        const auto column_values = f32({0, 1, 2, 3, 4, 5, 6, 7});
        const std::vector<Part> intervals{Part{ObjectHandle{0}, 0, 1},
                                          Part{ObjectHandle{0}, 2, 4}};
        const auto selected = ninfer::artifact::derive_bytes(
            columns_target, columns_source, column_values, DerivedTransform::GatherColumns, {}, intervals);
        require(selected.size() == 24 && u32(selected, 0) == 0 && u32(selected, 1) == 0x40000000 &&
                    u32(selected, 2) == 0x40400000 && u32(selected, 3) == 0x40800000 &&
                    u32(selected, 4) == 0x40c00000 && u32(selected, 5) == 0x40e00000,
                "multiple column intervals append within every row instead of overwriting");

        const auto blocks = tensor("blocks", {2, 64}, "gguf_q8_0", 136, "gguf_blocks_v1");
        const Bytes block_values(136);
        refuses([&] {
            (void)ninfer::artifact::derive_bytes(blocks, blocks, block_values,
                DerivedTransform::GatherColumns, {}, intervals);
        }, "a column interval cannot split a Q8_0 block");

        const auto first = tensor("first", {2}, "fp16", 4);
        const auto second = tensor("second", {2}, "fp16", 4);
        const auto joined = tensor("joined", {4}, "bf16", 8);
        const Bytes first_values{std::byte{0x00}, std::byte{0x3c},
                                 std::byte{0x00}, std::byte{0x40}};
        const Bytes second_values{std::byte{0x00}, std::byte{0xb8},
                                  std::byte{0x01}, std::byte{0x00}};
        const auto converted = ninfer::artifact::derive_bytes(
            joined, first, first_values, DerivedTransform::Concatenate, {}, {}, second_values, &second);
        require(u16(converted, 0) == 0x3f80 && u16(converted, 1) == 0x4000 &&
                    u16(converted, 2) == 0xbf00 && u16(converted, 3) == 0x3380,
                "concatenation preserves slice order and converts both F16 slices to BF16");
        const auto interleaved = ninfer::artifact::derive_bytes(
            joined, first, first_values, DerivedTransform::Concatenate, {1, 0, 0}, {},
            second_values, &second);
        require(u16(interleaved, 0) == 0x3f80 && u16(interleaved, 1) == 0xbf00 &&
                    u16(interleaved, 2) == 0x4000 && u16(interleaved, 3) == 0x3380,
                "an interleave block alternates corresponding runs of the two temporal slices");
        ninfer::artifact::Sidecar sidecar("/unused/ninfer-derived-key-test", "entry",
                                           ninfer::artifact::SidecarMode::Off);
        ninfer::artifact::DerivedObject joined_spec;
        joined_spec.object = joined;
        joined_spec.source = ObjectHandle{0};
        joined_spec.second_source = ObjectHandle{1};
        joined_spec.transform = DerivedTransform::Concatenate;
        joined_spec.channels = {1, 0, 0};
        const auto key = sidecar.key_for(joined_spec, "first", 0x11, "second", 0x22);
        const auto other_second = sidecar.key_for(joined_spec, "first", 0x11, "second", 0x23);
        joined_spec.channels.key_rows = 2;
        const auto other_interleave = sidecar.key_for(joined_spec, "first", 0x11, "second", 0x22);
        require(key.text != other_second.text && key.text != other_interleave.text &&
                    key.text.find("second-content:") != std::string::npos,
                "the second source digest and temporal interleave are both cache identity");

        const auto wrong_second = tensor("wrong", {1}, "fp32", 4);
        refuses([&] {
            (void)ninfer::artifact::derive_bytes(joined, first, first_values,
                DerivedTransform::Concatenate, {}, {}, second_values, &wrong_second);
        }, "the second source's own format and element count are validated");

        std::cout << "derived transform checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
