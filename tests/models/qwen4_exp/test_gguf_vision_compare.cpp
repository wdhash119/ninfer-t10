// Real native-mmproj versus converted-NInfer Vision values, through the public Bindings.
#include "models/qwen4_exp/load/gguf_plan.h"
#include "artifact/reader.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

ninfer::artifact::Bytes read_binding(const ninfer::artifact::Reader& reader,
                                     const ninfer::artifact::Binding& binding) {
    ninfer::artifact::Bytes out;
    for (const auto& part : binding.parts) {
        const auto& object = reader.directory().tensor(part.object);
        if (object.format != "bf16" || object.layout != "contiguous_le_v1") {
            throw std::runtime_error(object.id + ": comparison expects contiguous BF16");
        }
        const auto bytes = part.end - part.begin;
        const auto old_size = out.size();
        out.resize(old_size + bytes * 2);
        std::span<std::byte> destination(out.data() + old_size, bytes * 2);
        reader.read_object_range(part.object, part.begin * 2, destination);
    }
    return out;
}

std::uint16_t word(const ninfer::artifact::Bytes& bytes, std::size_t index) {
    return std::uint16_t(bytes[index * 2]) | (std::uint16_t(bytes[index * 2 + 1]) << 8);
}

} // namespace

int main() {
    const char* native_path = std::getenv("NINFER_TEST_GGUF_VISION");
    const char* reference_path = std::getenv("NINFER_TEST_NINFER_VISION");
    const char* reference_base = std::getenv("NINFER_TEST_NINFER_TEXT");
    if (!native_path || !reference_path || !reference_base) {
        std::cout << "skip: set NINFER_TEST_GGUF_VISION, NINFER_TEST_NINFER_VISION and "
                     "NINFER_TEST_NINFER_TEXT\n";
        return 77;
    }
    try {
        ninfer::artifact::Reader native(native_path);
        native.adopt_plan(ninfer::models::qwen4_exp::plan_qwen4exp_vision(native));
        const std::vector<std::filesystem::path> overlays{std::filesystem::path(reference_path)};
        const ninfer::artifact::Reader reference(reference_base, overlays);
        std::size_t compared = 0;
        std::size_t mismatches = 0;
        for (const auto& [name, binding] : native.directory().bindings) {
            const auto found = reference.directory().bindings.find(name);
            if (found == reference.directory().bindings.end()) {
                std::cerr << "missing reference binding " << name << '\n';
                ++mismatches;
                continue;
            }
            const auto actual = read_binding(native, binding);
            const auto expected = read_binding(reference, found->second);
            ++compared;
            if (actual == expected) { continue; }
            ++mismatches;
            if (mismatches <= 30) {
                std::cerr << name << ": bytes " << actual.size() << " vs " << expected.size();
                if (actual.size() == expected.size() && actual.size() % 2 == 0) {
                    for (std::size_t index = 0; index < actual.size() / 2; ++index) {
                        if (word(actual, index) != word(expected, index)) {
                            std::cerr << ", first word " << index << ": 0x" << std::hex
                                      << word(actual, index) << " vs 0x" << word(expected, index)
                                      << std::dec;
                            break;
                        }
                    }
                }
                std::cerr << '\n';
            }
        }
        std::cout << "compared " << compared << " Vision parameters, mismatches " << mismatches << '\n';
        return mismatches == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
