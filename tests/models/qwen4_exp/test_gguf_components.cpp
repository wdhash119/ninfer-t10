// Real MTP and Engram component plans, including column selection and multi-container adoption.
#include "models/qwen4_exp/load/gguf_plan.h"
#include "models/qwen4_exp/ngram_component.h"
#include "artifact/reader.h"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <string>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::uint16_t word16(const ninfer::artifact::Bytes& bytes, std::uint64_t index) {
    return std::uint16_t(bytes[index * 2]) | (std::uint16_t(bytes[index * 2 + 1]) << 8);
}

std::uint16_t reference_bf16(std::uint16_t half) {
    const auto sign = (half & 0x8000U) ? -1.0f : 1.0f;
    const auto exponent = (half >> 10) & 0x1fU;
    const auto mantissa = half & 0x03ffU;
    if (exponent == 0x1fU) { return std::uint16_t((half & 0x8000U) | 0x7f80U); }
    const auto value = exponent == 0
                           ? sign * std::ldexp(static_cast<float>(mantissa), -24)
                           : sign * std::ldexp(static_cast<float>(1024U + mantissa),
                                               static_cast<int>(exponent) - 25);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return std::uint16_t(bits >> 16);
}

} // namespace

int main() {
    const char* text_path = std::getenv("NINFER_TEST_GGUF");
    const char* mtp_path = std::getenv("NINFER_TEST_GGUF_MTP");
    const char* ngram_path = std::getenv("NINFER_TEST_GGUF_NGRAM");
    const char* vision_path = std::getenv("NINFER_TEST_GGUF_VISION");
    if (text_path == nullptr && mtp_path == nullptr && ngram_path == nullptr && vision_path != nullptr) {
        try {
            ninfer::artifact::Reader vision(vision_path);
            auto plan = ninfer::models::qwen4_exp::plan_qwen4exp_vision(vision);
            vision.adopt_plan(plan);
            vision.adopt_resource_bytes(ninfer::models::qwen4_exp::native_qwen4exp_vision_frontend(
                *vision.gguf()));
            std::cout << "qwen4exp Vision-only checks passed\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (text_path == nullptr || mtp_path == nullptr || ngram_path == nullptr || vision_path == nullptr) {
        std::cout << "skip: set NINFER_TEST_GGUF, NINFER_TEST_GGUF_MTP, NINFER_TEST_GGUF_NGRAM "
                     "and NINFER_TEST_GGUF_VISION\n";
        return 77;
    }
    try {
        using namespace ninfer::artifact;
        Reader text(text_path);
        const auto config = ninfer::models::qwen4_exp::native_qwen4exp_config(*text.gguf());
        ninfer::models::qwen4_exp::adopt_qwen4exp_gguf(text);
        Reader mtp(mtp_path);
        auto mtp_plan = ninfer::models::qwen4_exp::plan_qwen4exp_mtp(mtp, config);
        require(mtp_plan.semantics.components.contains("mtp"), "the MTP component config is present");
        mtp.adopt_plan(mtp_plan);

        const auto fc_embedding = mtp.find("blk.40.nextn.eh_proj.weight#gather_columns@mtp/fc_embedding");
        const auto fc_hidden = mtp.find("blk.40.nextn.eh_proj.weight#gather_columns@mtp/fc_hidden");
        const auto source = mtp.read_object(mtp.find("blk.40.nextn.eh_proj.weight"));
        const auto left = mtp.read_object(fc_embedding);
        const auto right = mtp.read_object(fc_hidden);
        const auto& parent = mtp.directory().tensor(mtp.find("blk.40.nextn.eh_proj.weight"));
        const auto row_bytes = parent.bytes / parent.shape[0];
        const auto half_bytes = row_bytes / 2;
        require(left.size() == right.size() && left.size() == parent.shape[0] * half_bytes,
                "eh_proj splits into equal column halves");
        for (std::uint64_t row = 0; row < parent.shape[0]; ++row) {
            require(std::equal(left.begin() + row * half_bytes, left.begin() + (row + 1) * half_bytes,
                               source.begin() + row * row_bytes) &&
                        std::equal(right.begin() + row * half_bytes,
                                   right.begin() + (row + 1) * half_bytes,
                                   source.begin() + row * row_bytes + half_bytes),
                    "fc_embedding and fc_hidden are the source's left and right columns, byte for byte");
        }

        Reader ngram(ngram_path);
        auto ngram_plan = ninfer::models::qwen4_exp::plan_qwen4exp_ngram(ngram, config);
        require(ngram_plan.semantics.components.contains("ngram"),
                "the n-gram component config is present");
        const auto declared_plan = ninfer::models::qwen4_exp::plan_qwen4exp_ngram(
            ngram, config, std::string(64, '0'));
        require(declared_plan.semantics.components.at("ngram").config.at("table_sha256") ==
                    std::string(64, '0'),
                "a bundle's declared table SHA-256 is reused by the native plan");
        bool bad_digest = false;
        try {
            (void)ninfer::models::qwen4_exp::plan_qwen4exp_ngram(ngram, config, "not-a-sha256");
        } catch (const ninfer::artifact::ArtifactError&) { bad_digest = true; }
        require(bad_digest, "a malformed manifest table digest is refused before table hashing");
        ngram.adopt_plan(ngram_plan);
        const auto table = ninfer::models::qwen4_exp::ngram_table_source(ngram, ngram_path,
            ninfer::models::qwen4_exp::parse_text_config(config), {}, false);
        require(table.layout.segments.size() == 1 && table.layout.row_bytes == 136,
                "the Q8_0 table remains one positional range with its original row width");
        require(table.table_digest.size() == 64 && table.layout.rows == 160003584,
                "the table digest and row count come from the actual table and hash constants");

        Reader vision(vision_path);
        vision.adopt_plan(ninfer::models::qwen4_exp::plan_qwen4exp_vision(vision));
        vision.adopt_resource_bytes(ninfer::models::qwen4_exp::native_qwen4exp_vision_frontend(
            *vision.gguf()));
        const auto image_processor_bytes = vision.read_object(
            vision.find("resource/vision/preprocessor_config.json"));
        const auto video_processor_bytes = vision.read_object(
            vision.find("resource/vision/video_preprocessor_config.json"));
        const std::string image_processor(
            reinterpret_cast<const char*>(image_processor_bytes.data()), image_processor_bytes.size());
        const std::string video_processor(
            reinterpret_cast<const char*>(video_processor_bytes.data()), video_processor_bytes.size());
        require(image_processor.find("\"shortest_edge\":65536") != std::string::npos &&
                    video_processor.find("\"shortest_edge\":4096") != std::string::npos,
                "Qwen4 image/video resize budgets match the release's native processor resources");
        require(vision.directory().components.contains("vision"),
                "the CLIP component config is present");
        for (std::size_t layer = 0; layer < 27; ++layer) {
            const auto prefix = "vision/layers/" + std::to_string(layer) + "/attention/";
            for (const auto& suffix : {std::string(), std::string("_bias")}) {
                const auto& q = vision.directory().bindings.at(prefix + "query" + suffix);
                const auto& k = vision.directory().bindings.at(prefix + "key" + suffix);
                const auto& v = vision.directory().bindings.at(prefix + "value" + suffix);
                require(q.parts.size() == 1 && k.parts.size() == 1 && v.parts.size() == 1 &&
                            q.parts[0].object.index == k.parts[0].object.index &&
                            q.parts[0].object.index == v.parts[0].object.index &&
                            q.parts[0].end == k.parts[0].begin && k.parts[0].end == v.parts[0].begin,
                        "Vision QKV weights and biases are adjacent ranges of one contiguous parent");
            }
        }
        const auto patch_handle = vision.find(
            "v.patch_embd.weight#concatenate@vision/patch_embedding");
        const auto patch = vision.read_object(patch_handle);
        const auto patch_first = vision.read_object(vision.find("v.patch_embd.weight"));
        const auto patch_second = vision.read_object(vision.find("v.patch_embd.weight.1"));
        require(patch.size() == patch_first.size() + patch_second.size(),
                "the BF16 patch parent has the same total byte count as its two F16 slices");
        for (std::uint64_t index = 0; index < patch.size() / 2; ++index) {
            constexpr std::uint64_t block = 256;
            const auto run = index / block;
            const bool first = run % 2 == 0;
            const auto& source = first ? patch_first : patch_second;
            const auto source_index = (run / 2) * block + index % block;
            require(word16(patch, index) == reference_bf16(word16(source, source_index)),
                    "every patch word is the correct source slice converted to BF16");
        }

        const std::vector<std::string> shared{"output.weight", "token_embd.weight",
                                              "per_layer_token_embd.weight"};
        std::size_t expected_objects = text.directory().objects.size() + mtp.directory().objects.size() +
                                       ngram.directory().objects.size() + vision.directory().objects.size();
        for (const auto& id : {std::string("output.weight"), std::string("token_embd.weight")}) {
            if (text.directory().object_index.contains(id) && mtp.directory().object_index.contains(id)) {
                --expected_objects;
            }
        }
        if (text.directory().object_index.contains("per_layer_token_embd.weight") &&
            ngram.directory().object_index.contains("per_layer_token_embd.weight")) {
            --expected_objects;
        }
        text.adopt_entry(mtp, shared, "mtp/");
        text.adopt_entry(ngram, shared);
        text.adopt_entry(vision);
        require(text.directory().objects.size() == expected_objects,
                "only embedding/head/table alias; every colliding MTP weight keeps a separate object");
        const auto& mtp_key = text.directory().bindings.at("mtp/layer/attention/key");
        const auto& mtp_key_object = text.directory().tensor(mtp_key.parts.front().object);
        require(mtp_key_object.id == "mtp/blk.40.attn_k.weight" &&
                    mtp_key_object.format == "gguf_q8_0",
                "the independent Q8_0 MTP block is not replaced by the text release's Q5_K block");
        const auto& embedding = text.directory().bindings.at("text/token_embedding");
        require(text.directory().tensor(embedding.parts.front().object).id == "token_embd.weight",
                "the MTP still uses the text model's embedding through its explicit alias");
        require(text.directory().components.contains("text") &&
                    text.directory().components.contains("mtp") &&
                    text.directory().components.contains("ngram") &&
                    text.directory().components.contains("vision"),
                "text, MTP, n-gram and Vision components coexist");
        require(text.derived(text.find("v.patch_embd.weight#concatenate@vision/patch_embedding")) &&
                    text.read_object(text.find(
                        "v.patch_embd.weight#concatenate@vision/patch_embedding")) == patch,
                "the merged Vision parent keeps its derived metadata and bytes");
        require(text.in_memory(text.find("resource/vision/preprocessor_config.json")) &&
                    text.in_memory(text.find("resource/vision/video_preprocessor_config.json")),
                "both native Vision processor resources survive the merge in memory");
        const auto merged = ninfer::models::qwen4_exp::ngram_table_source(text, text_path,
            ninfer::models::qwen4_exp::parse_text_config(config), {}, false);
        const std::string embedded = std::string(text_path).replace(
            std::string(text_path).find("00001-of-00002"), 14, "00002-of-00002");
        require(merged.layout.segments.size() == 1 &&
                    merged.layout.segments.front().path == embedded && merged.layout.row_bytes == 72,
                "the primary embedded IQ4_NL table, not a duplicate external table, remains the source");

        std::cout << "qwen4exp component checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
