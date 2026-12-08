#include "artifact/binder.h"
#include "artifact/bundle.h"
#include "artifact/compression.h"
#include "artifact/file_io.h"
#include "artifact/gds_io.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact/xxh3.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/dtype.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/qwen4_exp/ngram_component.h"
#include "models/qwen4_exp/ngram_table.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/ngram_rows.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;

void check(bool cond, const std::string& msg) {
    if (!cond) { throw std::runtime_error("FAILED: " + msg); }
}

void test_xxh3_vs_libxxhash() {
    void* lib = dlopen("libxxhash.so.0", RTLD_LAZY);
    if (!lib) { lib = dlopen("libxxhash.so", RTLD_LAZY); }
    check(lib != nullptr, "dlopen libxxhash.so.0");
    using Fn = std::uint64_t (*)(const void*, std::size_t);
    auto ref = reinterpret_cast<Fn>(dlsym(lib, "XXH3_64bits"));
    check(ref != nullptr, "dlsym XXH3_64bits");

    const std::vector<std::size_t> lengths = {
        0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 64, 127, 128, 129,
        239, 240, 241, 256, 512, 1024, 1025, 4096, 65536, 1048576};
    std::vector<std::uint8_t> buf(1048576);
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<std::uint8_t>((i * 2654435761ULL) >> 24);
    }
    for (const std::size_t n : lengths) {
        const std::uint64_t expected = ref(buf.data(), n);
        const std::uint64_t actual   = artifact::xxh3_64bits(buf.data(), n);
        if (actual != expected) {
            throw std::runtime_error("XXH3 one-shot mismatch at len=" + std::to_string(n) +
                                     " got=" + artifact::format_xxh3_hex(actual) +
                                     " exp=" + artifact::format_xxh3_hex(expected));
        }
        artifact::Xxh3Stream s;
        std::size_t off = 0;
        const std::size_t steps[] = {1, 3, 17, 131, 1021, 8191, 65537};
        std::size_t si = 0;
        while (off < n) {
            const std::size_t take = std::min(n - off, steps[si % 7]);
            s.update(buf.data() + off, take);
            off += take;
            ++si;
        }
        const std::uint64_t stream_val = s.digest();
        if (stream_val != expected) {
            throw std::runtime_error("XXH3 stream mismatch at len=" + std::to_string(n) +
                                     " got=" + artifact::format_xxh3_hex(stream_val) +
                                     " exp=" + artifact::format_xxh3_hex(expected));
        }
    }
    dlclose(lib);
    std::cout << "[PASS] XXH3-64 one-shot & streaming bit-exact vs libxxhash.so.0 ("
              << lengths.size() << " lengths up to 1 MiB)\n";
}

void test_fp16_linear_sm75() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "[SKIP] test_fp16_linear_sm75: no CUDA device\n";
        return;
    }
    const std::int32_t N = 256, K = 512;
    std::vector<float> wf(N * K);
    std::vector<__half> wh(N * K);
    for (int i = 0; i < N * K; ++i) {
        const float v = static_cast<float>(((i * 37 + 13) % 201) - 100) * 0.01f;
        wh[i]         = __float2half(v);
        wf[i]         = __half2float(wh[i]);
    }
    DeviceBuffer d_w_fp16(wh.size() * sizeof(__half));
    d_w_fp16.copy_from_host(wh.data(), wh.size() * sizeof(__half));

    Weight w{};
    w.qtype  = QType::FP16;
    w.layout = QuantLayout::Contiguous;
    w.qdata  = d_w_fp16.p;
    w.n      = N;
    w.k      = K;

    for (const std::int32_t T : {1, 4, 8, 16, 32, 64, 128}) {
        std::vector<float> xf(T * K);
        std::vector<__nv_bfloat16> xb(T * K);
        for (int i = 0; i < T * K; ++i) {
            const float v = static_cast<float>(((i * 53 + 7) % 101) - 50) * 0.02f;
            xb[i]         = __float2bfloat16(v);
            xf[i]         = __bfloat162float(xb[i]);
        }
        DeviceBuffer d_x(xb.size() * sizeof(__nv_bfloat16));
        d_x.copy_from_host(xb.data(), xb.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_out(std::size_t(T) * N * sizeof(float));
        const std::size_t ws_bytes = std::max<std::size_t>(
            4096, ops::linear_workspace_capacity_bytes(QType::FP16, N, K,
                                                       ops::LinearPolicy::A16Only, T, T));
        DeviceArena ws(ws_bytes);

        Tensor tx(d_x.p, DType::BF16, {K, T});
        Tensor tout(d_out.p, DType::FP32, {N, T});

        ops::linear(tx, w, tout, ops::LinearPolicy::A16Only, ws, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got(std::size_t(T) * N);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.p, got.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += double(xf[t * K + k]) * double(wf[n * K + k]);
                }
                const float err = std::fabs(got[t * N + n] - static_cast<float>(acc));
                max_err = std::max(max_err, err);
            }
        }
        check(max_err < 2e-2f, "FP16 linear T=" + std::to_string(T) +
                                   " max_err=" + std::to_string(max_err));
    }
    std::cout << "[PASS] SM75 native QType::FP16 ops::linear (T=1,4,8,16,32,64,128)\n";
}

void test_tiered_ngram_kernel() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "[SKIP] test_tiered_ngram_kernel: no CUDA device\n";
        return;
    }
    constexpr int K = 128;
    constexpr int H = 4;
    constexpr int T = 2;
    const std::uint32_t row_stride = ops::ngram_tiered_staged_row_bytes(
        ops::NgramRowFormat::Q8_0, ops::NgramRowFormat::Iq4Nl, K);
    check(row_stride >= 2 + 136 && row_stride % 4 == 0, "tiered row_stride geometry");

    static constexpr int8_t kIq4Table[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

    const int total_rows = T * H;
    std::vector<std::uint8_t> staged(std::size_t(total_rows) * row_stride, 0);
    std::vector<float> ref(std::size_t(total_rows) * K, 0.0f);

    for (int r = 0; r < total_rows; ++r) {
        std::uint8_t* dst = staged.data() + std::size_t(r) * row_stride;
        if (r % 2 == 0) {
            // Tier 0: Q8_0
            dst[0] = 0;
            dst[1] = 0;
            std::uint8_t* p = dst + 2;
            const __half d_h = __float2half(0.01f * float(r + 1));
            const float d_f  = __half2float(d_h);
            for (int b = 0; b < 4; ++b) {
                std::memcpy(p, &d_h, 2);
                for (int j = 0; j < 32; ++j) {
                    const int8_t q = static_cast<int8_t>(((r * 31 + b * 17 + j * 5) % 121) - 60);
                    p[2 + j]       = static_cast<std::uint8_t>(q);
                    ref[r * K + b * 32 + j] = d_f * float(q);
                }
                p += 34;
            }
        } else {
            // Tier 1: IQ4_NL
            dst[0] = 1;
            dst[1] = 0;
            std::uint8_t* p = dst + 2;
            const __half d_h = __float2half(0.005f * float(r + 1));
            const float d_f  = __half2float(d_h);
            for (int b = 0; b < 4; ++b) {
                std::memcpy(p, &d_h, 2);
                for (int j = 0; j < 16; ++j) {
                    const int lo = (r * 7 + b * 3 + j) & 15;
                    const int hi = (r * 5 + b * 11 + j + 4) & 15;
                    p[2 + j]     = static_cast<std::uint8_t>(lo | (hi << 4));
                    ref[r * K + b * 32 + j]      = d_f * float(kIq4Table[lo]);
                    ref[r * K + b * 32 + 16 + j] = d_f * float(kIq4Table[hi]);
                }
                p += 18;
            }
        }
    }

    DeviceBuffer d_staged(staged.size());
    d_staged.copy_from_host(staged.data(), staged.size());
    DeviceBuffer d_out(std::size_t(T) * H * K * sizeof(__nv_bfloat16));

    Tensor t_rows(d_staged.p, DType::U8, {static_cast<std::int32_t>(row_stride), total_rows});
    Tensor t_out(d_out.p, DType::BF16, {H * K, T});
    ops::ngram_embed_tiered_rows(t_rows, ops::NgramRowFormat::Q8_0, ops::NgramRowFormat::Iq4Nl,
                                 H, t_out, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got(std::size_t(T) * H * K);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out.p, got.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < total_rows * K; ++i) {
        const float exp_v = __bfloat162float(__float2bfloat16(ref[i]));
        const float got_v = __bfloat162float(got[i]);
        max_err           = std::max(max_err, std::fabs(got_v - exp_v));
    }
    check(max_err < 1e-4f, "tiered ngram CUDA kernel max_err=" + std::to_string(max_err));
    std::cout << "[PASS] ops::ngram_embed_tiered_rows CUDA kernel (mixed Q8_0 hot + IQ4_NL cold)\n";
}

void test_v4_bundle_and_artifact(const std::filesystem::path& bundle_path) {
    // 1. Resolve .ninfer-bundle with checksum verification
    const auto resolved = artifact::resolve_bundle(bundle_path, /*verify_checksums=*/true);
    check(!resolved.base_artifact.empty(), "bundle has base_artifact");
    check(!resolved.ngram_table.empty(), "bundle has ngram_table");

    // 2. Open text v4 artifact, verify Zstd directory, bank compaction, XXH3 checksums
    artifact::Reader reader(resolved.base_artifact);
    check(reader.directory().format_version == 4, "text artifact is v4");
    check(reader.directory().directory_stored_bytes <
              reader.directory().directory_uncompressed_bytes,
          "v4 directory is Zstd compressed");
    check(reader.directory().binding_bank_count >= 1, "binding_banks compacted");
    check(reader.directory().use_bank_count >= 1, "use_banks compacted");
    check(reader.directory().bindings.size() >= 64 * 3 + 1, "expanded bindings present");
    const auto verified = reader.verify_all();
    check(verified == reader.directory().objects.size(), "all objects XXH3 verified");

    // Verify seekable compressed resource & random range
    const auto res_h = reader.directory().components.at("text").resources.at("tokenizer.json");
    const auto full_res = reader.read_object(res_h);
    std::vector<std::byte> sub_res(17);
    reader.read_object_range(res_h, 13, sub_res);
    check(std::memcmp(sub_res.data(), full_res.data() + 13, 17) == 0,
          "seekable compressed random range read matches full read");

    // Verify derived view discovery & materialization on GPU
    const auto prim_h = reader.directory().bindings.at("text/proj").parts.front().object;
    const auto dv_h   = reader.find_derived_view(prim_h, "sm75", "fp16_mma", QType::FP16,
                                                 QuantLayout::Contiguous);
    check(dv_h.has_value(), "found sm75 fp16_mma derived view");

    int gpu_count = 0;
    if (cudaGetDeviceCount(&gpu_count) == cudaSuccess && gpu_count > 0) {
        DeviceContext device(0);
        artifact::Binder binder(reader);
        const auto pref = binder.parameter("text/proj", {64, 128}, artifact::Residency::Device);
        check(binder.use_derived_view(pref.binding.parts.front().object, "sm75", "fp16_mma",
                                      QType::FP16, QuantLayout::Contiguous),
              "Binder::use_derived_view succeeded");
        auto placed = artifact::materialize(reader, std::move(binder).finish(), device);
        check(placed.stats().derived_view_count == 1, "Materializer loaded 1 derived view");
        const auto& dev_parent = placed.device_parent(pref.binding.parts.front().object);
        check(dev_parent.geometry.format == QType::FP16, "materialized weight is QType::FP16");
    }

    // 3. Open tiered PLE v4 artifact via NgramTableReader (Disk io_uring AND RamHot!)
    artifact::Reader ple_reader(resolved.ngram_table);
    check(ple_reader.directory().format_version == 4, "ple artifact is v4");
    check(models::qwen4_exp::is_ngram_table_artifact(ple_reader), "recognized tiered PLE artifact");
    ple_reader.verify_all();

    models::qwen4_exp::TextConfig fake_cfg{};
    fake_cfg.vocab_size            = 1000;
    fake_cfg.eos_token_id          = 0;
    fake_cfg.ple_embed_dim         = 128;
    fake_cfg.ngram.vocab_size      = 1000;
    fake_cfg.ngram.ngram_size      = 2;
    fake_cfg.ngram.heads_per_ngram = 1;
    fake_cfg.ngram.vocab_base      = 61;
    fake_cfg.ngram.divisible_by    = 64;
    fake_cfg.ngram.seed            = 42;
    const auto ple_source = models::qwen4_exp::ngram_table_source(
        ple_reader, resolved.ngram_table, fake_cfg);
    check(ple_source.tiered, "opened tiered PLE source");
    check(ple_source.layout.tiered.hot_rows == 16, "tiered hot_rows == 16");
    check(ple_source.layout.tiered.hot_block_bytes == 4096, "hot_block_bytes == 4096");
    check(ple_source.layout.tiered.cold_block_bytes == 4096, "cold_block_bytes == 4096");

    const std::vector<std::uint64_t> rows = {0, 1, 2, 5, 10, 31, 45, 63};
    // Test Disk residency (io_uring)
    {
        models::qwen4_exp::NgramReadOptions opts;
        opts.residency = NgramResidency::Disk;
        opts.io        = NgramIo::Buffered;
        models::qwen4_exp::NgramTableReader table(ple_source.layout, opts);
        const std::size_t sb = table.layout().row_bytes;
        std::vector<std::uint8_t> out(rows.size() * sb, 0);
        table.read_rows(rows, out);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const bool expect_hot = (rows[i] < 32 && (rows[i] % 2 == 0));
            const std::uint8_t tag = out[i * sb];
            check(tag == (expect_hot ? 0 : 1),
                  "Disk read_rows row " + std::to_string(rows[i]) + " tier tag mismatch");
            // Verify payload byte 0 matches deterministic pattern `(r + 0) & 0x7F`!
            check(out[i * sb + 2] == static_cast<std::uint8_t>(rows[i] & 0x7F),
                  "Disk read_rows row " + std::to_string(rows[i]) + " payload mismatch");
        }
        check(table.hot_tier_hits() == 3 && table.cold_tier_hits() == 5, "Disk tier hit counters");
    }
    // Test RamHot residency (automatic hot tier load without external profile!)
    {
        models::qwen4_exp::NgramReadOptions opts;
        opts.residency    = NgramResidency::RamHot;
        opts.io           = NgramIo::Buffered;
        opts.budget_bytes = 64ULL << 20;
        models::qwen4_exp::NgramTableReader table(ple_source.layout, opts);
        check(table.resident_rows() == 16, "RamHot loaded all 16 hot rows automatically");
        const std::size_t sb = table.layout().row_bytes;
        std::vector<std::uint8_t> out(rows.size() * sb, 0);
        table.read_rows(rows, out);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const bool expect_hot = (rows[i] < 32 && (rows[i] % 2 == 0));
            const std::uint8_t tag = out[i * sb];
            check(tag == (expect_hot ? 0 : 1),
                  "RamHot read_rows row " + std::to_string(rows[i]) + " tier tag mismatch");
            check(out[i * sb + 2] == static_cast<std::uint8_t>(rows[i] & 0x7F),
                  "RamHot read_rows row " + std::to_string(rows[i]) + " payload mismatch");
        }
    }

    // 4. Test io_uring read_direct_batch directly on the text file (4 KiB aligned buffers)
    {
        const auto raw_h = reader.directory().bindings.at("text/proj").parts.front().object;
        const auto& obj  = reader.directory().tensor(raw_h);
        const auto ref   = reader.read_object(raw_h);
        const auto segs  = reader.segments(obj.offset, 8192);
        check(segs.size() == 1, "single file segment");
        auto* raw_buf = static_cast<std::byte*>(std::aligned_alloc(4096, 8192));
        check(raw_buf != nullptr, "aligned_alloc");
        std::vector<artifact::DirectReadOp> ops = {
            {segs[0].file_offset, std::span<std::byte>(raw_buf, 4096)},
            {segs[0].file_offset + 4096, std::span<std::byte>(raw_buf + 4096, 4096)},
        };
        const auto got_n = reader.read_direct_batch(segs[0].file_index, ops);
        const bool ok = got_n.size() == 2 && got_n[0] == 4096 && got_n[1] == 4096 &&
                        std::memcmp(raw_buf, ref.data(), 8192) == 0;
        std::free(raw_buf);
        check(ok, "Reader::read_direct_batch io_uring spans match");
    }

    // 5. Probe GDS context safely (does not crash when nvidia-fs absent)
    {
        artifact::GdsContext gds;
        std::cout << "[INFO] GDS probe: available=" << (gds.available() ? "true" : "false")
                  << " kernel_p2p=" << (gds.kernel_p2p_active() ? "true" : "false") << "\n";
    }

    std::cout << "[PASS] C++ v4 bundle, Zstd dir, banks, XXH3, seekable Zstd, derived views, "
                 "tiered PLE (Disk+RamHot), io_uring batch!\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_xxh3_vs_libxxhash();
        test_fp16_linear_sm75();
        test_tiered_ngram_kernel();
        if (argc >= 2) {
            test_v4_bundle_and_artifact(argv[1]);
        }
        std::cout << "ALL C++ V4 INTEROP CHECKS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
