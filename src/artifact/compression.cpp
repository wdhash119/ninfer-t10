#include "artifact/compression.h"

#include "artifact/schema.h"

#include <zstd.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>

#if defined(__linux__)
#    include <dlfcn.h>
#endif

namespace ninfer::artifact {
namespace {

#if defined(__linux__)
struct Lz4Lib {
    using CompressFn   = int (*)(const char* src, char* dst, int srcSize, int dstCapacity);
    using BoundFn      = int (*)(int inputSize);
    using DecompressFn = int (*)(const char* src, char* dst, int compressedSize, int dstCapacity);

    CompressFn compress     = nullptr;
    BoundFn bound           = nullptr;
    DecompressFn decompress = nullptr;

    Lz4Lib() {
        void* handle = ::dlopen("liblz4.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (handle == nullptr) { handle = ::dlopen("liblz4.so", RTLD_LAZY | RTLD_LOCAL); }
        if (handle == nullptr) { return; }
        compress   = reinterpret_cast<CompressFn>(::dlsym(handle, "LZ4_compress_default"));
        bound      = reinterpret_cast<BoundFn>(::dlsym(handle, "LZ4_compressBound"));
        decompress = reinterpret_cast<DecompressFn>(::dlsym(handle, "LZ4_decompress_safe"));
    }
};

const Lz4Lib& lz4_lib() {
    static const Lz4Lib instance;
    return instance;
}
#endif

// Standard bounds-checked LZ4 raw block decoder (RFC / LZ4 Block Format Specification).
// Used when liblz4 is unavailable or on non-Linux hosts.
std::size_t lz4_decompress_block_fallback(const std::uint8_t* src, std::size_t src_size,
                                          std::uint8_t* dst, std::size_t dst_size) {
    std::size_t ip = 0;
    std::size_t op = 0;
    while (ip < src_size) {
        const std::uint8_t token = src[ip++];
        std::size_t lit_len      = token >> 4U;
        if (lit_len == 15) {
            std::uint8_t extra = 0;
            do {
                if (ip >= src_size) { throw ArtifactError("LZ4 block truncated in literal length"); }
                extra = src[ip++];
                lit_len += extra;
            } while (extra == 255);
        }
        if (lit_len > src_size - ip || lit_len > dst_size - op) {
            throw ArtifactError("LZ4 block literal exceeds bounds");
        }
        if (lit_len > 0) {
            std::memcpy(dst + op, src + ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (ip == src_size) { break; }
        if (src_size - ip < 2) { throw ArtifactError("LZ4 block truncated in match offset"); }
        const std::size_t offset =
            static_cast<std::size_t>(src[ip]) | (static_cast<std::size_t>(src[ip + 1]) << 8U);
        ip += 2;
        if (offset == 0 || offset > op) {
            throw ArtifactError("LZ4 block invalid match offset");
        }
        std::size_t match_len = (token & 0x0FU) + 4;
        if ((token & 0x0FU) == 15) {
            std::uint8_t extra = 0;
            do {
                if (ip >= src_size) { throw ArtifactError("LZ4 block truncated in match length"); }
                extra = src[ip++];
                match_len += extra;
            } while (extra == 255);
        }
        if (match_len > dst_size - op) {
            throw ArtifactError("LZ4 block match exceeds output capacity");
        }
        // Match may overlap with destination (e.g. RLE when offset < match_len).
        std::size_t match_pos = op - offset;
        for (std::size_t i = 0; i < match_len; ++i) {
            dst[op++] = dst[match_pos++];
        }
    }
    return op;
}

// Minimal valid LZ4 block literal encoder fallback when liblz4 is absent.
std::vector<std::byte> lz4_compress_block_fallback(std::span<const std::byte> input) {
    std::vector<std::byte> out;
    out.reserve(input.size() + input.size() / 255 + 16);
    const std::size_t lit = input.size();
    const std::uint8_t hi = lit >= 15 ? 15U : static_cast<std::uint8_t>(lit);
    out.push_back(static_cast<std::byte>(hi << 4U));
    if (lit >= 15) {
        std::size_t rem = lit - 15;
        while (rem >= 255) {
            out.push_back(std::byte{255});
            rem -= 255;
        }
        out.push_back(static_cast<std::byte>(rem));
    }
    out.insert(out.end(), input.begin(), input.end());
    return out;
}

} // namespace

CompressionCodec parse_compression_codec(std::string_view name) {
    if (name == "none") { return CompressionCodec::None; }
    if (name == "zstd") { return CompressionCodec::Zstd; }
    if (name == "lz4") { return CompressionCodec::Lz4; }
    throw ArtifactError("unknown compression codec: " + std::string(name));
}

std::string_view compression_codec_name(CompressionCodec codec) noexcept {
    switch (codec) {
    case CompressionCodec::None:
        return "none";
    case CompressionCodec::Zstd:
        return "zstd";
    case CompressionCodec::Lz4:
        return "lz4";
    }
    return "unknown";
}

std::vector<std::byte> compress_block(CompressionCodec codec, std::span<const std::byte> input,
                                      int level) {
    if (codec == CompressionCodec::None) {
        return std::vector<std::byte>(input.begin(), input.end());
    }
    if (codec == CompressionCodec::Zstd) {
        const std::size_t bound = ZSTD_compressBound(input.size());
        std::vector<std::byte> out(bound);
        const std::size_t written =
            ZSTD_compress(out.data(), out.size(), input.data(), input.size(), level);
        if (ZSTD_isError(written)) {
            throw ArtifactError(std::string("Zstd compression failed: ") +
                                ZSTD_getErrorName(written));
        }
        out.resize(written);
        return out;
    }
    if (codec == CompressionCodec::Lz4) {
#if defined(__linux__)
        const auto& lib = lz4_lib();
        if (lib.compress != nullptr && lib.bound != nullptr &&
            input.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max() / 2)) {
            const int cap = lib.bound(static_cast<int>(input.size()));
            if (cap > 0) {
                std::vector<std::byte> out(static_cast<std::size_t>(cap));
                const int written =
                    lib.compress(reinterpret_cast<const char*>(input.data()),
                                 reinterpret_cast<char*>(out.data()),
                                 static_cast<int>(input.size()), cap);
                if (written > 0) {
                    out.resize(static_cast<std::size_t>(written));
                    return out;
                }
            }
        }
#endif
        return lz4_compress_block_fallback(input);
    }
    throw ArtifactError("unsupported compression codec");
}

void decompress_block(CompressionCodec codec, std::span<const std::byte> compressed,
                      std::span<std::byte> output) {
    if (codec == CompressionCodec::None) {
        if (compressed.size() != output.size()) {
            throw ArtifactError("uncompressed block size mismatch");
        }
        if (!output.empty()) { std::memcpy(output.data(), compressed.data(), output.size()); }
        return;
    }
    if (codec == CompressionCodec::Zstd) {
        const std::size_t written =
            ZSTD_decompress(output.data(), output.size(), compressed.data(), compressed.size());
        if (ZSTD_isError(written)) {
            throw ArtifactError(std::string("Zstd decompression failed: ") +
                                ZSTD_getErrorName(written));
        }
        if (written != output.size()) {
            throw ArtifactError("Zstd decompressed size differs from expected length");
        }
        return;
    }
    if (codec == CompressionCodec::Lz4) {
#if defined(__linux__)
        const auto& lib = lz4_lib();
        if (lib.decompress != nullptr &&
            compressed.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            output.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            const int written = lib.decompress(reinterpret_cast<const char*>(compressed.data()),
                                               reinterpret_cast<char*>(output.data()),
                                               static_cast<int>(compressed.size()),
                                               static_cast<int>(output.size()));
            if (written < 0 || static_cast<std::size_t>(written) != output.size()) {
                throw ArtifactError("LZ4 decompression failed or size mismatch");
            }
            return;
        }
#endif
        const std::size_t written = lz4_decompress_block_fallback(
            reinterpret_cast<const std::uint8_t*>(compressed.data()), compressed.size(),
            reinterpret_cast<std::uint8_t*>(output.data()), output.size());
        if (written != output.size()) {
            throw ArtifactError("LZ4 decompression size differs from expected length");
        }
        return;
    }
    throw ArtifactError("unsupported compression codec");
}

} // namespace ninfer::artifact
