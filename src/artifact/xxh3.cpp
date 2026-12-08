#include "artifact/xxh3.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace ninfer::artifact {
namespace {

constexpr std::uint32_t kPrime32_1 = 0x9E3779B1U;
constexpr std::uint32_t kPrime32_2 = 0x85EBCA77U;
constexpr std::uint32_t kPrime32_3 = 0xC2B2AE3DU;

constexpr std::uint64_t kPrime64_1 = 0x9E3779B185EBCA87ULL;
constexpr std::uint64_t kPrime64_2 = 0xC2B2AE3D27D4EB4FULL;
constexpr std::uint64_t kPrime64_3 = 0x165667B19E3779F9ULL;
constexpr std::uint64_t kPrime64_4 = 0x85EBCA77C2B2AE63ULL;
constexpr std::uint64_t kPrime64_5 = 0x27D4EB2F165667C5ULL;

constexpr std::uint64_t kPrimeMx1 = 0x165667919E3779F9ULL;
constexpr std::uint64_t kPrimeMx2 = 0x9FB21C651E98DF25ULL;

// Standard XXH3 default secret (192 bytes, identical to xxhash.h XXH3_kSecret).
alignas(64) constexpr std::uint8_t kSecret[192] = {
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
    0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
    0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
    0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
    0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
};

constexpr std::size_t kStripeLen            = 64;
constexpr std::size_t kAccCount             = 8;
constexpr std::size_t kSecretConsumeRate    = 8;
constexpr std::size_t kSecretSize           = sizeof(kSecret);
constexpr std::size_t kStripesPerBlock      = (kSecretSize - kStripeLen) / kSecretConsumeRate; // 16
constexpr std::size_t kSecretLastAccStart   = 7;
constexpr std::size_t kSecretMergeAccsStart = 11;
constexpr std::size_t kMidSizeMax           = 240;
constexpr std::size_t kMidSizeStartOffset   = 3;
constexpr std::size_t kMidSizeLastOffset    = 17;

inline std::uint32_t bswap32(std::uint32_t v) noexcept {
    return ((v & 0x000000FFU) << 24U) | ((v & 0x0000FF00U) << 8U) |
           ((v & 0x00FF0000U) >> 8U) | ((v & 0xFF000000U) >> 24U);
}

inline std::uint64_t bswap64(std::uint64_t v) noexcept {
    return ((v & 0x00000000000000FFULL) << 56U) | ((v & 0x000000000000FF00ULL) << 40U) |
           ((v & 0x0000000000FF0000ULL) << 24U) | ((v & 0x00000000FF000000ULL) << 8U) |
           ((v & 0x000000FF00000000ULL) >> 8U) | ((v & 0x0000FF0000000000ULL) >> 24U) |
           ((v & 0x00FF000000000000ULL) >> 40U) | ((v & 0xFF00000000000000ULL) >> 56U);
}

inline std::uint32_t load_u32(const std::uint8_t* p) noexcept {
    std::uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    if constexpr (std::endian::native == std::endian::big) { v = bswap32(v); }
    return v;
}

inline std::uint64_t load_u64(const std::uint8_t* p) noexcept {
    std::uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    if constexpr (std::endian::native == std::endian::big) { v = bswap64(v); }
    return v;
}

inline std::uint64_t xorshift64(std::uint64_t v, int shift) noexcept { return v ^ (v >> shift); }

inline std::uint64_t mult32_to_64(std::uint32_t a, std::uint32_t b) noexcept {
    return static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b);
}

inline std::uint64_t mul128_fold64(std::uint64_t lhs, std::uint64_t rhs) noexcept {
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 prod = static_cast<unsigned __int128>(lhs) * rhs;
    return static_cast<std::uint64_t>(prod) ^ static_cast<std::uint64_t>(prod >> 64U);
#else
    const std::uint64_t lo_lo = mult32_to_64(static_cast<std::uint32_t>(lhs),
                                             static_cast<std::uint32_t>(rhs));
    const std::uint64_t hi_lo = mult32_to_64(static_cast<std::uint32_t>(lhs >> 32U),
                                             static_cast<std::uint32_t>(rhs));
    const std::uint64_t lo_hi = mult32_to_64(static_cast<std::uint32_t>(lhs),
                                             static_cast<std::uint32_t>(rhs >> 32U));
    const std::uint64_t hi_hi = mult32_to_64(static_cast<std::uint32_t>(lhs >> 32U),
                                             static_cast<std::uint32_t>(rhs >> 32U));
    const std::uint64_t cross = (lo_lo >> 32U) + (hi_lo & 0xFFFFFFFFULL) + lo_hi;
    const std::uint64_t upper = (hi_lo >> 32U) + (cross >> 32U) + hi_hi;
    const std::uint64_t lower = (cross << 32U) | (lo_lo & 0xFFFFFFFFULL);
    return lower ^ upper;
#endif
}

inline std::uint64_t rrmxmx(std::uint64_t h, std::uint64_t len) noexcept {
    h ^= std::rotl(h, 49) ^ std::rotl(h, 24);
    h *= kPrimeMx2;
    h ^= (h >> 35U) + len;
    h *= kPrimeMx2;
    return xorshift64(h, 28);
}

inline std::uint64_t avalanche(std::uint64_t h) noexcept {
    h = xorshift64(h, 37);
    h *= kPrimeMx1;
    h = xorshift64(h, 32);
    return h;
}

inline std::uint64_t avalanche_xxh64(std::uint64_t h) noexcept {
    h ^= h >> 33U;
    h *= kPrime64_2;
    h ^= h >> 29U;
    h *= kPrime64_3;
    h ^= h >> 32U;
    return h;
}

inline std::uint64_t mix16b(const std::uint8_t* input, const std::uint8_t* secret) noexcept {
    const std::uint64_t lo = load_u64(input);
    const std::uint64_t hi = load_u64(input + 8);
    return mul128_fold64(lo ^ load_u64(secret), hi ^ load_u64(secret + 8));
}

inline std::uint64_t len_1to3(const std::uint8_t* input, std::size_t len) noexcept {
    const std::uint8_t c1 = input[0];
    const std::uint8_t c2 = input[len >> 1U];
    const std::uint8_t c3 = input[len - 1];
    const std::uint32_t combined =
        (static_cast<std::uint32_t>(c1) << 16U) | (static_cast<std::uint32_t>(c2) << 24U) |
        (static_cast<std::uint32_t>(c3) << 0U) | (static_cast<std::uint32_t>(len) << 8U);
    const std::uint64_t bitflip = static_cast<std::uint64_t>(load_u32(kSecret) ^ load_u32(kSecret + 4));
    return avalanche_xxh64(static_cast<std::uint64_t>(combined) ^ bitflip);
}

inline std::uint64_t len_4to8(const std::uint8_t* input, std::size_t len) noexcept {
    const std::uint32_t lo = load_u32(input);
    const std::uint32_t hi = load_u32(input + len - 4);
    const std::uint64_t bitflip = load_u64(kSecret + 8) ^ load_u64(kSecret + 16);
    const std::uint64_t input64 = static_cast<std::uint64_t>(hi) + (static_cast<std::uint64_t>(lo) << 32U);
    return rrmxmx(input64 ^ bitflip, len);
}

inline std::uint64_t len_9to16(const std::uint8_t* input, std::size_t len) noexcept {
    const std::uint64_t bitflip1 = load_u64(kSecret + 24) ^ load_u64(kSecret + 32);
    const std::uint64_t bitflip2 = load_u64(kSecret + 40) ^ load_u64(kSecret + 48);
    const std::uint64_t lo       = load_u64(input) ^ bitflip1;
    const std::uint64_t hi       = load_u64(input + len - 8) ^ bitflip2;
    const std::uint64_t acc =
        static_cast<std::uint64_t>(len) + bswap64(lo) + hi + mul128_fold64(lo, hi);
    return avalanche(acc);
}

inline std::uint64_t len_0to16(const std::uint8_t* input, std::size_t len) noexcept {
    if (len > 8) { return len_9to16(input, len); }
    if (len >= 4) { return len_4to8(input, len); }
    if (len > 0) { return len_1to3(input, len); }
    return avalanche_xxh64(load_u64(kSecret + 56) ^ load_u64(kSecret + 64));
}

inline std::uint64_t len_17to128(const std::uint8_t* input, std::size_t len) noexcept {
    std::uint64_t acc = static_cast<std::uint64_t>(len) * kPrime64_1;
    if (len > 32) {
        if (len > 64) {
            if (len > 96) {
                acc += mix16b(input + 48, kSecret + 96);
                acc += mix16b(input + len - 64, kSecret + 112);
            }
            acc += mix16b(input + 32, kSecret + 64);
            acc += mix16b(input + len - 48, kSecret + 80);
        }
        acc += mix16b(input + 16, kSecret + 32);
        acc += mix16b(input + len - 32, kSecret + 48);
    }
    acc += mix16b(input + 0, kSecret + 0);
    acc += mix16b(input + len - 16, kSecret + 16);
    return avalanche(acc);
}

inline std::uint64_t len_129to240(const std::uint8_t* input, std::size_t len) noexcept {
    std::uint64_t acc = static_cast<std::uint64_t>(len) * kPrime64_1;
    const std::size_t nb_rounds = len / 16;
    for (std::size_t i = 0; i < 8; ++i) {
        acc += mix16b(input + 16 * i, kSecret + 16 * i);
    }
    acc = avalanche(acc);
    for (std::size_t i = 8; i < nb_rounds; ++i) {
        acc += mix16b(input + 16 * i, kSecret + 16 * (i - 8) + kMidSizeStartOffset);
    }
    acc += mix16b(input + len - 16, kSecret + 136 - kMidSizeLastOffset);
    return avalanche(acc);
}

inline void init_acc(std::uint64_t acc[kAccCount]) noexcept {
    acc[0] = kPrime32_3;
    acc[1] = kPrime64_1;
    acc[2] = kPrime64_2;
    acc[3] = kPrime64_3;
    acc[4] = kPrime64_4;
    acc[5] = kPrime32_2;
    acc[6] = kPrime64_5;
    acc[7] = kPrime32_1;
}

inline void accumulate_512(std::uint64_t acc[kAccCount], const std::uint8_t* input,
                           const std::uint8_t* secret) noexcept {
    for (std::size_t i = 0; i < kAccCount; ++i) {
        const std::uint64_t data_val = load_u64(input + 8 * i);
        const std::uint64_t data_key = data_val ^ load_u64(secret + 8 * i);
        acc[i ^ 1U] += data_val;
        acc[i] += mult32_to_64(static_cast<std::uint32_t>(data_key & 0xFFFFFFFFULL),
                               static_cast<std::uint32_t>(data_key >> 32U));
    }
}

inline void scramble_acc(std::uint64_t acc[kAccCount], const std::uint8_t* secret) noexcept {
    for (std::size_t i = 0; i < kAccCount; ++i) {
        acc[i] = xorshift64(acc[i], 47);
        acc[i] ^= load_u64(secret + 8 * i);
        acc[i] *= kPrime32_1;
    }
}

inline std::uint64_t merge_accs(const std::uint64_t acc[kAccCount], const std::uint8_t* secret,
                                std::uint64_t start) noexcept {
    std::uint64_t result = start;
    for (std::size_t i = 0; i < 4; ++i) {
        result += mul128_fold64(acc[2 * i] ^ load_u64(secret + 16 * i),
                                acc[2 * i + 1] ^ load_u64(secret + 16 * i + 8));
    }
    return avalanche(result);
}

inline std::uint64_t hash_long(const std::uint8_t* input, std::size_t len) noexcept {
    alignas(64) std::uint64_t acc[kAccCount];
    init_acc(acc);
    const std::size_t block_len = kStripeLen * kStripesPerBlock; // 1024
    const std::size_t nb_blocks = (len - 1) / block_len;
    for (std::size_t b = 0; b < nb_blocks; ++b) {
        const std::uint8_t* block = input + b * block_len;
        for (std::size_t s = 0; s < kStripesPerBlock; ++s) {
            accumulate_512(acc, block + s * kStripeLen, kSecret + s * kSecretConsumeRate);
        }
        scramble_acc(acc, kSecret + kSecretSize - kStripeLen);
    }
    const std::size_t nb_stripes = ((len - 1) - (block_len * nb_blocks)) / kStripeLen;
    const std::uint8_t* tail     = input + nb_blocks * block_len;
    for (std::size_t s = 0; s < nb_stripes; ++s) {
        accumulate_512(acc, tail + s * kStripeLen, kSecret + s * kSecretConsumeRate);
    }
    accumulate_512(acc, input + len - kStripeLen, kSecret + kSecretSize - kStripeLen - kSecretLastAccStart);
    return merge_accs(acc, kSecret + kSecretMergeAccsStart,
                      static_cast<std::uint64_t>(len) * kPrime64_1);
}

} // namespace

std::uint64_t xxh3_64bits(const void* data, std::size_t len) noexcept {
    const auto* input = static_cast<const std::uint8_t*>(data);
    if (len <= 16) { return len_0to16(input, len); }
    if (len <= 128) { return len_17to128(input, len); }
    if (len <= kMidSizeMax) { return len_129to240(input, len); }
    return hash_long(input, len);
}

Xxh3Stream::Xxh3Stream() noexcept { init_acc(acc_); }

void Xxh3Stream::update(const void* data, std::size_t len) noexcept {
    if (len == 0) { return; }
    const auto* input = static_cast<const std::uint8_t*>(data);
    total_len_ += len;

    // While total_len_ <= kMidSizeMax, keep everything inside buffer_ (size 256 >= 240).
    if (!have_long_ && total_len_ <= kMidSizeMax) {
        std::memcpy(buffer_ + buffered_, input, len);
        buffered_ += len;
        return;
    }

    auto consume_stripe = [&](const std::uint8_t* stripe) {
        accumulate_512(acc_, stripe, kSecret + stripes_done_ * kSecretConsumeRate);
        ++stripes_done_;
        if (stripes_done_ == kStripesPerBlock) {
            scramble_acc(acc_, kSecret + kSecretSize - kStripeLen);
            stripes_done_ = 0;
        }
        std::memcpy(last_64_, stripe, kStripeLen);
    };

    if (!have_long_) {
        have_long_ = true;
        // Flush any full 64-byte stripes already in buffer_, keeping at least 1 byte pending
        // if input is empty, or filling with incoming bytes below.
        std::size_t offset = 0;
        while (buffered_ - offset > kStripeLen) {
            consume_stripe(buffer_ + offset);
            offset += kStripeLen;
        }
        if (offset > 0) {
            std::memmove(buffer_, buffer_ + offset, buffered_ - offset);
            buffered_ -= offset;
        }
    }

    // Keep strictly > 0 bytes unconsumed for the final overlapping last-64 stripe!
    if (buffered_ > 0) {
        const std::size_t need = (buffered_ < kStripeLen) ? (kStripeLen - buffered_) : 0;
        if (len <= need) {
            std::memcpy(buffer_ + buffered_, input, len);
            buffered_ += len;
            return;
        }
        if (need > 0) {
            std::memcpy(buffer_ + buffered_, input, need);
            buffered_ += need;
            input += need;
            len -= need;
        }
        // Now buffered_ == kStripeLen and len > 0, so buffer_ is guaranteed NOT to be the last byte.
        if (buffered_ == kStripeLen) {
            consume_stripe(buffer_);
            buffered_ = 0;
        }
    }

    while (len > kStripeLen) {
        consume_stripe(input);
        input += kStripeLen;
        len -= kStripeLen;
    }

    std::memcpy(buffer_, input, len);
    buffered_ = len;
}

std::uint64_t Xxh3Stream::digest() const noexcept {
    if (!have_long_) { return xxh3_64bits(buffer_, static_cast<std::size_t>(total_len_)); }
    alignas(64) std::uint64_t acc[kAccCount];
    std::memcpy(acc, acc_, sizeof(acc));
    // Assemble the final 64 bytes of the stream from last_64_ + buffer_[0..buffered_).
    std::uint8_t final_stripe[kStripeLen];
    if (buffered_ == kStripeLen) {
        std::memcpy(final_stripe, buffer_, kStripeLen);
    } else {
        const std::size_t from_prev = kStripeLen - buffered_;
        std::memcpy(final_stripe, last_64_ + buffered_, from_prev);
        std::memcpy(final_stripe + from_prev, buffer_, buffered_);
    }
    accumulate_512(acc, final_stripe, kSecret + kSecretSize - kStripeLen - kSecretLastAccStart);
    return merge_accs(acc, kSecret + kSecretMergeAccsStart, total_len_ * kPrime64_1);
}

std::string format_xxh3_hex(std::uint64_t value) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[static_cast<std::size_t>(i)] = kHex[value & 0xFULL];
        value >>= 4U;
    }
    return out;
}

std::optional<std::uint64_t> parse_xxh3_hex(std::string_view hex) noexcept {
    if (hex.size() != 16) { return std::nullopt; }
    std::uint64_t value = 0;
    for (const char ch : hex) {
        unsigned digit = 0;
        if (ch >= '0' && ch <= '9') {
            digit = static_cast<unsigned>(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
            digit = static_cast<unsigned>(ch - 'a' + 10);
        } else {
            return std::nullopt;
        }
        value = (value << 4U) | digit;
    }
    return value;
}

} // namespace ninfer::artifact
