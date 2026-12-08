#pragma once

#include "core/file_read_queue.h"
#include "models/qwen4_exp/read_pool.h"
#include "ninfer/model_enums.h"
#include "ninfer/observability/resources.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::models::qwen4_exp {

struct NgramTableSegment {
    std::filesystem::path path;
    std::uint64_t file_offset = 0;
    std::uint64_t bytes       = 0;
};

// Optional hot-clustered tiered mixed-precision storage layout:
// Frequent logical rows are physically clustered at the front of the file in `hot_row_bytes`
// (e.g. Q8_0, 136 B, 4 KiB block-packed with zero page splits); remaining long-tail rows follow
// in `cold_row_bytes` (e.g. IQ4_NL, 72 B, 4 KiB block-packed). Staged rows carry a 2-byte header
// ([tier_tag, 0]) followed by the tier's payload bytes.
struct NgramTieredLayout {
    bool enabled                   = false;
    std::uint64_t hot_rows         = 0;
    std::uint64_t cold_rows        = 0;
    std::uint32_t hot_row_bytes    = 0;
    std::uint32_t cold_row_bytes   = 0;
    std::uint32_t hot_block_bytes  = 0; // 0 = tightly packed; >0 = block-packed aligned pages
    std::uint32_t cold_block_bytes = 0;
    std::uint64_t hot_byte_offset  = 0;
    std::uint64_t cold_byte_offset = 0;
    std::uint64_t stored_bytes     = 0;
    std::vector<std::uint64_t> hot_bitmap; // ceil(rows/64) bitset marking hot logical rows
    std::vector<std::uint32_t> hot_perm;   // optional [hot_rows]: bitmap_rank -> physical hot slot
};

struct NgramTableLayout {
    std::vector<NgramTableSegment> segments;
    std::uint32_t row_bytes = 0; // staged row stride (or raw row bytes when flat)
    std::uint64_t rows      = 0;
    NgramTieredLayout tiered;
};

struct NgramReadOptions {
    NgramResidency residency = NgramResidency::Disk;
    NgramIo io               = NgramIo::Buffered;
    std::uint64_t budget_bytes = 0;
    std::vector<std::uint32_t> hot_rows;
    bool lock           = false;
    std::uint32_t depth = 64;
    bool dedupe         = true;
};

class NgramTableReader {
public:
    NgramTableReader(NgramTableLayout layout, const NgramReadOptions& options);
    ~NgramTableReader();
    NgramTableReader(const NgramTableReader&)            = delete;
    NgramTableReader& operator=(const NgramTableReader&) = delete;

    [[nodiscard]] const NgramTableLayout& layout() const noexcept { return layout_; }
    [[nodiscard]] const NgramReadOptions& options() const noexcept { return options_; }

    [[nodiscard]] std::uint64_t resident_rows() const noexcept {
        return resident_rows_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t resident_bytes() const noexcept;
    [[nodiscard]] const char* io_backend() const noexcept;
    [[nodiscard]] std::uint64_t hot_tier_hits() const noexcept {
        return hot_tier_hits_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t cold_tier_hits() const noexcept {
        return cold_tier_hits_.load(std::memory_order_relaxed);
    }

    void submit(std::span<const std::uint64_t> row_ids, std::span<std::uint8_t> out);
    void wait();

    [[nodiscard]] bool in_memory() const noexcept { return misses_.empty(); }
    void read_rows(std::span<const std::uint64_t> row_ids, std::span<std::uint8_t> out);

    void prefetch(std::span<const std::uint64_t> row_ids);
    static constexpr std::size_t kInlineHints = 256;
    void prefetch_deferred(std::span<const std::uint64_t> row_ids);
    static constexpr std::size_t kDeferredRows = 1 << 20;

    bool warm(std::uint64_t reserve_bytes);
    static constexpr std::uint64_t kWarmReserve = 8ULL << 30;

    [[nodiscard]] NgramTableStats counters() const;

private:
    struct File;
    class Memory;
    class RowCache;
    class Lookahead;
    class Hints;
    class Deferred;
    class Warmer;

    struct PhysicalRow {
        std::uint64_t table_offset = 0;
        std::uint32_t payload_bytes = 0;
        std::uint8_t tier          = 0; // 0 = hot (or flat), 1 = cold
    };

    [[nodiscard]] PhysicalRow resolve_row(std::uint64_t row) const noexcept;
    void read(std::uint64_t offset, std::uint8_t* destination, std::size_t bytes) const;
    void read_staged(std::uint64_t row, std::uint8_t* destination) const;
    void load(std::uint64_t first, std::uint64_t count, std::uint8_t* destination) const;
    void load_resident();
    void load_hot();
    [[nodiscard]] std::int64_t hot_slot(std::uint64_t row) const noexcept;
    [[nodiscard]] std::uint64_t stored_table_bytes() const noexcept;

    NgramTableLayout layout_;
    NgramReadOptions options_;
    std::vector<std::unique_ptr<File>> files_;
    std::vector<std::uint64_t> starts_;
    // Precomputed 512-row popcount prefix table for tiered.hot_bitmap (O(1) rank).
    std::vector<std::uint32_t> tier_blocks_;
    std::unique_ptr<Memory> resident_;
    std::unique_ptr<RowCache> cache_;
    mutable std::mutex cache_mutex_;
    std::atomic<std::uint64_t> resident_rows_{0};
    std::vector<std::uint64_t> hot_bits_;
    std::vector<std::uint32_t> hot_blocks_;
    std::unique_ptr<ReadPool> pool_;
    std::unique_ptr<FileReadQueue> queue_;
    std::vector<QueuedFileRead> reads_;
    std::unique_ptr<Lookahead> lookahead_;
    std::unique_ptr<Hints> hints_;

    std::vector<std::uint32_t> misses_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> copies_;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> order_, order_scratch_;
    std::vector<std::uint32_t> radix_counts_;
    std::vector<std::uint32_t> admissions_;
    std::span<const std::uint64_t> batch_ids_;
    std::span<std::uint8_t> batch_out_;
    std::chrono::steady_clock::time_point batch_start_;
    bool pending_ = false;

    std::atomic<std::uint64_t> rows_{0}, resident_hits_{0}, batches_{0}, latency_ns_{0};
    std::atomic<std::uint64_t> hot_tier_hits_{0}, cold_tier_hits_{0};
    std::array<std::atomic<std::uint64_t>, NgramTableStats::kLatencyBuckets> histogram_{};
    std::unique_ptr<Deferred> deferred_;
    std::unique_ptr<Warmer> warmer_;
};

} // namespace ninfer::models::qwen4_exp
