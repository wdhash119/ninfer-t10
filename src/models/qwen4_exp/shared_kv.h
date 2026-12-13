#pragma once

#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "ninfer/base.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

namespace ninfer::models::qwen4_exp {

using SharedKVFrameList = std::vector<std::int32_t>;
using SharedKVTokenList = std::vector<TokenId>;
using SharedKVFlags = std::vector<bool>;

// The media identity that accompanies a token prefix. It deliberately mirrors ContextMediaMark
// without making the model executor depend on the serving-layer context store.
struct SharedKVMediaMark {
    std::uint32_t begin = 0;
    std::uint32_t count = 0;
    std::uint64_t key = 0;

    friend bool operator==(const SharedKVMediaMark&, const SharedKVMediaMark&) = default;
};

using SharedKVMediaList = std::vector<SharedKVMediaMark>;

struct SharedKVPrefix {
    SharedKVTokenList tokens;
    SharedKVMediaList media;

    friend bool operator==(const SharedKVPrefix&, const SharedKVPrefix&) = default;
};

struct SharedKVPrefixHash {
    [[nodiscard]] std::size_t operator()(const SharedKVPrefix& prefix) const noexcept;
};

// One session's logical-to-physical page table. `shared[i]` means the page is an immutable,
// published prefix page: image loads skip it and the next write COWs it. The last, partial page
// of a restored image is deliberately private.
struct SharedKVPageTable {
    SharedKVFrameList frames;
    SharedKVFlags shared;
    DeviceBuffer device;
    std::unique_ptr<PinnedHostBuffer> staging;
};

// A rank-local allocator of QSA frames. Every frame names the same page index in every QSA layer
// on that rank, so one table serves all layers. The pool owns no CUDA stream: copy_frame callbacks
// are supplied by the executor and copy every plane of one frame on the caller's stream.
class SharedKVPool {
public:
    using CopyFrame = std::function<void(std::uint32_t destination, std::uint32_t source)>;

    struct Stats {
        std::uint32_t capacity = 0;
        std::uint32_t used = 0;
        std::uint32_t shared = 0;
        std::size_t prefixes = 0;
    };

    explicit SharedKVPool(std::uint32_t capacity_frames);

    [[nodiscard]] std::uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint32_t available_frames() const noexcept;
    [[nodiscard]] Stats stats() const noexcept;

    [[nodiscard]] std::shared_ptr<SharedKVPageTable> make_table(std::uint32_t logical_pages,
                                                                cudaStream_t stream = nullptr);
    void reset_table(SharedKVPageTable& table, cudaStream_t stream = nullptr);

    // Non-mutating admission check: empty and published pages this call would allocate/COW.
    [[nodiscard]] std::uint32_t frames_needed_for_write(const SharedKVPageTable& table,
                                                        std::uint32_t first_token,
                                                        std::uint32_t token_count) const;
    [[nodiscard]] bool can_prepare_write(const SharedKVPageTable& table,
                                         std::uint32_t first_token,
                                         std::uint32_t token_count) const;

    // Allocates empty pages and detaches every published page a write would touch. The callback
    // copies the old frame's contents across every QSA layer on this rank.
    void prepare_write(SharedKVPageTable& table, std::uint32_t first_token,
                       std::uint32_t token_count, const CopyFrame& copy_frame,
                       cudaStream_t stream = nullptr);

    // Publishes complete 64-token pages under the exact token+media identity. Publication adds a
    // registry reference independent of the publishing session's lifetime. The tail is private.
    void publish(SharedKVPageTable& table, const SharedKVPrefix& prefix);

    // Attaches as many published pages as exist, allocates a private tail, and returns whether the
    // exact prefix was registered. `position` is the full image position, including the tail.
    [[nodiscard]] bool attach(SharedKVPageTable& table, const SharedKVPrefix& prefix,
                              std::uint32_t position, cudaStream_t stream = nullptr);

    // Drops one published identity when its ContextImageStore image is replaced or evicted.
    void unpublish(const SharedKVPrefix& prefix);

private:
    struct Frame {
        std::uint32_t references     = 0;
        std::uint32_t published_refs = 0;
    };
    struct Published {
        SharedKVFrameList frames;
        std::list<SharedKVPrefix>::iterator lru_it;
    };

    [[nodiscard]] static bool is_reclaimable(const Frame& slot) noexcept {
        return slot.references > 0 && slot.references == slot.published_refs;
    }
    void update_reclaimable(const Frame& slot, bool was_reclaimable) noexcept;
    void evict_for(std::uint32_t needed);
    [[nodiscard]] std::int32_t allocate_frame();
    void retain(std::int32_t frame);
    void release(std::int32_t frame);
    void retain_published(std::int32_t frame);
    void release_published(std::int32_t frame);
    void upload(SharedKVPageTable& table, cudaStream_t stream = nullptr);
    void check_table(const SharedKVPageTable& table, std::uint32_t last_page) const;

    std::uint32_t capacity_    = 0;
    std::uint32_t reclaimable_ = 0;
    std::vector<Frame> frames_;
    SharedKVFrameList free_;
    std::list<SharedKVPrefix> lru_;
    std::unordered_map<SharedKVPrefix, Published, SharedKVPrefixHash> published_;
};

} // namespace ninfer::models::qwen4_exp
