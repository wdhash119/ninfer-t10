#include "models/qwen4_exp/shared_kv.h"

#include "core/device_launch.h"
#include "ninfer/request.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ninfer::models::qwen4_exp {
namespace {

constexpr std::int32_t kEmptyFrame = -1;

void mix(std::uint64_t& hash, std::uint64_t value) {
    for (unsigned byte = 0; byte < 8; ++byte) {
        hash ^= static_cast<std::uint8_t>(value >> (byte * 8));
        hash *= 1099511628211ULL;
    }
}

} // namespace

std::size_t SharedKVPrefixHash::operator()(const SharedKVPrefix& prefix) const noexcept {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto token : prefix.tokens) { mix(hash, static_cast<std::uint32_t>(token)); }
    for (const auto& mark : prefix.media) {
        mix(hash, mark.begin);
        mix(hash, mark.count);
        mix(hash, mark.key);
    }
    return static_cast<std::size_t>(hash);
}

SharedKVPool::SharedKVPool(std::uint32_t capacity_frames) : capacity_(capacity_frames) {
    if (capacity_ == 0) { throw std::invalid_argument("Qwen4Exp shared KV capacity must be nonzero"); }
    frames_.resize(capacity_);
    free_.reserve(capacity_);
    for (std::uint32_t index = capacity_; index-- > 0;) { free_.push_back(index); }
}

SharedKVPool::Stats SharedKVPool::stats() const noexcept {
    Stats out{.capacity = capacity_, .used = capacity_ - static_cast<std::uint32_t>(free_.size()),
              .prefixes = published_.size()};
    for (const auto& frame : frames_) {
        if (frame.references > 1) { ++out.shared; }
    }
    return out;
}

std::int32_t SharedKVPool::allocate_frame() {
    if (free_.empty()) {
        throw RequestError(RequestErrorKind::Overloaded,
            "Qwen4Exp shared KV capacity is exhausted; another session must release pages, or "
            "--kv-capacity must be increased");
    }
    const auto frame = free_.back();
    free_.pop_back();
    auto& slot = frames_.at(frame);
    if (slot.references != 0) { throw std::logic_error("Qwen4Exp free KV frame is still referenced"); }
    slot.references = 1;
    return frame;
}

void SharedKVPool::retain(std::int32_t frame) {
    auto& slot = frames_.at(frame);
    if (slot.references == 0) { throw std::logic_error("Qwen4Exp cannot retain a free KV frame"); }
    if (slot.references == std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("Qwen4Exp shared KV reference count overflow");
    }
    ++slot.references;
}

void SharedKVPool::release(std::int32_t frame) {
    auto& slot = frames_.at(frame);
    if (slot.references == 0) { throw std::logic_error("Qwen4Exp shared KV reference underflow"); }
    if (--slot.references == 0) { free_.push_back(frame); }
}

void SharedKVPool::upload(SharedKVPageTable& table, cudaStream_t stream) {
    const auto bytes = table.frames.size() * sizeof(std::int32_t);
    if (table.staging == nullptr) { table.staging = std::make_unique<PinnedHostBuffer>(bytes); }
    std::memcpy(table.staging->data(), table.frames.data(), bytes);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    CUDA_CHECK(cudaMemcpyAsync(table.device.p, table.staging->data(), bytes,
                               cudaMemcpyHostToDevice, stream));
    if (status == cudaStreamCaptureStatusNone) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
}

void SharedKVPool::check_table(const SharedKVPageTable& table, std::uint32_t last_page) const {
    if (table.frames.size() != table.shared.size() || last_page > table.frames.size()) {
        throw std::invalid_argument("Qwen4Exp logical KV page range exceeds its sequence table");
    }
}

std::shared_ptr<SharedKVPageTable> SharedKVPool::make_table(std::uint32_t logical_pages) {
    if (logical_pages == 0) { throw std::invalid_argument("Qwen4Exp sequence needs KV pages"); }
    auto table = std::make_shared<SharedKVPageTable>();
    table->frames.assign(logical_pages, kEmptyFrame);
    table->shared.assign(logical_pages, false);
    table->device = DeviceBuffer(static_cast<std::uint64_t>(logical_pages) * sizeof(std::int32_t));
    upload(*table);
    return table;
}

void SharedKVPool::reset_table(SharedKVPageTable& table) {
    for (const auto frame : table.frames) {
        if (frame >= 0) { release(frame); }
    }
    std::fill(table.frames.begin(), table.frames.end(), kEmptyFrame);
    std::fill(table.shared.begin(), table.shared.end(), false);
    upload(table);
}

bool SharedKVPool::can_prepare_write(const SharedKVPageTable& table,
                                     std::uint32_t first_token,
                                     std::uint32_t token_count) const {
    if (token_count == 0) { return true; }
    const auto first = first_token / 64;
    const auto last = (static_cast<std::uint64_t>(first_token) + token_count + 63) / 64;
    check_table(table, last);
    std::uint32_t needed = 0;
    for (std::uint32_t page = first; page < last; ++page) {
        if (table.frames[page] < 0 || table.shared[page]) { ++needed; }
    }
    return needed <= free_.size();
}

void SharedKVPool::prepare_write(SharedKVPageTable& table, std::uint32_t first_token,
                                 std::uint32_t token_count, const CopyFrame& copy_frame,
                                 cudaStream_t stream) {
    if (token_count == 0) { return; }
    const auto first = first_token / 64;
    const auto last = (static_cast<std::uint64_t>(first_token) + token_count + 63) / 64;
    check_table(table, last);
    for (std::uint32_t page = first; page < last; ++page) {
        auto& mapped = table.frames[page];
        if (mapped < 0) {
            mapped = allocate_frame();
            table.shared[page] = false;
            continue;
        }
        if (!table.shared[page]) { continue; }
        const auto replacement = allocate_frame();
        if (copy_frame) { copy_frame(replacement, mapped); }
        release(mapped);
        mapped = replacement;
        table.shared[page] = false;
    }
    upload(table, stream);
}

void SharedKVPool::publish(SharedKVPageTable& table, const SharedKVPrefix& prefix) {
    const std::uint32_t complete = prefix.tokens.size() / 64;
    check_table(table, complete);
    for (std::uint32_t page = 0; page < complete; ++page) {
        if (table.frames[page] < 0) {
            return; // an optional optimization: this image still restores through the host store
        }
    }
    const auto old = published_.find(prefix);
    if (old != published_.end()) {
        const auto current = SharedKVFrameList(table.frames.begin(), table.frames.begin() + complete);
        if (old->second.frames == current) { return; }
        for (const auto frame : old->second.frames) { release(frame); }
        published_.erase(old);
    }
    Published next;
    next.frames.reserve(complete);
    for (std::uint32_t page = 0; page < complete; ++page) {
        const auto frame = table.frames[page];
        retain(frame); // the published identity owns one reference of its own
        next.frames.push_back(frame);
        table.shared[page] = true;
    }
    published_.emplace(prefix, std::move(next));
}

bool SharedKVPool::attach(SharedKVPageTable& table, const SharedKVPrefix& prefix,
                          std::uint32_t position) {
    const auto pages = (static_cast<std::uint64_t>(position) + 63) / 64;
    check_table(table, pages);
    reset_table(table);
    const auto found = published_.find(prefix);
    const auto complete = found == published_.end()
                              ? 0
                              : std::min<std::uint32_t>(prefix.tokens.size() / 64,
                                                        found->second.frames.size());
    for (std::uint32_t page = 0; page < complete; ++page) {
        const auto frame = found->second.frames[page];
        retain(frame);
        table.frames[page] = frame;
        table.shared[page] = true;
    }
    for (std::uint32_t page = complete; page < pages; ++page) {
        table.frames[page] = allocate_frame();
        table.shared[page] = false;
    }
    upload(table);
    return found != published_.end();
}

void SharedKVPool::unpublish(const SharedKVPrefix& prefix) {
    const auto found = published_.find(prefix);
    if (found == published_.end()) { return; }
    for (const auto frame : found->second.frames) { release(frame); }
    published_.erase(found);
}

} // namespace ninfer::models::qwen4_exp
