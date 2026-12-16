#include "artifact/file_io.h"

#include "artifact/framing.h"
#include "artifact/schema.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#    if defined(__linux__)
#        include <linux/io_uring.h>
#        include <sys/mman.h>
#        include <sys/syscall.h>
#    endif
#endif

namespace ninfer::artifact {
namespace {

#ifdef _WIN32

[[noreturn]] void fail(const std::filesystem::path& path, const char* operation, DWORD error) {
    throw ArtifactError(path.string() + ": " + operation + ": Win32 error " +
                        std::to_string(static_cast<unsigned long>(error)));
}

HANDLE handle(void* value) noexcept { return static_cast<HANDLE>(value); }

constexpr DWORD kShareMode = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

struct EventHandle {
    HANDLE value = nullptr;
    ~EventHandle() {
        if (value != nullptr) { ::CloseHandle(value); }
    }
};

HANDLE thread_read_event(const std::filesystem::path& path) {
    thread_local EventHandle event;
    if (event.value == nullptr) {
        event.value = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (event.value == nullptr) { fail(path, "CreateEventW", ::GetLastError()); }
    } else if (!::ResetEvent(event.value)) {
        fail(path, "ResetEvent", ::GetLastError());
    }
    return event.value;
}

DWORD positional_read(HANDLE file, std::uint64_t offset, std::byte* destination, DWORD count,
                      const std::filesystem::path& path, const char* operation) {
    OVERLAPPED request{};
    request.Offset     = static_cast<DWORD>(offset & 0xffffffffULL);
    request.OffsetHigh = static_cast<DWORD>(offset >> 32U);
    request.hEvent     = thread_read_event(path);
    DWORD read         = 0;
    if (!::ReadFile(file, destination, count, &read, &request)) {
        const DWORD error = ::GetLastError();
        if (error == ERROR_HANDLE_EOF) { return 0; }
        if (error != ERROR_IO_PENDING) { fail(path, operation, error); }
        if (!::GetOverlappedResult(file, &request, &read, TRUE)) {
            const DWORD final_error = ::GetLastError();
            if (final_error == ERROR_HANDLE_EOF) { return 0; }
            fail(path, operation, final_error);
        }
    }
    return read;
}

#else

[[noreturn]] void fail(const std::filesystem::path& path, const char* operation) {
    throw ArtifactError(path.string() + ": " + operation + ": " + std::strerror(errno));
}

off_t file_offset(std::uint64_t offset) {
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
        throw ArtifactError("file offset exceeds positional I/O range");
    }
    return static_cast<off_t>(offset);
}

#    if defined(__linux__)

unsigned ring_load(unsigned* p) noexcept {
    return std::atomic_ref<unsigned>(*p).load(std::memory_order_acquire);
}
void ring_store(unsigned* p, unsigned v) noexcept {
    std::atomic_ref<unsigned>(*p).store(v, std::memory_order_release);
}

// Per-thread lightweight io_uring instance for direct async batch reads (no liburing dependency).
struct ThreadIoUring {
    static constexpr std::size_t kEntries = 64;
    int ring                              = -1;
    bool initialized                      = false;
    bool available                        = false;
    void* sq_map                          = MAP_FAILED;
    void* cq_map                          = MAP_FAILED;
    void* sqes_map                        = MAP_FAILED;
    std::size_t sq_bytes = 0, cq_bytes = 0, sqes_bytes = 0;
    unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
    unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_sqe* sqes = nullptr;
    io_uring_cqe* cqes = nullptr;

    ~ThreadIoUring() {
        if (sqes_map != MAP_FAILED) { ::munmap(sqes_map, sqes_bytes); }
        if (cq_map != MAP_FAILED && cq_map != sq_map) { ::munmap(cq_map, cq_bytes); }
        if (sq_map != MAP_FAILED) { ::munmap(sq_map, sq_bytes); }
        if (ring >= 0) { ::close(ring); }
    }

    bool ensure_open() noexcept {
        if (initialized) { return available; }
        initialized = true;
        io_uring_params params{};
        ring = static_cast<int>(::syscall(__NR_io_uring_setup, kEntries, &params));
        if (ring < 0) { return false; }
        sq_bytes   = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        cq_bytes   = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        const bool single = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single) { sq_bytes = std::max(sq_bytes, cq_bytes); }
        sq_map = ::mmap(nullptr, sq_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ring,
                        IORING_OFF_SQ_RING);
        if (sq_map == MAP_FAILED) {
            ::close(ring);
            ring = -1;
            return false;
        }
        cq_map = single ? sq_map
                        : ::mmap(nullptr, cq_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ring,
                                 IORING_OFF_CQ_RING);
        if (cq_map == MAP_FAILED) {
            ::munmap(sq_map, sq_bytes);
            sq_map = MAP_FAILED;
            ::close(ring);
            ring = -1;
            return false;
        }
        sqes_bytes = params.sq_entries * sizeof(io_uring_sqe);
        sqes_map = ::mmap(nullptr, sqes_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ring,
                          IORING_OFF_SQES);
        if (sqes_map == MAP_FAILED) {
            if (cq_map != sq_map) { ::munmap(cq_map, cq_bytes); }
            ::munmap(sq_map, sq_bytes);
            sq_map = cq_map = MAP_FAILED;
            ::close(ring);
            ring = -1;
            return false;
        }
        const auto ptr = [](void* base, unsigned off) {
            return reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(base) + off);
        };
        sq_head  = ptr(sq_map, params.sq_off.head);
        sq_tail  = ptr(sq_map, params.sq_off.tail);
        sq_mask  = ptr(sq_map, params.sq_off.ring_mask);
        sq_array = ptr(sq_map, params.sq_off.array);
        cq_head  = ptr(cq_map, params.cq_off.head);
        cq_tail  = ptr(cq_map, params.cq_off.tail);
        cq_mask  = ptr(cq_map, params.cq_off.ring_mask);
        sqes     = static_cast<io_uring_sqe*>(sqes_map);
        cqes     = reinterpret_cast<io_uring_cqe*>(static_cast<std::uint8_t*>(cq_map) +
                                                   params.cq_off.cqes);
        available = true;
        return true;
    }

    // Submits up to kEntries IORING_OP_READ operations for fd in a single io_uring_enter and
    // returns per-op byte counts (or throws ArtifactError on negative errno).
    bool submit_batch(int fd, std::span<const DirectReadOp> ops,
                      std::vector<std::size_t>& results, const std::filesystem::path& path) {
        if (!ensure_open()) { return false; }
        results.assign(ops.size(), 0);
        for (std::size_t base = 0; base < ops.size(); base += kEntries) {
            const std::size_t count = std::min(kEntries, ops.size() - base);
            unsigned tail           = ring_load(sq_tail);
            std::size_t active      = 0;
            for (std::size_t i = 0; i < count; ++i) {
                const auto& op = ops[base + i];
                if (op.destination.empty()) { continue; }
                const unsigned idx = tail & *sq_mask;
                auto& sqe          = sqes[idx];
                sqe                = {};
                sqe.opcode         = IORING_OP_READ;
                sqe.fd             = fd;
                sqe.off            = op.offset;
                sqe.addr           = reinterpret_cast<std::uintptr_t>(op.destination.data());
                sqe.len            = static_cast<std::uint32_t>(op.destination.size());
                sqe.user_data      = base + i;
                sq_array[idx]      = idx;
                ++tail;
                ++active;
            }
            if (active == 0) { continue; }
            ring_store(sq_tail, tail);
            std::size_t completed = 0;
            int first_error       = 0;
            while (completed < active) {
                const unsigned sq_h  = ring_load(sq_head);
                const unsigned to_sq = tail - sq_h;
                const unsigned need  = static_cast<unsigned>(active - completed);
                const long rc        = ::syscall(__NR_io_uring_enter, ring, to_sq, need,
                                                 IORING_ENTER_GETEVENTS, nullptr, 0);
                if (rc < 0 && errno != EINTR) {
                    if (errno == EOPNOTSUPP || errno == EINVAL) { return false; }
                    first_error = errno;
                    break;
                }
                unsigned cq_h        = ring_load(cq_head);
                const unsigned cq_t  = ring_load(cq_tail);
                while (cq_h != cq_t) {
                    const auto& cqe = cqes[cq_h & *cq_mask];
                    if (cqe.res < 0) {
                        if (first_error == 0) { first_error = -cqe.res; }
                    } else {
                        results[static_cast<std::size_t>(cqe.user_data)] =
                            static_cast<std::size_t>(cqe.res);
                    }
                    ++cq_h;
                    ++completed;
                }
                ring_store(cq_head, cq_h);
            }
            if (first_error != 0) {
                errno = first_error;
                fail(path, "io_uring direct read");
            }
        }
        return true;
    }
};

ThreadIoUring& thread_io_uring() {
    thread_local ThreadIoUring ring;
    return ring;
}

#    endif

#endif

} // namespace

#ifdef _WIN32

InputFile::InputFile(std::filesystem::path path, Access access) : path_(std::move(path)) {
    const HANDLE file =
        ::CreateFileW(path_.c_str(), GENERIC_READ, kShareMode, nullptr, OPEN_EXISTING,
                      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED |
                          (access == Access::Random ? FILE_FLAG_RANDOM_ACCESS : 0),
                      nullptr);
    if (file == INVALID_HANDLE_VALUE) { fail(path_, "CreateFileW", ::GetLastError()); }
    file_ = file;
    BY_HANDLE_FILE_INFORMATION information{};
    if (!::GetFileInformationByHandle(file, &information)) {
        const DWORD error = ::GetLastError();
        ::CloseHandle(file);
        file_ = nullptr;
        fail(path_, "GetFileInformationByHandle", error);
    }
    if ((information.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        ::CloseHandle(file);
        file_ = nullptr;
        throw ArtifactError(path_.string() + ": expected a regular file");
    }
    bytes_ = (static_cast<std::uint64_t>(information.nFileSizeHigh) << 32U) |
             information.nFileSizeLow;
}

InputFile::~InputFile() {
    if (direct_file_ != nullptr) { ::CloseHandle(handle(direct_file_)); }
    if (file_ != nullptr) { ::CloseHandle(handle(file_)); }
}

void InputFile::read_exact(std::uint64_t offset, std::span<std::byte> destination) const {
    if (offset > bytes_ || destination.size() > bytes_ - offset) {
        throw ArtifactError(path_.string() + ": read exceeds file length");
    }
    while (!destination.empty()) {
        const auto count =
            static_cast<DWORD>(std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024));
        const DWORD read =
            positional_read(handle(file_), offset, destination.data(), count, path_, "ReadFile");
        if (read == 0) { throw ArtifactError(path_.string() + ": unexpected EOF"); }
        offset += read;
        destination = destination.subspan(read);
    }
}

std::size_t InputFile::read_direct(std::uint64_t offset, std::span<std::byte> destination) const {
    if (offset % kPayloadAlignment || destination.size() % kPayloadAlignment ||
        reinterpret_cast<std::uintptr_t>(destination.data()) % kPayloadAlignment) {
        throw ArtifactError(path_.string() + ": unaligned direct read");
    }
    if (destination.empty()) { return 0; }
    std::unique_lock lock(direct_open_);
    if (direct_file_ == nullptr) {
        const HANDLE file = ::CreateFileW(
            path_.c_str(), GENERIC_READ, kShareMode, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED |
                FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr);
        if (file == INVALID_HANDLE_VALUE) { fail(path_, "CreateFileW direct", ::GetLastError()); }
        direct_file_ = file;
    }
    lock.unlock();
    constexpr std::size_t kMaximumRequest = 1ULL << 30U;
    std::size_t total                     = 0;
    while (total < destination.size()) {
        const auto count =
            static_cast<DWORD>(std::min<std::size_t>(destination.size() - total, kMaximumRequest));
        const DWORD read = positional_read(handle(direct_file_), offset + total,
                                           destination.data() + total, count, path_,
                                           "direct ReadFile");
        total += read;
        if (read != count) { break; }
    }
    return total;
}

std::vector<std::size_t>
InputFile::read_direct_batch(std::span<const DirectReadOp> ops) const {
    std::vector<std::size_t> out;
    out.reserve(ops.size());
    for (const auto& op : ops) { out.push_back(read_direct(op.offset, op.destination)); }
    return out;
}

#else

InputFile::InputFile(std::filesystem::path path, Access access) : path_(std::move(path)) {
    fd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) { fail(path_, "open"); }

    struct stat status {};

    if (::fstat(fd_, &status) != 0) {
        const auto error = errno;
        ::close(fd_);
        fd_   = -1;
        errno = error;
        fail(path_, "fstat");
    }
    if (status.st_size < 0 || !S_ISREG(status.st_mode)) {
        ::close(fd_);
        fd_ = -1;
        throw ArtifactError(path_.string() + ": expected a regular file");
    }
#    ifdef POSIX_FADV_RANDOM
    if (access == Access::Random) { (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM); }
#    else
    (void)access;
#    endif
    bytes_ = static_cast<std::uint64_t>(status.st_size);
}

InputFile::~InputFile() {
    if (direct_fd_ >= 0) { ::close(direct_fd_); }
    if (fd_ >= 0) { ::close(fd_); }
}

int InputFile::direct_fd() const {
    const std::lock_guard lock(direct_open_);
    if (direct_fd_ < 0) {
        int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd >= 0) {
            direct_is_o_direct_ = true;
        } else if (errno == EINVAL) {
            fd                  = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
            direct_is_o_direct_ = false;
        }
        if (fd < 0) { fail(path_, "open direct"); }
        direct_fd_ = fd;
    }
    return direct_fd_;
}

void InputFile::read_exact(std::uint64_t offset, std::span<std::byte> destination) const {
    if (offset > bytes_ || destination.size() > bytes_ - offset) {
        throw ArtifactError(path_.string() + ": read exceeds file length");
    }
    while (!destination.empty()) {
        const auto count = std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024);
        const auto read  = ::pread(fd_, destination.data(), count, file_offset(offset));
        if (read < 0) {
            if (errno == EINTR) { continue; }
            fail(path_, "pread");
        }
        if (!read) { throw ArtifactError(path_.string() + ": unexpected EOF"); }
        offset += static_cast<std::uint64_t>(read);
        destination = destination.subspan(static_cast<std::size_t>(read));
    }
}

std::size_t InputFile::read_direct(std::uint64_t offset, std::span<std::byte> destination) const {
    if (offset % kPayloadAlignment || destination.size() % kPayloadAlignment ||
        reinterpret_cast<std::uintptr_t>(destination.data()) % kPayloadAlignment ||
        destination.size() > static_cast<std::size_t>(std::numeric_limits<ssize_t>::max())) {
        throw ArtifactError(path_.string() + ": unaligned or oversized direct read");
    }
    if (destination.empty()) { return 0; }
    const int fd = direct_fd();
#    if defined(__linux__)
    // Fan out large direct reads (>= 8 MiB) across 4 MiB io_uring SQEs to keep NVMe QD high.
    constexpr std::size_t kUringSplitThreshold = 8ULL << 20;
    constexpr std::size_t kUringChunkBytes     = 4ULL << 20;
    if (destination.size() >= kUringSplitThreshold && offset < bytes_ &&
        destination.size() <= (1ULL << 30)) {
        const std::uint64_t avail_aligned =
            align_up(std::min<std::uint64_t>(destination.size(), bytes_ - offset),
                     kPayloadAlignment, "direct read length");
        const std::size_t total_req =
            static_cast<std::size_t>(std::min<std::uint64_t>(destination.size(), avail_aligned));
        std::vector<DirectReadOp> chunks;
        for (std::size_t pos = 0; pos < total_req; pos += kUringChunkBytes) {
            const std::size_t len = std::min(kUringChunkBytes, total_req - pos);
            chunks.push_back({offset + pos, destination.subspan(pos, len)});
        }
        std::vector<std::size_t> got;
        if (thread_io_uring().submit_batch(fd, chunks, got, path_)) {
            std::size_t total = 0;
            for (std::size_t i = 0; i < chunks.size(); ++i) {
                total += got[i];
                if (got[i] < chunks[i].destination.size()) { break; }
            }
            return total;
        }
    }
#    endif
    ssize_t read;
    do {
        read = ::pread(fd, destination.data(), destination.size(), file_offset(offset));
    } while (read < 0 && errno == EINTR);
    if (read < 0) { fail(path_, "direct pread"); }
    return static_cast<std::size_t>(read);
}

std::vector<std::size_t>
InputFile::read_direct_batch(std::span<const DirectReadOp> ops) const {
    for (const auto& op : ops) {
        if (op.offset % kPayloadAlignment || op.destination.size() % kPayloadAlignment ||
            reinterpret_cast<std::uintptr_t>(op.destination.data()) % kPayloadAlignment ||
            op.destination.size() > (1ULL << 30)) {
            throw ArtifactError(path_.string() + ": unaligned or oversized batch direct read");
        }
    }
    const int fd = direct_fd();
    std::vector<std::size_t> results;
#    if defined(__linux__)
    if (ops.size() > 1 && thread_io_uring().submit_batch(fd, ops, results, path_)) {
        return results;
    }
#    endif
    results.reserve(ops.size());
    for (const auto& op : ops) { results.push_back(read_direct(op.offset, op.destination)); }
    return results;
}

#endif

} // namespace ninfer::artifact
