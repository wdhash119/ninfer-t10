#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>
#include <vector>

namespace ninfer::artifact {

struct DirectReadOp {
    std::uint64_t offset = 0;
    std::span<std::byte> destination;
};

// Direct reads require aligned offsets and buffers. A short final direct block is allowed;
// read_exact always requires the complete requested byte range. Both may run on several threads
// at once. On Linux, large direct reads and batch reads use io_uring (with transparent fallback
// to pread when io_uring is unavailable).
class InputFile {
public:
    enum class Access { Normal, Random };
    explicit InputFile(std::filesystem::path path, Access access = Access::Normal);
    ~InputFile();
    InputFile(const InputFile&)            = delete;
    InputFile& operator=(const InputFile&) = delete;

    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    void read_exact(std::uint64_t offset, std::span<std::byte> destination) const;
    [[nodiscard]] std::size_t read_direct(std::uint64_t offset,
                                          std::span<std::byte> destination) const;
    [[nodiscard]] std::vector<std::size_t>
    read_direct_batch(std::span<const DirectReadOp> ops) const;

#ifndef _WIN32
    // Opens (if needed) and returns the O_DIRECT file descriptor (or buffered fd on filesystems
    // without O_DIRECT) for GPUDirect Storage / io_uring integrations.
    [[nodiscard]] int direct_fd() const;
    [[nodiscard]] bool is_o_direct() const noexcept { return direct_is_o_direct_; }
#endif

private:
    std::filesystem::path path_;
    mutable std::mutex direct_open_; // the direct handle opens on the first direct read
#ifdef _WIN32
    // Win32 HANDLEs, kept opaque so this header does not pull in <windows.h>.
    void* file_                = nullptr;
    mutable void* direct_file_ = nullptr;
#else
    int fd_                          = -1;
    mutable int direct_fd_           = -1;
    mutable bool direct_is_o_direct_ = false;
#endif
    std::uint64_t bytes_ = 0;
};

} // namespace ninfer::artifact
