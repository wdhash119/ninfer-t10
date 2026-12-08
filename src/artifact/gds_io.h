#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer::artifact {

// Optional GPUDirect Storage (cuFile) reader dynamically loaded from libcufile.so.0 on Linux.
// Controlled by NINFER_GDS environment variable:
//   - "auto" (default): enables cuFile only when true kernel P2P (/sys/module/nvidia_fs) is active.
//   - "on" / "compat": enables cuFile even in compatibility mode (useful for validation/testing).
//   - "off" / "0": disables cuFile completely.
class GdsContext {
public:
    GdsContext();
    ~GdsContext();
    GdsContext(const GdsContext&)            = delete;
    GdsContext& operator=(const GdsContext&) = delete;

    [[nodiscard]] bool available() const noexcept;
    [[nodiscard]] bool kernel_p2p_active() const noexcept;

    // Reads `bytes` from O_DIRECT POSIX `fd` at `file_offset` directly into GPU device pointer
    // `device_ptr` (which must belong to the active CUDA device). Returns true on success;
    // returns false to signal graceful fallback to Host-staged H2D upload.
    [[nodiscard]] bool read_to_device(int fd, std::uint64_t file_offset, void* device_ptr,
                                      std::size_t bytes) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::artifact
