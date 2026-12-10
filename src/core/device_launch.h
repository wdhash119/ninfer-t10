#pragma once

// What a kernel launch needs from the device layer: the CUDA error check, the dynamic shared memory
// limit and the launch facts Ops receive. core/device.h, which owns the device contexts, includes
// this header; a translation unit that only launches kernels includes this one, so an edit of the
// context types does not recompile it.

#include "device_shared_memory.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {

// Strict residency startup may retry an allocation failure, but must never classify an illegal
// access or another execution error as capacity pressure. Keep the CUDA status as typed data.
class CudaError : public std::runtime_error {
public:
    CudaError(cudaError_t status, std::string message)
        : std::runtime_error(std::move(message)), status_(status) {}
    [[nodiscard]] cudaError_t status() const noexcept { return status_; }
private:
    cudaError_t status_;
};

void cuda_check(cudaError_t err, const char* expr, const char* file, int line);

#define CUDA_CHECK(expr) ::ninfer::cuda_check((expr), #expr, __FILE__, __LINE__)

// Non-owning execution facts passed to Ops whose launch policy depends on physical device
// capacity. DeviceContext remains the owner and authoritative source of both values.
struct DeviceExecutionView {
    cudaStream_t stream               = nullptr;
    std::int32_t multiprocessor_count = 0;
};

} // namespace ninfer
