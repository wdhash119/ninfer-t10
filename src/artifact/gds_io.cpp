#include "artifact/gds_io.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string_view>
#include <unordered_map>

#if defined(__linux__)
#    include <dlfcn.h>
#    include <sys/types.h>
#endif

namespace ninfer::artifact {

#if defined(__linux__)
namespace {

// Minimal ABI definitions matching NVIDIA CUDA <cufile.h> so we have zero compile-time dependency.
enum CUfileOpError : int { CU_FILE_SUCCESS = 0 };

struct CUfileError_t {
    CUfileOpError err;
    int cu_err;
};

enum CUfileFileHandleType : int { CU_FILE_HANDLE_TYPE_OPAQUE_FD = 1 };

union CUfileDescrHandle {
    int fd;
    void* handle;
};

struct CUfileDescr_t {
    CUfileFileHandleType type;
    CUfileDescrHandle handle;
    const void* fs_ops;
};

using CUfileHandle_t = void*;

struct CuFileApi {
    using DriverOpenFn     = CUfileError_t (*)();
    using DriverCloseFn    = CUfileError_t (*)();
    using HandleRegisterFn = CUfileError_t (*)(CUfileHandle_t*, CUfileDescr_t*);
    using HandleDeregFn    = void (*)(CUfileHandle_t);
    using BufRegisterFn    = CUfileError_t (*)(const void*, std::size_t, int);
    using BufDeregFn       = CUfileError_t (*)(const void*);
    using ReadFn           = ssize_t (*)(CUfileHandle_t, void*, std::size_t, off_t, off_t);

    DriverOpenFn driver_open         = nullptr;
    DriverCloseFn driver_close       = nullptr;
    HandleRegisterFn handle_register = nullptr;
    HandleDeregFn handle_deregister  = nullptr;
    BufRegisterFn buf_register       = nullptr;
    BufDeregFn buf_deregister        = nullptr;
    ReadFn read                      = nullptr;
    bool loaded                      = false;
    bool driver_ready                = false;

    CuFileApi() {
        void* lib = ::dlopen("libcufile.so.0", RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) { lib = ::dlopen("libcufile.so", RTLD_LAZY | RTLD_LOCAL); }
        if (lib == nullptr) { return; }
        driver_open     = reinterpret_cast<DriverOpenFn>(::dlsym(lib, "cuFileDriverOpen"));
        driver_close    = reinterpret_cast<DriverCloseFn>(::dlsym(lib, "cuFileDriverClose"));
        handle_register = reinterpret_cast<HandleRegisterFn>(::dlsym(lib, "cuFileHandleRegister"));
        handle_deregister =
            reinterpret_cast<HandleDeregFn>(::dlsym(lib, "cuFileHandleDeregister"));
        buf_register   = reinterpret_cast<BufRegisterFn>(::dlsym(lib, "cuFileBufRegister"));
        buf_deregister = reinterpret_cast<BufDeregFn>(::dlsym(lib, "cuFileBufDeregister"));
        read           = reinterpret_cast<ReadFn>(::dlsym(lib, "cuFileRead"));
        loaded = driver_open && driver_close && handle_register && handle_deregister &&
                 buf_register && buf_deregister && read;
    }

    bool ensure_driver_open() {
        static std::mutex mu;
        const std::lock_guard lock(mu);
        if (!loaded) { return false; }
        if (driver_ready) { return true; }
        const CUfileError_t st = driver_open();
        driver_ready           = (st.err == CU_FILE_SUCCESS);
        return driver_ready;
    }
};

CuFileApi& cufile_api() {
    static CuFileApi api;
    return api;
}

bool detect_nvidia_fs() noexcept {
    std::error_code ec;
    return std::filesystem::exists("/sys/module/nvidia_fs", ec);
}

enum class GdsMode { Off, Auto, Force };

GdsMode parse_gds_mode() noexcept {
    const char* env = std::getenv("NINFER_GDS");
    if (env == nullptr || env[0] == '\0') { return GdsMode::Auto; }
    const std::string_view v(env);
    if (v == "0" || v == "off" || v == "OFF" || v == "false") { return GdsMode::Off; }
    if (v == "1" || v == "on" || v == "ON" || v == "compat" || v == "COMPAT" || v == "true") {
        return GdsMode::Force;
    }
    return GdsMode::Auto;
}

} // namespace
#endif

struct GdsContext::Impl {
    bool active     = false;
    bool kernel_p2p = false;
#if defined(__linux__)
    mutable std::mutex mutex;
    mutable std::unordered_map<int, CUfileHandle_t> handles;
#endif

    Impl() {
#if defined(__linux__)
        const GdsMode mode = parse_gds_mode();
        if (mode == GdsMode::Off) { return; }
        kernel_p2p = detect_nvidia_fs();
        if (mode == GdsMode::Auto && !kernel_p2p) { return; }
        active = cufile_api().ensure_driver_open();
#endif
    }

    ~Impl() {
#if defined(__linux__)
        if (!active) { return; }
        auto& api = cufile_api();
        for (const auto& [fd, handle] : handles) {
            (void)fd;
            if (handle != nullptr) { api.handle_deregister(handle); }
        }
#endif
    }
};

GdsContext::GdsContext() : impl_(std::make_unique<Impl>()) {}
GdsContext::~GdsContext() = default;

bool GdsContext::available() const noexcept { return impl_->active; }
bool GdsContext::kernel_p2p_active() const noexcept { return impl_->kernel_p2p; }

bool GdsContext::read_to_device(int fd, std::uint64_t file_offset, void* device_ptr,
                                std::size_t bytes) const {
#if defined(__linux__)
    if (!impl_->active || fd < 0 || device_ptr == nullptr || bytes == 0) { return false; }
    auto& api = cufile_api();
    CUfileHandle_t handle = nullptr;
    {
        const std::lock_guard lock(impl_->mutex);
        const auto it = impl_->handles.find(fd);
        if (it != impl_->handles.end()) {
            handle = it->second;
        } else {
            CUfileDescr_t descr{};
            descr.type      = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
            descr.handle.fd = fd;
            const CUfileError_t st = api.handle_register(&handle, &descr);
            if (st.err != CU_FILE_SUCCESS || handle == nullptr) { return false; }
            impl_->handles.emplace(fd, handle);
        }
    }
    const CUfileError_t reg = api.buf_register(device_ptr, bytes, 0);
    const bool registered   = (reg.err == CU_FILE_SUCCESS);
    constexpr std::size_t kChunk = 64ULL << 20;
    std::size_t done             = 0;
    bool ok                      = true;
    while (done < bytes) {
        const std::size_t step = std::min(kChunk, bytes - done);
        const ssize_t got =
            api.read(handle, device_ptr, step, static_cast<off_t>(file_offset + done),
                     static_cast<off_t>(done));
        if (got != static_cast<ssize_t>(step)) {
            ok = false;
            break;
        }
        done += static_cast<std::size_t>(got);
    }
    if (registered) { (void)api.buf_deregister(device_ptr); }
    return ok;
#else
    (void)fd;
    (void)file_offset;
    (void)device_ptr;
    (void)bytes;
    return false;
#endif
}

} // namespace ninfer::artifact
