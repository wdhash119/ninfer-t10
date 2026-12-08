#pragma once

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/qtype.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::artifact {

enum class Residency { Device, Host, Values, Pinned, PinnedOrFiles, Registered, Mapped };

struct ParameterReference {
    std::string name;
    Shape shape;
    Binding binding;
    Residency residency = Residency::Device;
    std::optional<std::size_t> device_replica;
};

struct HostValues {
    QType format           = QType::FP32;
    std::uint64_t elements = 0;
    std::vector<std::byte> data;

    [[nodiscard]] float scalar_f32() const;
    [[nodiscard]] std::vector<std::int32_t> integers() const;
};

// Returns the active CUDA device's architecture tag (e.g. "sm75", "sm80", "sm89", "sm90",
// "sm120a"), or empty string if no CUDA device is active.
[[nodiscard]] std::string current_cuda_arch_tag();

class Binder {
public:
    explicit Binder(const Reader& reader);

    [[nodiscard]] ParameterReference parameter(std::string_view name, Shape shape,
                                               Residency residency = Residency::Device,
                                               std::optional<QType> exact_format = {});
    [[nodiscard]] ParameterReference binding(std::string name, const Binding& binding, Shape shape,
                                             Residency residency,
                                             std::optional<QType> exact_format = {});
    [[nodiscard]] const Use& use(std::string_view parameter, std::string_view input) const;
    [[nodiscard]] bool contains(std::string_view parameter) const;

    [[nodiscard]] const Reader& reader() const noexcept { return reader_; }

    void require_device(ObjectHandle object, std::uint64_t alignment = 256);
    void device_tail(ObjectHandle object, std::uint64_t bytes);
    void transcode_device(ObjectHandle object, QType target);
    void panel_device(ObjectHandle object);
    // Attempts to bind a pre-packed hardware-specific derived view (e.g. "sm75" + "fp16_mma")
    // onto an existing device placement. Returns true if a matching derived view was selected.
    bool use_derived_view(ObjectHandle object, std::string_view target_arch,
                          std::string_view usage, std::optional<QType> format = {},
                          std::optional<QuantLayout> layout = {});
    void evict_device(ObjectHandle object, std::uint32_t rank);
    void device_rank(ObjectHandle object, std::size_t rank);
    [[nodiscard]] ObjectHandle select_device(ObjectHandle source, ObjectSelection selection,
                                             std::size_t rank);
    [[nodiscard]] bool selected(ObjectHandle object) const noexcept {
        return object.index >= demands_.size();
    }
    [[nodiscard]] WeightGeometry geometry(ObjectHandle object) const;
    [[nodiscard]] std::string object_id(ObjectHandle object) const;
    void replicate_device(ObjectHandle object, std::size_t rank);
    void require_pinned(ObjectHandle object, bool files_fallback = false);
    void require_mapped(ObjectHandle object);
    [[nodiscard]] std::span<const std::byte> host_object(ObjectHandle object);
    [[nodiscard]] ObjectHandle resource(std::string_view component, std::string_view role);
    [[nodiscard]] HostValues values(const Binding& binding, std::optional<QType> format = {});
    [[nodiscard]] MaterializationPlan finish(std::uint64_t evictable_alignment = 1) &&;

private:
    struct Demand {
        bool device             = false;
        bool host               = false;
        bool registered         = false;
        std::uint64_t alignment = 256;
        std::optional<QType> transcode;
        std::optional<ObjectHandle> derived_view;
        bool panel               = false;
        std::uint32_t evict_rank = 0;
        std::uint64_t tail       = 0;
        std::optional<std::size_t> device_rank;
        std::vector<std::size_t> device_replicas;
        std::optional<std::uint64_t> pinned_order;
        bool pinned_required = false;
        bool mapped          = false;
        std::vector<std::byte> host_data;
    };

    struct Selected {
        ObjectHandle source;
        ObjectSelection selection;
        WeightGeometry geometry;
        std::size_t rank        = 0;
        std::uint64_t alignment = 256;
        std::uint64_t tail      = 0;
        bool panel              = false;
    };

    [[nodiscard]] Selected& selected_entry(ObjectHandle object);

    const Reader& reader_;
    std::string active_arch_;
    std::vector<Demand> demands_;
    std::vector<Selected> selected_;
    std::uint64_t read_bytes_        = 0;
    std::uint64_t owned_value_bytes_ = 0;
    std::uint64_t next_pinned_order_ = 0;
};

} // namespace ninfer::artifact
