#include "artifact/binder.h"

#include "artifact/framing.h"
#include "artifact/permute_row_split.h"
#include "artifact/transcode.h"
#include "core/qtype.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace ninfer::artifact {

std::string current_cuda_arch_tag() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
    }
    const int cc = major * 10 + minor;
    if (cc == 120) { return "sm120a"; }
    return "sm" + std::to_string(cc);
}

float HostValues::scalar_f32() const {
    if (format != QType::FP32 || elements != 1 || data.size() != 4) {
        throw ArtifactError("auxiliary requires one represented FP32 value");
    }
    return std::bit_cast<float>(read_u32_le(data.data()));
}

std::vector<std::int32_t> HostValues::integers() const {
    if (format != QType::INT32 || data.size() != checked_mul(elements, 4, "integer values")) {
        throw ArtifactError("semantic table requires INT32 values");
    }
    std::vector<std::int32_t> out;
    out.reserve(static_cast<std::size_t>(elements));
    for (std::size_t i = 0; i < elements; ++i) {
        out.push_back(std::bit_cast<std::int32_t>(read_u32_le(data.data() + i * 4)));
    }
    return out;
}

Binder::Binder(const Reader& reader)
    : reader_(reader), active_arch_(current_cuda_arch_tag()),
      demands_(reader.directory().objects.size()) {}

ParameterReference Binder::parameter(std::string_view name, Shape shape, Residency residency,
                                     std::optional<QType> exact_format) {
    const auto found = reader_.directory().bindings.find(name);
    if (found == reader_.directory().bindings.end()) {
        throw ArtifactError("missing logical parameter " + std::string(name));
    }
    return binding(std::string(name), found->second, std::move(shape), residency, exact_format);
}

ParameterReference Binder::binding(std::string name, const Binding& binding, Shape shape,
                                   Residency residency, std::optional<QType> exact_format) {
    if (weight_element_count(shape) != binding.elements ||
        (binding.whole_object &&
         reader_.directory().tensor(binding.parts.at(0).object).shape != shape)) {
        throw ArtifactError(name + ": logical shape differs from Binding coverage");
    }
    for (const auto& part : binding.parts) {
        const auto& geometry = reader_.geometry(part.object);
        if (exact_format && geometry.format != *exact_format) {
            throw ArtifactError(name +
                                ": representation does not match its mathematical value type");
        }
        if (residency == Residency::Device) {
            require_device(part.object);
        } else if (residency == Residency::Pinned || residency == Residency::PinnedOrFiles) {
            require_pinned(part.object, residency == Residency::PinnedOrFiles);
        } else if (residency == Residency::Mapped) {
            require_mapped(part.object);
        } else if (residency == Residency::Host || residency == Residency::Registered) {
            (void)host_object(part.object);
            if (residency == Residency::Registered) { demands_[part.object.index].registered = true; }
        }
    }
    return {std::move(name), std::move(shape), binding, residency};
}

const Use& Binder::use(std::string_view parameter, std::string_view input) const {
    const auto found = reader_.directory().uses.find({std::string(parameter), std::string(input)});
    if (found == reader_.directory().uses.end()) {
        throw ArtifactError("missing Use " + std::string(parameter) + "@" + std::string(input));
    }
    return found->second;
}

bool Binder::contains(std::string_view parameter) const {
    return reader_.directory().bindings.contains(parameter);
}

ObjectHandle Binder::select_device(ObjectHandle source, ObjectSelection selection,
                                   std::size_t rank) {
    if (selected(source)) { throw ArtifactError("a selection cannot select from another one"); }
    reader_.validate_object(source);
    const auto& stored = reader_.geometry(source);
    Selected entry{.source    = source,
                   .selection = std::move(selection),
                   .geometry  = {},
                   .rank      = rank,
                   .alignment = std::max<std::uint64_t>(256, stored.alignment)};
    entry.geometry = selected_geometry(stored, entry.selection);
    selected_.push_back(std::move(entry));
    return ObjectHandle{demands_.size() + selected_.size() - 1};
}

Binder::Selected& Binder::selected_entry(ObjectHandle object) {
    if (!selected(object) || object.index - demands_.size() >= selected_.size()) {
        throw ArtifactError("unknown selected object");
    }
    return selected_[object.index - demands_.size()];
}

WeightGeometry Binder::geometry(ObjectHandle object) const {
    if (!selected(object)) {
        const auto& demand = demands_.at(object.index);
        if (demand.derived_view) { return reader_.geometry(*demand.derived_view); }
        return reader_.geometry(object);
    }
    if (object.index - demands_.size() >= selected_.size()) {
        throw ArtifactError("unknown selected object");
    }
    return selected_[object.index - demands_.size()].geometry;
}

std::string Binder::object_id(ObjectHandle object) const {
    if (!selected(object)) { return artifact::object_id(reader_.directory().object(object)); }
    if (object.index - demands_.size() >= selected_.size()) {
        throw ArtifactError("unknown selected object");
    }
    const Selected& entry = selected_[object.index - demands_.size()];
    std::string id = artifact::object_id(reader_.directory().object(entry.source)) + "[";
    for (const auto& [begin, end] : entry.selection.rows) {
        id += (id.back() == '[' ? "" : ";") + std::to_string(begin) + ":" + std::to_string(end);
    }
    for (const auto& [begin, end] : entry.selection.columns) {
        id += "," + std::to_string(begin) + ":" + std::to_string(end);
    }
    return id + "]";
}

void Binder::require_device(ObjectHandle object, std::uint64_t alignment) {
    const auto& geometry = reader_.geometry(object);
    if (!alignment || (alignment & (alignment - 1))) {
        throw ArtifactError("device alignment must be a power of two");
    }
    auto& demand     = demands_.at(object.index);
    demand.device    = true;
    demand.alignment = std::max({demand.alignment, alignment, geometry.alignment});
}

void Binder::device_tail(ObjectHandle object, std::uint64_t bytes) {
    if (selected(object)) {
        auto& entry = selected_entry(object);
        entry.tail  = std::max(entry.tail, bytes);
        return;
    }
    auto& demand = demands_.at(object.index);
    if (!demand.device) {
        throw ArtifactError(reader_.directory().tensor(object).id +
                            ": a device tail requires a device placement");
    }
    demand.tail = std::max(demand.tail, bytes);
}

void Binder::transcode_device(ObjectHandle object, QType target) {
    if (selected(object)) {
        throw ArtifactError(object_id(object) + ": a selected piece cannot be transcoded");
    }
    const auto& geometry = reader_.geometry(object);
    const auto& tensor   = reader_.directory().tensor(object);
    auto& demand         = demands_.at(object.index);
    if (!demand.device) {
        throw ArtifactError(tensor.id + ": transcoding requires a device placement");
    }
    if (demand.host) {
        throw ArtifactError(tensor.id + ": a transcoded object cannot also keep Host bytes");
    }
    // If the artifact already carries a pre-transcoded derived view, load it directly with zero
    // CPU transcoding at startup.
    if (const auto dv = reader_.find_derived_view(object, active_arch_, "transcode", target);
        dv && reader_.directory().tensor(*dv).shape == tensor.shape) {
        demand.derived_view = *dv;
        demand.transcode    = std::nullopt;
        demand.alignment    = std::max(demand.alignment, reader_.geometry(*dv).alignment);
        return;
    }
    if (geometry.layout != QuantLayout::RowSplit ||
        !row_split_transcode_supported(geometry.format, target)) {
        throw ArtifactError(tensor.id + ": object format cannot be transcoded as requested");
    }
    if (demand.transcode && *demand.transcode != target) {
        throw ArtifactError(tensor.id + ": conflicting transcode targets");
    }
    demand.transcode = target;
}

void Binder::panel_device(ObjectHandle object) {
    if (selected(object)) {
        auto& entry = selected_entry(object);
        if (entry.geometry.layout == QuantLayout::RowSplitPanel) {
            entry.panel = false;
            return;
        }
        if (!row_split_panel_supported(entry.geometry)) {
            throw ArtifactError(object_id(object) + ": object cannot take the panel layout");
        }
        entry.panel = true;
        return;
    }
    const auto& tensor = reader_.directory().tensor(object);
    auto& demand       = demands_.at(object.index);
    if (!demand.device) {
        throw ArtifactError(tensor.id + ": the panel layout requires a device placement");
    }
    const auto& stored_geom =
        demand.derived_view ? reader_.geometry(*demand.derived_view) : reader_.geometry(object);
    // Already stored in pre-packed panel layout: zero load-time permute needed.
    if (stored_geom.layout == QuantLayout::RowSplitPanel) {
        demand.panel = false;
        return;
    }
    // Check for a pre-packed panel derived view attached to this object.
    const QType desired_fmt = demand.transcode.value_or(stored_geom.format);
    if (const auto dv = reader_.find_derived_view(object, active_arch_, "panel", desired_fmt,
                                                  QuantLayout::RowSplitPanel);
        dv && reader_.directory().tensor(*dv).shape == tensor.shape) {
        demand.derived_view = *dv;
        demand.transcode    = std::nullopt;
        demand.panel        = false;
        demand.alignment    = std::max(demand.alignment, reader_.geometry(*dv).alignment);
        return;
    }
    if (!row_split_panel_supported(reader_.geometry(object))) {
        throw ArtifactError(tensor.id + ": object cannot take the panel layout");
    }
    demand.panel = true;
}

bool Binder::use_derived_view(ObjectHandle object, std::string_view target_arch,
                              std::string_view usage, std::optional<QType> format,
                              std::optional<QuantLayout> layout) {
    if (selected(object)) { return false; }
    auto& demand = demands_.at(object.index);
    if (!demand.device || demand.host) { return false; }
    const auto& tensor = reader_.directory().tensor(object);
    const auto dv      = reader_.find_derived_view(object, target_arch, usage, format, layout);
    if (!dv || reader_.directory().tensor(*dv).shape != tensor.shape) { return false; }
    demand.derived_view = *dv;
    demand.transcode    = std::nullopt;
    demand.alignment    = std::max(demand.alignment, reader_.geometry(*dv).alignment);
    if (reader_.geometry(*dv).layout == QuantLayout::RowSplitPanel) { demand.panel = false; }
    return true;
}

void Binder::evict_device(ObjectHandle object, std::uint32_t rank) {
    if (selected(object)) {
        throw ArtifactError(object_id(object) + ": a selected piece cannot be evictable");
    }
    const auto& tensor = reader_.directory().tensor(object);
    auto& demand       = demands_.at(object.index);
    if (!demand.device) {
        throw ArtifactError(tensor.id + ": an evictable placement requires a device placement");
    }
    if (rank == 0) { throw ArtifactError(tensor.id + ": evictable rank must be nonzero"); }
    if (!demand.device_replicas.empty()) {
        throw ArtifactError(tensor.id + ": replicated objects cannot be evictable");
    }
    demand.evict_rank = std::max(demand.evict_rank, rank);
}

void Binder::device_rank(ObjectHandle object, std::size_t rank) {
    if (selected(object)) {
        if (selected_entry(object).rank != rank) {
            throw ArtifactError(object_id(object) + ": conflicting pipeline ranks");
        }
        return;
    }
    const auto& tensor = reader_.directory().tensor(object);
    auto& demand       = demands_.at(object.index);
    if (!demand.device) {
        throw ArtifactError(tensor.id + ": a pipeline rank requires a device placement");
    }
    if (demand.device_rank && *demand.device_rank != rank) {
        throw ArtifactError(tensor.id + ": conflicting pipeline ranks");
    }
    demand.device_rank = rank;
}

void Binder::require_pinned(ObjectHandle object, bool files_fallback) {
    const auto& geometry = reader_.geometry(object);
    auto& demand         = demands_.at(object.index);
    demand.alignment     = std::max(demand.alignment, geometry.alignment);
    if (!demand.pinned_order) { demand.pinned_order = next_pinned_order_++; }
    demand.pinned_required = demand.pinned_required || !files_fallback;
}

void Binder::require_mapped(ObjectHandle object) {
    const auto& geometry = reader_.geometry(object);
    auto& demand         = demands_.at(object.index);
    demand.alignment     = std::max(demand.alignment, geometry.alignment);
    demand.mapped        = true;
}

void Binder::replicate_device(ObjectHandle object, std::size_t rank) {
    const auto& tensor = reader_.directory().tensor(object);
    auto& demand       = demands_.at(object.index);
    if (!demand.device || demand.evict_rank || demand.pinned_order) {
        throw ArtifactError(tensor.id + ": a replica requires a resident device placement");
    }
    if (rank == demand.device_rank.value_or(0)) { return; }
    if (std::find(demand.device_replicas.begin(), demand.device_replicas.end(), rank) ==
        demand.device_replicas.end()) {
        demand.device_replicas.push_back(rank);
    }
}

std::span<const std::byte> Binder::host_object(ObjectHandle object) {
    reader_.validate_object(object);
    auto& demand = demands_.at(object.index);
    if (!demand.host) {
        demand.host_data = reader_.read_object(object);
        read_bytes_      = checked_add(read_bytes_,
                                       object_stored_bytes(reader_.directory().object(object)),
                                       "Host read bytes");
        demand.host      = true;
    }
    return demand.host_data;
}

ObjectHandle Binder::resource(std::string_view component, std::string_view role) {
    const auto& resources = reader_.directory().component(component).resources;
    const auto found      = resources.find(role);
    if (found == resources.end()) {
        throw ArtifactError(std::string(component) + ": missing resource " + std::string(role));
    }
    (void)host_object(found->second);
    return found->second;
}

HostValues Binder::values(const Binding& binding, std::optional<QType> format) {
    HostValues out;
    out.elements = binding.elements;
    if (binding.parts.empty()) { throw ArtifactError("value Binding is empty"); }
    out.format               = format.value_or(reader_.geometry(binding.parts.front().object).format);
    std::uint64_t word_bytes = 0;
    if (out.format == QType::BF16 || out.format == QType::FP16) {
        word_bytes = 2;
    } else if (out.format == QType::FP32 || out.format == QType::INT32) {
        word_bytes = 4;
    } else {
        throw ArtifactError("owning Host values require a direct numeric format");
    }
    const auto total_bytes = checked_mul(out.elements, word_bytes, "Host value bytes");
    if (total_bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("Host values exceed size_t");
    }
    out.data.resize(static_cast<std::size_t>(total_bytes));
    std::size_t destination = 0;
    for (const auto& part : binding.parts) {
        const auto& geometry = reader_.geometry(part.object);
        if (geometry.layout != QuantLayout::Contiguous || geometry.format != out.format ||
            part.begin >= part.end || part.end > geometry.elements) {
            throw ArtifactError("Host value Binding has an incompatible representation or range");
        }
        const auto bytes = checked_mul(part.end - part.begin, word_bytes, "value range");
        if (bytes > out.data.size() - destination) {
            throw ArtifactError("Host value coverage exceeds declared size");
        }
        const auto source = checked_mul(part.begin, word_bytes, "value offset");
        auto target = std::span(out.data).subspan(destination, static_cast<std::size_t>(bytes));
        const auto& cached = demands_[part.object.index];
        if (cached.host) {
            std::memcpy(target.data(), cached.host_data.data() + source, target.size());
        } else {
            reader_.read_object_range(part.object, source, target);
            read_bytes_ = checked_add(read_bytes_, bytes, "Host read bytes");
        }
        destination += target.size();
    }
    if (destination != out.data.size()) {
        throw ArtifactError("Host value coverage is incomplete");
    }
    owned_value_bytes_ = checked_add(owned_value_bytes_, out.data.size(), "owning value bytes");
    return out;
}

MaterializationPlan Binder::finish(std::uint64_t evictable_alignment) && {
    MaterializationPlan plan;
    plan.source            = &reader_;
    plan.object_count      = demands_.size();
    plan.selected_count    = selected_.size();
    plan.prior_read_bytes  = read_bytes_;
    plan.owned_value_bytes = owned_value_bytes_;
    const auto device_bytes = [&](std::size_t index) {
        const ObjectHandle handle{index};
        const auto& demand = demands_[index];
        if (demand.derived_view) { return reader_.geometry(*demand.derived_view).bytes; }
        return demand.transcode ? weight_geometry(*demand.transcode, QuantLayout::RowSplit,
                                                  reader_.directory().tensor(handle).shape)
                                      .bytes
                                : reader_.geometry(handle).bytes;
    };
    std::size_t rank_count = 1;
    for (const auto& demand : demands_) {
        if (demand.device && demand.device_rank) {
            rank_count = std::max(rank_count, *demand.device_rank + 1);
        }
        for (const auto rank : demand.device_replicas) {
            rank_count = std::max(rank_count, rank + 1);
        }
    }
    for (const auto& entry : selected_) { rank_count = std::max(rank_count, entry.rank + 1); }
    plan.device_capacity_by_rank.assign(rank_count, 0);
    const auto place_device = [&](std::size_t index, std::size_t rank) {
        const auto& demand = demands_[index];
        const auto bytes   = device_bytes(index);
        auto& capacity     = plan.device_capacity_by_rank[rank];
        const auto offset  = align_up(capacity, demand.alignment, "device offset");
        DevicePlacement placement{};
        placement.object         = ObjectHandle{index};
        placement.offset         = offset;
        placement.bytes          = bytes;
        placement.alignment      = demand.alignment;
        placement.transcode      = demand.transcode;
        placement.rank           = rank;
        placement.tail           = demand.tail;
        placement.panel          = demand.panel;
        placement.replica        = rank != demand.device_rank.value_or(0);
        placement.derived_source = demand.derived_view;
        plan.device_objects.push_back(std::move(placement));
        capacity = checked_add(checked_add(offset, bytes, "device capacity"), demand.tail,
                               "device capacity");
    };
    std::vector<std::size_t> evictable;
    std::vector<std::size_t> pinned;
    std::vector<std::size_t> mapped;
    std::vector<std::vector<std::size_t>> resident(rank_count);
    for (std::size_t i = 0; i < demands_.size(); ++i) {
        const auto& demand = demands_[i];
        if (demand.pinned_order && (demand.device || demand.host)) {
            throw ArtifactError(reader_.directory().tensor(ObjectHandle{i}).id +
                                ": a pinned object cannot also have device or Host placement");
        }
        if (demand.mapped && (demand.device || demand.host || demand.pinned_order)) {
            throw ArtifactError(reader_.directory().tensor(ObjectHandle{i}).id +
                                ": a mapped object cannot also have device, Host or pinned "
                                "placement");
        }
        if (demand.pinned_order) { pinned.push_back(i); }
        if (demand.mapped) { mapped.push_back(i); }
        if (!demand.device) { continue; }
        if (demand.evict_rank != 0) {
            if (demand.device_rank.value_or(0) != 0) {
                throw ArtifactError(reader_.directory().tensor(ObjectHandle{i}).id +
                                    ": an evictable placement must stay on the primary device");
            }
            evictable.push_back(i);
        } else {
            resident[demand.device_rank.value_or(0)].push_back(i);
            for (const auto rank : demand.device_replicas) {
                if (rank != demand.device_rank.value_or(0)) { resident[rank].push_back(i); }
            }
        }
    }
    const auto place_selected = [&](std::size_t rank) {
        for (std::size_t i = 0; i < selected_.size(); ++i) {
            const Selected& entry = selected_[i];
            if (entry.rank != rank) { continue; }
            auto& capacity    = plan.device_capacity_by_rank[rank];
            const auto offset = align_up(capacity, entry.alignment, "device offset");
            DevicePlacement placement{};
            placement.object    = ObjectHandle{demands_.size() + i};
            placement.offset    = offset;
            placement.bytes     = entry.geometry.bytes;
            placement.alignment = entry.alignment;
            placement.rank      = rank;
            placement.tail      = entry.tail;
            placement.source    = entry.source;
            placement.selection = entry.selection;
            placement.panel     = entry.panel;
            plan.device_objects.push_back(std::move(placement));
            capacity = checked_add(checked_add(offset, entry.geometry.bytes, "device capacity"),
                                   entry.tail, "device capacity");
        }
    };
    for (const std::size_t index : resident[0]) { place_device(index, 0); }
    place_selected(0);
    if (!evictable.empty()) {
        std::stable_sort(evictable.begin(), evictable.end(), [&](std::size_t a, std::size_t b) {
            return demands_[a].evict_rank < demands_[b].evict_rank;
        });
        plan.evictable_tail_offset = align_up(plan.device_capacity_by_rank[0], evictable_alignment,
                                              "evictable tail offset");
        plan.device_capacity_by_rank[0] = plan.evictable_tail_offset;
        for (const std::size_t index : evictable) { place_device(index, 0); }
        plan.evictable_tail_bytes = plan.device_capacity_by_rank[0] - plan.evictable_tail_offset;
    }
    for (std::size_t rank = 1; rank < rank_count; ++rank) {
        for (const std::size_t index : resident[rank]) { place_device(index, rank); }
        place_selected(rank);
    }
    std::sort(pinned.begin(), pinned.end(), [&](std::size_t a, std::size_t b) {
        const auto& x = demands_[a];
        const auto& y = demands_[b];
        if (x.pinned_required != y.pinned_required) { return x.pinned_required; }
        return *x.pinned_order < *y.pinned_order;
    });
    for (const std::size_t index : pinned) {
        const ObjectHandle handle{index};
        const auto& demand = demands_[index];
        const auto bytes   = reader_.geometry(handle).bytes;
        const auto offset =
            align_up(plan.pinned_capacity_bytes, demand.alignment, "pinned Host offset");
        plan.pinned_objects.push_back(
            {handle, offset, bytes, demand.alignment, !demand.pinned_required});
        plan.pinned_capacity_bytes = checked_add(offset, bytes, "pinned Host capacity");
    }
    for (const std::size_t index : mapped) {
        const ObjectHandle handle{index};
        const auto& demand = demands_[index];
        const auto bytes   = reader_.geometry(handle).bytes;
        const auto offset =
            align_up(plan.mapped_capacity_bytes, demand.alignment, "mapped Host offset");
        plan.mapped_objects.push_back({handle, offset, bytes, demand.alignment});
        plan.mapped_capacity_bytes = checked_add(offset, bytes, "mapped Host capacity");
    }
    for (std::size_t i = 0; i < demands_.size(); ++i) {
        if (demands_[i].host) {
            plan.host_objects.push_back(
                {ObjectHandle{i}, std::move(demands_[i].host_data), demands_[i].registered});
        }
    }
    return plan;
}

} // namespace ninfer::artifact
