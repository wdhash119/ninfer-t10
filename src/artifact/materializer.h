#pragma once

#include "artifact/schema.h"
#include "artifact/selection.h"
#include "core/arena.h"
#include "core/host_pages.h"
#include "core/device.h"
#include "core/evictable_weight_pool.h"
#include "core/pinned_memory.h"
#include "core/vmm.h"
#include "core/weight_view.h"
#include "ninfer/startup.h"

#include <memory>
#include <map>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::artifact {

class Reader;

struct DevicePlacement {
    ObjectHandle object;
    std::uint64_t offset    = 0;
    std::uint64_t bytes     = 0;
    std::uint64_t alignment = 256;
    std::optional<QType> transcode;
    std::size_t rank   = 0;
    std::uint64_t tail = 0;
    bool panel         = false;
    std::optional<ObjectHandle> source;
    std::optional<ObjectSelection> selection;
    bool replica = false;
    // Optional hardware-prepacked derived object stored in the artifact (zero load-time
    // permute/transcode/conversion). Placed at the end to preserve aggregate initializer order.
    std::optional<ObjectHandle> derived_source;
};

struct PinnedPlacement {
    ObjectHandle object;
    std::uint64_t offset    = 0;
    std::uint64_t bytes     = 0;
    std::uint64_t alignment = 256;
    bool files_fallback     = false;
};

// A run of a Residency::PinnedOrFiles object's stored bytes (an expert's rows of its layer's bank,
// say) that the pinned block can hold without the rest of the object.
struct PinnedPiece {
    ObjectHandle object;
    std::uint64_t begin = 0; // in the object's stored bytes
    std::uint64_t bytes = 0;
};

struct HostPlacement {
    ObjectHandle object;
    std::vector<std::byte> data;
    bool registered = false;
};

struct MaterializationPlan {
    const Reader* source            = nullptr;
    std::size_t object_count        = 0;
    std::size_t selected_count      = 0;
    std::uint64_t prior_read_bytes  = 0;
    std::uint64_t owned_value_bytes = 0;
    std::vector<std::uint64_t> device_capacity_by_rank{0};
    std::uint64_t evictable_tail_offset = 0;
    std::uint64_t evictable_tail_bytes  = 0;
    std::uint64_t pinned_capacity_bytes = 0;
    std::uint64_t mapped_capacity_bytes = 0;
    std::vector<DevicePlacement> device_objects;
    std::vector<PinnedPlacement> pinned_objects;
    std::vector<PinnedPlacement> mapped_objects;
    std::vector<HostPlacement> host_objects;
    // What the pinned block takes when it cannot hold every Residency::PinnedOrFiles object:
    // these pieces of them, the first ones first, in place of whole objects. Empty: whole objects
    // in their own order.
    std::vector<PinnedPiece> pinned_pieces;

    [[nodiscard]] std::size_t device_rank_count() const noexcept {
        return device_capacity_by_rank.empty() ? 1 : device_capacity_by_rank.size();
    }

    [[nodiscard]] std::uint64_t device_capacity(std::size_t rank = 0) const noexcept {
        return rank < device_capacity_by_rank.size() ? device_capacity_by_rank[rank] : 0;
    }
};

inline constexpr std::uint64_t kPinnedHeadroomBytes = 4ULL << 30;

enum class PinnedBlockEnd : std::uint8_t {
    Complete,
    Cap,
    Available,
    Pinnable,
    Refused,
};

struct MaterializationStats {
    std::uint64_t file_bytes = 0;
    std::uint64_t read_bytes = 0;
    std::uint64_t h2d_bytes  = 0;
    std::uint64_t device_capacity_bytes = 0;
    std::vector<std::uint64_t> device_capacity_by_rank;
    std::uint64_t retained_host_bytes      = 0;
    std::uint64_t owned_value_bytes        = 0;
    std::uint64_t pinned_bytes             = 0;
    std::uint64_t mapped_bytes             = 0;
    std::uint64_t peak_staging_bytes       = 0;
    std::size_t device_object_count        = 0;
    std::size_t pinned_object_count        = 0;
    std::uint64_t files_bytes              = 0;
    std::size_t files_object_count         = 0;
    PinnedBlockEnd pinned_block_end        = PinnedBlockEnd::Complete;
    std::uint64_t pinned_block_limit_bytes = 0;
    std::size_t mapped_object_count        = 0;
    std::size_t host_object_count          = 0;
    double upload_seconds                  = 0;
    std::uint64_t gds_bytes                = 0;
    std::size_t derived_view_count         = 0;
};

struct MaterializeOptions {
    bool suspendable = false;
    std::shared_ptr<const Reader> retained_reader;
    std::optional<std::uint64_t> files_after_bytes;
    std::string device_shortage_hint;
};

class MaterializedArtifact {
public:
    MaterializedArtifact()                                           = default;
    ~MaterializedArtifact()                                          = default;
    MaterializedArtifact(MaterializedArtifact&&) noexcept            = default;
    MaterializedArtifact& operator=(MaterializedArtifact&&) noexcept = default;
    MaterializedArtifact(const MaterializedArtifact&)                = delete;
    MaterializedArtifact& operator=(const MaterializedArtifact&)     = delete;

    [[nodiscard]] const WeightParent& device_parent(ObjectHandle handle) const;
    [[nodiscard]] const WeightParent& device_replica(ObjectHandle handle, std::size_t rank) const;
    [[nodiscard]] const WeightParent& host_parent(ObjectHandle handle) const;
    [[nodiscard]] std::span<const std::byte> host_bytes(ObjectHandle handle) const;
    [[nodiscard]] bool has_device(ObjectHandle handle) const noexcept;
    [[nodiscard]] const WeightParent& pinned_parent(ObjectHandle handle) const;
    [[nodiscard]] bool pinned(ObjectHandle handle) const noexcept;
    // Where the pinned block holds `bytes` of the object's stored bytes from `begin` on, in the whole
    // object or in one of MaterializationPlan::pinned_pieces; null when it does not hold them.
    [[nodiscard]] const std::byte* pinned_bytes(ObjectHandle handle, std::uint64_t begin,
                                                std::uint64_t bytes) const noexcept;
    [[nodiscard]] std::span<const std::byte> pinned_block() const noexcept;
    [[nodiscard]] const void* pinned_device_alias(const void* data, std::size_t bytes) const;
    // Where the registration of the pinned host block that holds `data` begins; nullptr outside it.
    // One copy may read across neighbours of one registration.
    [[nodiscard]] const std::byte* pinned_registration(const void* data) const;
    // A Residency::Mapped object: its data addresses the primary device's mapping of the mapped
    // Host block, which only device code may dereference.
    [[nodiscard]] const WeightParent& mapped_parent(ObjectHandle handle) const;
    [[nodiscard]] EvictableWeightPool* weight_pool() const noexcept { return pool_.get(); }

    [[nodiscard]] const MaterializationStats& stats() const noexcept { return stats_; }

    [[nodiscard]] bool suspendable() const noexcept;
    [[nodiscard]] bool device_backed() const noexcept;
    [[nodiscard]] std::uint64_t device_backing_bytes() const noexcept;
    struct RankArena {
        std::size_t rank = 0;
        DeviceSpan span;
    };
    [[nodiscard]] std::vector<RankArena> device_arenas() const;
    void release_device_backing();
    void restore_device_backing(DeviceContext& device);
    MaterializationStats upload_device_objects_again(DeviceContext& device);

private:
    friend MaterializedArtifact materialize(const Reader&, MaterializationPlan&&, DeviceContext&,
                                            const StartupObserver*,
                                            std::unique_ptr<EvictableWeightPool>,
                                            const MaterializeOptions&);

    [[nodiscard]] std::vector<std::byte*> arena_bases() const;

    struct ObjectStorage {
        std::optional<WeightParent> device;
        std::size_t device_rank = 0;
        std::map<std::size_t, WeightParent> replicas;
        std::optional<WeightParent> pinned;
        std::optional<WeightParent> mapped;
        std::optional<WeightParent> host;
        std::vector<std::byte> host_data;
        std::unique_ptr<HostMemoryRegistration> registration;
    };

    std::unique_ptr<EvictableWeightPool> pool_;
    std::vector<VmmRegion> regions_;
    std::shared_ptr<const Reader> reader_;
    std::vector<DevicePlacement> device_placements_;
    std::uint64_t device_payload_ = 0;
    std::vector<std::unique_ptr<DeviceArena>> arenas_;
    std::unique_ptr<HostPages> pinned_;
    struct HeldPiece {
        PinnedPiece piece;
        const std::byte* data = nullptr;
    };
    std::vector<HeldPiece> held_pieces_; // by object, then by begin
    // Never released by a model suspend: a captured graph keeps reading it at the same address.
    std::unique_ptr<HostPages> mapped_;
    std::vector<ObjectStorage> objects_;
    MaterializationStats stats_;
};

[[nodiscard]] MaterializedArtifact
materialize(const Reader& reader, MaterializationPlan&& plan, DeviceContext& device,
            const StartupObserver* startup_observer      = nullptr,
            std::unique_ptr<EvictableWeightPool> backing = nullptr,
            const MaterializeOptions& options           = {});

} // namespace ninfer::artifact
