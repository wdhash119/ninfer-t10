#include "models/qwen3_5/program/storage/layerwise_kv_transfer.h"
#include "models/qwen3_5/program/storage/layerwise_refresh_profile.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

namespace ninfer::models::qwen3_5::detail {
LayerRestoreTrace*& active_layer_restore_trace() noexcept {
    static thread_local LayerRestoreTrace* active=nullptr;return active;
}
namespace {
bool same_history(const kvmem::MemoryStamp& a,const kvmem::MemoryStamp& b) {
    auto left=a,right=b;left.view_version=right.view_version=0;return left==right;
}
bool same_view(const kvmem::ExecutionView& a,const kvmem::ExecutionView& b) {
    if (!(a.stamp==b.stamp) || a.visible_tokens!=b.visible_tokens || a.blocks.size()!=b.blocks.size()) return false;
    for (std::size_t i=0;i<a.blocks.size();++i)
        if (!(a.blocks[i].block==b.blocks[i].block) || a.blocks[i].compact_start!=b.blocks[i].compact_start) return false;
    return true;
}
// A source half remains live until its own producing streams have consumed
// it. Exceptional submission (including failure before event recording) drains
// those streams before the caller may recycle the pinned buffer.
struct StripeUploadFences {
    DeviceContext& device;RankStreams streams;
    RankFenceSet first,second;
    std::array<bool,2> pending{};bool submitted=false;
    StripeUploadFences(DeviceContext& d,RankStreams s):device(d),streams(s),first(d),second(d) {}
    ~StripeUploadFences() {
        if (submitted) for (std::size_t rank=0;rank<device.size();++rank) {
            DeviceBinding binding(device.rank(rank).device);(void)cudaStreamSynchronize(streams[rank]);
        }
    }
    RankFenceSet& fence(std::size_t slot) {return slot?second:first;}
    void wait(std::size_t slot) {if (pending[slot]) {fence(slot).synchronize();pending[slot]=false;}}
    void record(std::size_t slot) {fence(slot).record(streams);pending[slot]=true;}
    void finish() {wait(0);wait(1);submitted=false;}
};
struct Drain {
    DeviceContext& device;bool armed=false;
    ~Drain() { if (armed) try { device.synchronize(); } catch (...) {} }
    void finish() { device.synchronize();armed=false; }
};
}

kvmem::ExecutionView restore_native_layer_stripe(
    const NativeFrozenLayerArchive& archive,const kvmem::MemorySnapshot& current,
    const kvmem::LayerWorkingSetPlan& layer,DeviceKVPagePool& pool,KVAddressSpaceStore& addresses,
    KVAddressSpaceHandle address,DeviceContext& device,RankStreams streams,PinnedHostBuffer& staging,
    std::uint64_t pool_offset,bool verify) {
    archive.descriptor.validate();
    if (!(current.stamp==layer.plan.expected) || !same_history(current.stamp,archive.canonical.stamp) ||
        current.blocks.size()!=archive.canonical.blocks.size() || archive.records.size()!=current.blocks.size() ||
        !layer.plan.spill.empty() || streams.size()!=device.size() || pool.rank_count()>device.size())
        throw std::logic_error("native stripe restore has stale or incomplete canonical history");
    const auto& canonical=archive.descriptor.layout;
    for (std::size_t i=0;i<current.blocks.size();++i) {
        const auto& source=archive.canonical.blocks[i];
        if (!(current.blocks[i].block==source.block) || source.block.id!=i ||
            source.block.original_start!=std::uint64_t(i)*64 ||
            source.host_version!=source.block.content_version || !archive.records[i] ||
            archive.records[i].size()!=canonical.record_bytes)
            throw std::logic_error("native stripe restore lacks a complete current canonical record");
    }
    std::vector<std::uint64_t> selected;selected.reserve(layer.plan.next.blocks.size());
    for (const auto& item:layer.plan.next.blocks) selected.push_back(item.block.id);
    const auto checked=kvmem::plan_working_set(archive.descriptor,current,selected,
        layer.plan.mandatory,layer.plan.budget);
    if (!same_view(checked.next,layer.plan.next) || !checked.spill.empty() ||
        canonical.block_tokens!=64 || layer.plan.next.blocks.size()>UINT32_MAX)
        throw std::logic_error("native stripe plan differs from its canonical source");
    const kvmem::NativeKvLayerRegions regions(canonical,layer.model_layer);
    if (regions.packed_bytes()!=layer.payload.packed_bytes() ||
        regions.regions().size()!=layer.payload.regions().size())
        throw std::logic_error("native stripe payload differs from the model-layer layout");
    for (std::size_t i=0;i<regions.regions().size();++i)
        if (!(regions.regions()[i].plane==layer.payload.regions()[i].plane) ||
            regions.regions()[i].packed_offset!=layer.payload.regions()[i].packed_offset)
            throw std::logic_error("native stripe payload changed a native region");

    auto host=plan_host_kv_page_layout(pool.geometry());
    const auto full_host=host;
    if (pool_offset>canonical.record_bytes || host.page_stride>canonical.record_bytes-pool_offset ||
        regions.packed_bytes()>std::numeric_limits<std::size_t>::max() ||
        staging.size()<regions.packed_bytes() || (verify && staging.size()<full_host.page_stride))
        throw std::invalid_argument("native stripe staging or canonical pool extent is too small");
    std::vector<std::size_t> planes;planes.reserve(regions.regions().size());
    for (const auto& region:regions.regions()) {
        std::size_t found=host.planes.size();
        for (std::size_t i=0;i<full_host.planes.size();++i)
            if (full_host.planes[i].offset+pool_offset==region.plane.offset) {found=i;break;}
        if (found==host.planes.size() || host.planes[found].page_payload_bytes!=region.plane.bytes ||
            pool.plane_rank(found)!=region.plane.rank ||
            std::find(planes.begin(),planes.end(),found)!=planes.end())
            throw std::logic_error("native stripe region does not match its pool/rank plane");
        planes.push_back(found);host.planes[found].offset=static_cast<std::size_t>(region.packed_offset);
    }
    // Keep the complete native geometry inventory; only selected offsets and
    // the host record pitch differ. The pool's existing restricted-plane copy
    // accesses exactly these regions, preserving native codes/scales verbatim.
    host.page_stride=static_cast<std::size_t>(regions.packed_bytes());
    KVLayerStripeWrite::require_unpublished_destination(addresses,address,pool,
        static_cast<std::uint32_t>(selected.size()));
    for (std::size_t rank=0;rank<device.size();++rank) {
        DeviceBinding binding(device.rank(rank).device);
        cudaStreamCaptureStatus status=cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(streams[rank],&status));
        if (status!=cudaStreamCaptureStatusNone)
            throw std::logic_error("native stripe restore requires an eager Program boundary");
    }
    // All metadata and geometry checks precede the first native mutation.
    // Pack several immutable layer stripes into the already admitted pinned
    // buffer. Consecutive destination pages can then use the pool's strided
    // native copy, with one producer fence per batch instead of per page.
    // Both metadata and transfer memory stay bounded independently of history.
    constexpr std::size_t max_batch=64;
    const auto* pipeline_flag=std::getenv("NINFER_LAYER_RESTORE_PIPELINE");
    const bool pipeline=!verify && staging.size()/host.page_stride>=2 &&
        (!pipeline_flag || std::strcmp(pipeline_flag,"0")!=0);
    const std::size_t slots=pipeline?2:1;
    const auto capacity=std::min(max_batch,staging.size()/host.page_stride/slots);
    StripeUploadFences uploads(device,streams);
    std::array<const std::byte*,max_batch> records{};
    std::array<DeviceKVPageHandle,max_batch> destinations{};
    Drain drain{device};
    auto* trace=active_layer_restore_trace();
    for (std::size_t first=0,batch=0;first<selected.size();++batch) {
        const auto slot=batch%slots;
        auto phase=trace?LayerRestoreTrace::Clock::now():LayerRestoreTrace::Clock::time_point{};
        uploads.wait(slot);
        if (trace) {trace->wait_ms+=LayerRestoreTrace::elapsed(phase);phase=LayerRestoreTrace::Clock::now();}
        const auto count=std::min(capacity,selected.size()-first);
        for (std::size_t i=0;i<count;++i) {
            auto* packed=static_cast<std::byte*>(staging.data())+(slot*capacity+i)*host.page_stride;
            const auto& source=archive.records.at(static_cast<std::size_t>(selected[first+i]));
            regions.read(source,0,packed,host.page_stride);
            records[i]=packed;
            destinations[i]=addresses.physical_page(address,static_cast<std::uint32_t>(first+i));
        }
        if(trace) {trace->pack_ms+=LayerRestoreTrace::elapsed(phase);phase=LayerRestoreTrace::Clock::now();}
        uploads.submitted=true;
        for (auto plane:planes)
            pool.copy_from_host_records({records.data(),count},{},{destinations.data(),count},
                host,plane,plane+1,streams);
        uploads.record(slot);
        if(trace) {trace->submit_ms+=LayerRestoreTrace::elapsed(phase);phase=LayerRestoreTrace::Clock::now();}
        if (verify) uploads.wait(slot);
        if(trace) {trace->wait_ms+=LayerRestoreTrace::elapsed(phase);++trace->batches;trace->pages+=count;trace->bytes+=count*host.page_stride;}
        // All uploads must finish before diagnostic readback overwrites any
        // packed source in this same buffer, including a partial final batch.
        if (verify) for (std::size_t i=0;i<count;++i) {
            const auto& source=archive.records.at(static_cast<std::size_t>(selected[first+i]));
            // Diagnostic readback uses the existing full-page native API; it
            // compares only the selected stripes, never calls them a canonical
            // composite record and never inserts them into Host storage.
            const std::array outputs{static_cast<std::byte*>(staging.data())};
            drain.armed=true;pool.copy_to_host_records({destinations.data()+i,1},outputs,{},full_host,streams);drain.finish();
            std::array<std::byte,4096> reference;
            for (const auto& region:regions.regions()) {
                std::uint64_t offset=0;
                while (offset<region.plane.bytes) {
                    const auto count=static_cast<std::size_t>(std::min<std::uint64_t>(reference.size(),region.plane.bytes-offset));
                    source.read(static_cast<std::size_t>(region.plane.offset+offset),reference.data(),count);
                    const auto* native=static_cast<const std::byte*>(staging.data())+
                        static_cast<std::size_t>(region.plane.offset-pool_offset+offset);
                    if (std::memcmp(native,reference.data(),count))
                        throw std::runtime_error("native layer stripe readback differs from sealed source bytes");
                    offset+=count;
                }
            }
        }
        first+=count;
    }
    const auto final_wait=trace?LayerRestoreTrace::Clock::now():LayerRestoreTrace::Clock::time_point{};
    uploads.finish();if (trace) trace->wait_ms+=LayerRestoreTrace::elapsed(final_wait);
    return checked.next;
}
NativeResidentStripe plan_native_resident_stripe(const kvmem::MemoryDescriptor& descriptor,
    const kvmem::MemorySnapshot& current,const kvmem::LayerWorkingSetPlan& layer,
    const DeviceKVPagePool& pool) {
    std::vector<std::uint64_t> selected;
    for (const auto& item:layer.plan.next.blocks) selected.push_back(item.block.id);
    const auto checked=kvmem::plan_working_set(descriptor,current,selected,layer.plan.mandatory,layer.plan.budget);
    if (descriptor.layout.block_tokens!=64 || current.stamp!=layer.plan.expected ||
        !same_view(checked.next,layer.plan.next) || !checked.spill.empty() ||
        !std::is_sorted(current.resident.begin(),current.resident.end()) ||
        std::adjacent_find(current.resident.begin(),current.resident.end())!=current.resident.end() ||
        !std::includes(current.resident.begin(),current.resident.end(),selected.begin(),selected.end()))
        throw std::logic_error("resident stripe is not an exact chronological resident subset");
    NativeResidentStripe result;
    for (auto id:selected) {
        const auto slot=std::lower_bound(current.resident.begin(),current.resident.end(),id)-current.resident.begin();
        if (slot<result.source_slots.size() || slot>UINT32_MAX)
            throw std::logic_error("resident stripe would overwrite an unread source");
        result.source_slots.push_back(static_cast<std::uint32_t>(slot));
    }
    const auto host=plan_host_kv_page_layout(pool.geometry());
    const kvmem::NativeKvLayerRegions regions(descriptor.layout,layer.model_layer);
    if (regions.packed_bytes()!=layer.payload.packed_bytes() || regions.regions().size()!=layer.payload.regions().size())
        throw std::logic_error("resident stripe payload does not match its layer");
    for (std::size_t r=0;r<regions.regions().size();++r) {
        const auto& region=regions.regions()[r];
        if (!(region.plane==layer.payload.regions()[r].plane) ||
            region.packed_offset!=layer.payload.regions()[r].packed_offset)
            throw std::logic_error("resident stripe changed a native plane");
        const auto found=std::find_if(host.planes.begin(),host.planes.end(),[&](const auto& p){return p.offset==region.plane.offset;});
        const auto index=std::size_t(found-host.planes.begin());
        if (found==host.planes.end() || found->page_payload_bytes!=region.plane.bytes ||
            pool.geometry().planes[index].page_stride!=1 || pool.plane_rank(index)!=region.plane.rank ||
            std::find(result.planes.begin(),result.planes.end(),index)!=result.planes.end())
            throw std::logic_error("resident stripe does not match its physical pool");
        result.planes.push_back(index);
    }
    return result;
}

void submit_native_resident_stripe(const NativeResidentStripe& recipe,DeviceKVPagePool& pool,
    KVAddressSpaceStore& addresses,KVAddressSpaceHandle address,RankStreams streams,LayerRestoreTrace* trace) {
    KVLayerStripeWrite::require_unpublished_destination(addresses,address,pool,
        static_cast<std::uint32_t>(recipe.source_slots.size()));
    const auto mapped=addresses.mapped_pages(address);
    // Validate the entire recipe before mutation. Physical uniqueness follows
    // from the complete address's exclusive writer-reference proof above.
    for (std::size_t i=0;i<recipe.source_slots.size();++i)
        if (recipe.source_slots[i]<i || recipe.source_slots[i]>=mapped ||
            (i && recipe.source_slots[i]<=recipe.source_slots[i-1]))
            throw std::logic_error("resident stripe has an unsafe source ordering");
    std::uint64_t stripe_bytes=0;
    if (trace) {
        const auto host=plan_host_kv_page_layout(pool.geometry());
        for (auto p:recipe.planes) stripe_bytes+=host.planes[p].page_payload_bytes;
    }
    std::array<DeviceKVPageHandle,64> from{},to{};
    for (std::size_t first=0;first<recipe.source_slots.size();) {
        if (recipe.source_slots[first]==first) {++first;continue;}
        std::size_t count=0;
        const auto gap=recipe.source_slots[first]-first;
        // A physical contiguous run may still overlap its source. Bound it by
        // the logical gap, then split again on either physical discontinuity.
        for (;count<std::min<std::size_t>({64,gap,recipe.source_slots.size()-first});++count) {
            if (recipe.source_slots[first+count]!=recipe.source_slots[first]+count) break;
            const auto a=addresses.physical_page(address,recipe.source_slots[first+count]);
            const auto b=addresses.physical_page(address,static_cast<std::uint32_t>(first+count));
            from[count]=a;to[count]=b;
            if (count && (pool.contiguous_run_count({from.data(),count+1})!=1 ||
                pool.contiguous_run_count({to.data(),count+1})!=1)) break;
        }
        pool.copy_page_run_planes({from.data(),count},{to.data(),count},recipe.planes,streams);
        if (trace) {
            ++trace->batches;trace->pages+=count;
            trace->bytes+=count*stripe_bytes;
        }
        first+=count;
    }
}
} // namespace ninfer::models::qwen3_5::detail
