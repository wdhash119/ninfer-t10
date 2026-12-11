#include "artifact/layouts.h"

#include "artifact/formats.h"
#include "artifact/schema.h"

namespace ninfer::artifact {

WeightGeometry describe_tensor(const TensorObject& object, bool allow_prepacked,
                               std::uint64_t stored_alignment) {
    if (stored_alignment == 0) { throw ArtifactError(object.id + ": stored alignment is 0"); }
    try {
        auto geometry = weight_geometry(parse_format(object.format),
                                        parse_layout(object.layout, allow_prepacked), object.shape,
                                        object.divisors);
        // The stored offset is checked against the alignment the container keeps, not against the
        // one the materialized placement takes: they differ for a weight that stays where another
        // format wrote it. The geometry's own alignment is left at what a placement needs.
        if (geometry.bytes != object.bytes || object.offset % stored_alignment) {
            throw ArtifactError("encoded size or object alignment differs from layout");
        }
        return geometry;
    } catch (const std::exception& error) { throw ArtifactError(object.id + ": " + error.what()); }
}

} // namespace ninfer::artifact
