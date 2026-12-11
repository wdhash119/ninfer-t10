#pragma once

#include "core/weight_view.h"

#include <cstdint>

namespace ninfer::artifact {

struct TensorObject;

// A `.ninfer` writer starts every tensor object at a multiple of this, and the Binder folds it into
// the alignment of the placement a kernel finally reads.
inline constexpr std::uint64_t kObjectAlignment = 256;

// Interpret and validate a requested tensor's complete encoded parent.
//
// `stored_alignment` is the alignment the container honors at the object's offset. This separates
// two things the geometry otherwise conflates: where a file is allowed to put an object, and how
// NInfer aligns the storage it materializes the object into. A `.ninfer` file's own writer keeps
// `kObjectAlignment`; a weight already stored where another format put it -- a GGUF tensor, at its
// file's `general.alignment` -- keeps that, and the returned geometry still reports
// `kObjectAlignment`, because the placement the Binder reserves for it is NInfer's own.
[[nodiscard]] WeightGeometry describe_tensor(const TensorObject& object,
                                             bool allow_prepacked = false,
                                             std::uint64_t stored_alignment = kObjectAlignment);

} // namespace ninfer::artifact
