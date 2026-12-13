#pragma once

#include "artifact/reader.h"
#include "artifact/schema.h"
#include "artifact/sidecar.h"
#include "models/load_options.h"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5::loading {

using Directory      = artifact::Directory;
using TensorObjects  = std::vector<std::string>;
using DerivedObjects = std::vector<artifact::DerivedObject>;

// What a GGUF release states and what an artifact states are different sets. A GGUF names tensors;
// an artifact names the logical parameters a model reads, says which bytes of which object each one
// covers, and records the activation each multiplies. Between the two sits everything llama.cpp's
// exporter did to the rows -- query and gate interleaved per head, value heads tiled, a norm stored
// as `1 + w` -- and the fields a GGUF's metadata never carried: the component config, and the
// tokenizer the frontend needs.
//
// A plan is that missing half, built from the container the Reader already opened. Most of it adds no
// bytes at all: every parameter it binds is covered by runs of objects the entry holds, so the Binder,
// the materializer and the Ops read a GGUF through exactly the routes they use for an artifact. The
// rest is computed -- an object whose values come from another object's, because the release stores
// them in a form the model does not read -- and it is computed rather than written, which is what
// keeps a release loadable without a preprocessed copy of it.
struct GgufDensePlan {
    // The parts of a directory a GGUF lacks: `components` (the text config), `bindings` and `uses`.
    Directory directory;
    // The objects the plan computes: each names the object it produces, the object it reads, and the
    // transformation between them. They enter the entry as objects, so a parameter can be bound to one
    // exactly as it would be to a stored object -- and a sidecar can later hold the same bytes, because
    // an object that names its source and its transform states what a cached copy is a copy of.
    DerivedObjects derived;
    // Tensors the release holds that this plan cannot bind, each as `tensor: reason`. A plan reports
    // them rather than binding them wrongly, and a caller that wants the whole model has to hear the
    // list: it is the difference between serving this release and converting it.
    TensorObjects deferred;
};

// The plan for a Qwen3.5 GGUF kept in its own ggml blocks (`tools/convert/gguf_blocks.py`'s recipes):
// every projection copied row for row, with the exporter's row conventions undone by selecting runs
// rather than by moving bytes. The name is the dense recipe's; the plan reads a routed checkpoint as
// well, where a block's FFN is one bank per projection and each expert's parameters are one contiguous
// run of that bank -- the order `load/bindings.h` states for a bank matrix, and the reason routing needs
// no fused parent, no computed object and no column gather: an expert's `down` multiplies its own
// intermediate rows, which are contiguous and untiled.
//
// `hf_config_json` is the checkpoint's `config.json`, which the release does not replace: a GGUF's
// metadata names widths and head counts, but the norm epsilon, the RoPE parameters, the layer pattern
// and the tied-or-untied answer come from the config. That file is a Hugging Face config and the
// loader reads the canonical text config an artifact states, so it is mapped first -- the architecture
// names this family in, the text fields a multimodal checkpoint nests one level down, the defaults a
// checkpoint may leave out, and the values this model's mathematics fixes rather than carries
// (`normalize_checkpoint_config`). The two are checked against each other where both speak, so a
// config paired with the wrong release fails here instead of producing a model that computes nonsense.
//
// Throws `artifact::ArtifactError` when the container is not a Qwen3.5 GGUF, or when a tensor it needs
// is absent or shaped for another geometry. Parameters whose stored values are not the
// values the model reads, and where no selection of rows can say them -- the `1 + w` norms, `ssm_a`'s
// logarithm, a conv1d stored channel-last with its value heads tiled -- are bound to computed objects,
// as are the two that are not stored at all: the column array `ssm_out`'s tiled rows are gathered
// through, and a condensed table's padding rows. What is left in `deferred` is what no host
// computation at load time can supply: a control quantised where the Engine wants BF16 words, a table
// with more rows than the model indexes, and a weight no parameter of the model reads.
[[nodiscard]] GgufDensePlan plan_dense_gguf(const artifact::Reader& reader,
                                            std::string_view hf_config_json);

// The sidecar a Reader should open for these options. An unset directory is no cache at all, which is
// also what a `SidecarMode::Off` run means, so a load that is not caching leaves no files behind.
[[nodiscard]] artifact::SidecarOptions gguf_sidecar_options(const models::LoadOptions& options);

// Give a GGUF entry the semantics its container cannot state, so that the ordinary loading path -- the
// component config, the resources, the Bindings a Program reads -- sees the same Directory it would see
// for a NInfer artifact. A `.ninfer` entry is left alone: it states its own semantics, and imposing a
// plan on it would be a second claim about what its bytes mean, made from a weaker source.
//
// Reads the checkpoint's `config.json` from `options.gguf_hf_dir`, which is therefore required. Throws
// when the release holds a weight no binding and no computation covers -- the difference between serving
// this release and converting it is a list of tensor names, so the list is the message.
void adopt_gguf_plan(artifact::Reader& reader, const models::LoadOptions& options);

} // namespace ninfer::models::qwen3_5::loading
