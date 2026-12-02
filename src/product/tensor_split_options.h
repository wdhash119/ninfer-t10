#pragma once

#include "ninfer/model_enums.h"
#include "product/option_layers.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

namespace ninfer::product {

// "3,2": the relative size of each tensor-parallel device's share, one positive weight per device in
// --devices. Whether there is one per device is checked against the parsed --devices.
inline std::vector<double> parse_tensor_split(std::string_view text) {
    std::vector<double> weights;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::string_view piece =
            text.substr(start, comma == std::string_view::npos ? std::string_view::npos
                                                               : comma - start);
        double value            = 0.0;
        const auto [end, error] = std::from_chars(piece.data(), piece.data() + piece.size(), value);
        if (piece.empty() || error != std::errc{} || end != piece.data() + piece.size() ||
            !std::isfinite(value) || value <= 0.0) {
            throw std::invalid_argument("--tensor-split entries must be positive numbers");
        }
        weights.push_back(value);
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    return weights;
}

// "heads" or "positions" (--tensor-attention).
inline TensorAttention parse_tensor_attention(std::string_view text) {
    if (text == "heads") { return TensorAttention::Heads; }
    if (text == "positions") { return TensorAttention::Positions; }
    throw std::invalid_argument("--tensor-attention must be heads or positions");
}

inline constexpr std::string_view kTensorAttentionHelp =
    "  --tensor-attention heads|positions  with --tensor-parallel, divide each\n"
    "                                attention layer by KV heads (default; devices\n"
    "                                past the KV heads hold none), or by cache pages:\n"
    "                                every device holds every head of its pages and\n"
    "                                the devices merge their partial outputs\n";

// "contiguous" or "hot" (--expert-placement).
inline ExpertPlacement parse_expert_placement(std::string_view text) {
    if (text == "contiguous") { return ExpertPlacement::Contiguous; }
    if (text == "hot") { return ExpertPlacement::Hot; }
    throw std::invalid_argument("--expert-placement must be contiguous or hot");
}

inline constexpr std::string_view kExpertPlacementHelp =
    "  --expert-placement contiguous|hot  with --tensor-parallel over Gemma 4, Flint\n"
    "                                or Inkling 2 device experts, which experts each\n"
    "                                device holds: a run of consecutive experts\n"
    "                                (default), or each layer's most routed on the\n"
    "                                first device, the next on the next, by\n"
    "                                --expert-profile or the built-in profile; each\n"
    "                                device holds as many either way\n";

// "auto", "host", "peer-read" or "peer-write" (--tensor-parallel-transport).
inline TensorParallelTransport parse_tensor_parallel_transport(std::string_view text) {
    if (text == "auto") { return TensorParallelTransport::Auto; }
    if (text == "host") { return TensorParallelTransport::Host; }
    if (text == "peer-read") { return TensorParallelTransport::PeerRead; }
    if (text == "peer-write") { return TensorParallelTransport::PeerWrite; }
    throw std::invalid_argument(
        "--tensor-parallel-transport must be auto, host, peer-read or peer-write");
}

inline constexpr std::string_view kTensorParallelTransportHelp =
    "  --tensor-parallel-transport auto|host|peer-read|peer-write\n"
    "                                with --tensor-parallel, how the devices exchange\n"
    "                                their partial sums: through host memory, by\n"
    "                                reading or by writing each other's memory (peer\n"
    "                                access), or by whichever was fastest at each\n"
    "                                size when timed at startup (default: auto)\n";

// "fp32", "bf16" or "int8" (--tensor-parallel-prompt-partials).
inline TensorParallelPartials parse_tensor_parallel_partials(std::string_view text) {
    if (text == "fp32") { return TensorParallelPartials::Fp32; }
    if (text == "bf16") { return TensorParallelPartials::Bf16; }
    if (text == "int8") { return TensorParallelPartials::Int8; }
    throw std::invalid_argument("--tensor-parallel-prompt-partials must be fp32, bf16 or int8");
}

// The same three values for --tensor-parallel-decode-partials.
inline TensorParallelPartials parse_tensor_parallel_decode_partials(std::string_view text) {
    if (text == "fp32") { return TensorParallelPartials::Fp32; }
    if (text == "bf16") { return TensorParallelPartials::Bf16; }
    if (text == "int8") { return TensorParallelPartials::Int8; }
    throw std::invalid_argument("--tensor-parallel-decode-partials must be fp32, bf16 or int8");
}

inline constexpr std::string_view kTensorParallelPartialsHelp =
    "  --tensor-parallel-prompt-partials fp32|bf16|int8\n"
    "                                with --tensor-parallel on a Qwen3.5-core model or\n"
    "                                Qwen3.8-Flash-Next, how a prompt chunk's partial\n"
    "                                sums cross between the GPUs: bf16 moves half\n"
    "                                their bytes and int8 (blocks of 32 values with a\n"
    "                                scale) 9/32, but each rounds every device's\n"
    "                                partial, so prompt outputs differ (default: fp32)\n";

// A decode round's partials. They are far smaller than a prompt chunk's, and rounding them changes
// which route is fastest at their size: an exchange holds the routes it timed with rounded partials
// separately (`rounded_bands` in core/tensor_parallel.h) and an exchange of rounded partials takes
// its route from those, so this option buys a different route as well as fewer bytes.
inline constexpr std::string_view kTensorParallelDecodePartialsHelp =
    "  --tensor-parallel-decode-partials fp32|bf16|int8\n"
    "                                with --tensor-parallel, how a decode round's\n"
    "                                partial sums cross between the GPUs, in the same\n"
    "                                three formats; the exchange times the rounded\n"
    "                                routes at startup and takes the fastest at a\n"
    "                                decode round's size (default: fp32)\n";

inline constexpr std::string_view kInvariantAttentionHelp =
    "  --invariant-attention         attention outputs independent of decode width,\n"
    "                                verification window and batch (Qwen3.5-core)\n";

// The checks --tensor-split needs once --devices and --tensor-parallel are known.
inline void check_tensor_split(const std::vector<double>& weights, std::size_t devices,
                               bool tensor_parallel) {
    if (weights.empty()) { return; }
    if (!tensor_parallel) {
        throw OptionConflict({"tensor-split", "tensor-parallel"},
                             "--tensor-split needs --tensor-parallel");
    }
    if (weights.size() != devices) {
        throw OptionConflict({"tensor-split", "devices"},
                             "--tensor-split needs one weight per device in --devices");
    }
}

inline void check_tensor_attention(TensorAttention mode, bool tensor_parallel) {
    if (mode == TensorAttention::Positions && !tensor_parallel) {
        throw OptionConflict({"tensor-attention", "tensor-parallel"},
                             "--tensor-attention needs --tensor-parallel");
    }
}

inline void check_expert_placement(ExpertPlacement placement, bool tensor_parallel) {
    if (placement != ExpertPlacement::Contiguous && !tensor_parallel) {
        throw OptionConflict({"expert-placement", "tensor-parallel"},
                             "--expert-placement needs --tensor-parallel");
    }
}

inline void check_tensor_parallel_transport(TensorParallelTransport transport,
                                            bool tensor_parallel) {
    if (transport != TensorParallelTransport::Auto && !tensor_parallel) {
        throw OptionConflict({"tensor-parallel-transport", "tensor-parallel"},
                             "--tensor-parallel-transport needs --tensor-parallel");
    }
}

inline void check_tensor_parallel_partials(TensorParallelPartials partials, bool tensor_parallel,
                                           const char* setting
                                           = "tensor-parallel-prompt-partials") {
    if (partials != TensorParallelPartials::Fp32 && !tensor_parallel) {
        throw OptionConflict({setting, "tensor-parallel"},
                             std::string("--") + setting + " needs --tensor-parallel");
    }
}

// A prompt chunk and a decode round may round their partials to different formats: the exchange
// holds one rounded copy per slot, but `rounded_bytes` sizes it for whichever of BF16 and Int8 is
// wider, and each pass rounds at its own format. The only real constraint is that both fit that
// copy, which every format except FP32 does (FP32 means "do not round at all", so it needs no copy).
// What mixed formats do cost is calibration accuracy: the bands are timed for the format the
// exchange was built with, and the other pass routes on those times at its own byte count.
inline TensorParallelPartials tensor_parallel_rounded_calibration(
    TensorParallelPartials prompt, TensorParallelPartials decode) noexcept {
    // Bytes one value costs rounded; FP32 means "not rounded", so it needs no calibration at all.
    const auto width = [](TensorParallelPartials partials) noexcept {
        return partials == TensorParallelPartials::Bf16 ? 2
               : partials == TensorParallelPartials::Int8 ? 1
                                                          : 0;
    };
    return width(prompt) >= width(decode) ? prompt : decode;
}

} // namespace ninfer::product
