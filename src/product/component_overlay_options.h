#pragma once

// Component overlay flags shared by ninfer, ninfer-serve, and ninfer-perplexity:
// attach independent NInfer v3 component overlays (Vision tower, MTP/DFlash2/DSpark
// draft head, loop adapter, etc.) onto a standalone text artifact at load time.

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::product {

// Help lines in the 32-column layout used by ninfer, ninfer-serve, and ninfer-perplexity.
inline constexpr const char* kComponentOverlayHelp =
    "  --overlay PATH                Attach an independent component overlay (.ninfer\n"
    "                                with metadata.overlay=true, e.g. vision, mtp,\n"
    "                                dflash2, dspark, loop); repeatable, applied in order\n"
    "  --vision-model PATH           Attach a standalone Vision tower overlay (.ninfer);\n"
    "                                equivalent to --overlay PATH\n"
    "  --draft-overlay PATH          Attach a standalone MTP / DFlash2 / DSpark draft\n"
    "                                overlay (.ninfer); equivalent to --overlay PATH\n";

// Applies `option` when it is one of the component overlay flags, reading its path from
// `value()`; returns false when unrecognized.
template <class Value>
bool parse_component_overlay_option(std::string_view option,
                                    std::vector<std::filesystem::path>& overlays,
                                    Value&& value) {
    if (option != "--overlay" && option != "--vision-model" && option != "--draft-overlay") {
        return false;
    }
    const std::string path(value());
    if (path.empty()) { throw std::invalid_argument(std::string(option) + " needs a path"); }
    overlays.emplace_back(path);
    return true;
}

} // namespace ninfer::product
