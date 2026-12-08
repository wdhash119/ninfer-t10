#include "artifact/schema.h"

#include "artifact/xxh3.h"
#include "core/weight_view.h"

#include <algorithm>
#include <set>
#include <unordered_set>

namespace ninfer::artifact {

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw ArtifactError(std::string(label) + " overflows u64");
    }
    return a + b;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (a && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw ArtifactError(std::string(label) + " overflows u64");
    }
    return a * b;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment, std::string_view label) {
    if (!alignment) { throw ArtifactError(std::string(label) + ": zero alignment"); }
    return checked_add(value, alignment - 1, label) / alignment * alignment;
}

void require_members(const Json& value, std::initializer_list<std::string_view> required,
                     std::initializer_list<std::string_view> optional, std::string_view label) {
    if (!value.is_object()) { throw ArtifactError(std::string(label) + " must be an object"); }
    for (const auto key : required) {
        if (!value.contains(key)) {
            throw ArtifactError(std::string(label) + ": missing " + std::string(key));
        }
    }
    for (const auto& [key, unused] : value.items()) {
        if (std::find(required.begin(), required.end(), key) == required.end() &&
            std::find(optional.begin(), optional.end(), key) == optional.end()) {
            throw ArtifactError(std::string(label) + ": unknown member " + key);
        }
    }
}

std::string require_id(const Json& value, std::string_view label) {
    if (!value.is_string()) { throw ArtifactError(std::string(label) + " must be a string"); }
    auto result = value.get<std::string>();
    if (result.empty() || result.find('\0') != std::string::npos) {
        throw ArtifactError(std::string(label) + " must be nonempty without NUL");
    }
    return result;
}

std::uint64_t require_u64(const Json& value, std::string_view label, bool positive) {
    if (!value.is_number_integer() ||
        (!value.is_number_unsigned() && value.get<std::int64_t>() < 0)) {
        throw ArtifactError(std::string(label) + " must be a nonnegative integer");
    }
    const auto result = value.get<std::uint64_t>();
    if (positive && !result) { throw ArtifactError(std::string(label) + " must be positive"); }
    return result;
}

const std::string& object_id(const Object& object) {
    return std::visit([](const auto& item) -> const std::string& { return item.id; }, object);
}

std::uint64_t object_offset(const Object& object) {
    return std::visit([](const auto& item) { return item.offset; }, object);
}

std::uint64_t object_bytes(const Object& object) {
    return std::visit([](const auto& item) { return item.bytes; }, object);
}

std::uint64_t object_stored_bytes(const Object& object) {
    return std::visit(
        [](const auto& item) {
            return item.compression ? item.compression->stored_bytes : item.bytes;
        },
        object);
}

const std::optional<std::uint64_t>& object_xxh3(const Object& object) {
    return std::visit(
        [](const auto& item) -> const std::optional<std::uint64_t>& { return item.xxh3; }, object);
}

const std::optional<ObjectCompression>& object_compression(const Object& object) {
    return std::visit(
        [](const auto& item) -> const std::optional<ObjectCompression>& {
            return item.compression;
        },
        object);
}

const std::optional<IoHint>& object_io_hint(const Object& object) {
    return std::visit(
        [](const auto& item) -> const std::optional<IoHint>& { return item.io_hint; }, object);
}

const Object& Directory::object(ObjectHandle handle) const {
    if (handle.index >= objects.size()) { throw ArtifactError("invalid object handle"); }
    return objects[handle.index];
}

const TensorObject& Directory::tensor(ObjectHandle handle) const {
    const auto* result = std::get_if<TensorObject>(&object(handle));
    if (!result) { throw ArtifactError("object does not reference a tensor"); }
    return *result;
}

const Component& Directory::component(std::string_view name) const {
    const auto found = components.find(name);
    if (found == components.end()) {
        throw ArtifactError("missing component " + std::string(name));
    }
    return found->second;
}

Json parse_json(std::string_view text, std::string_view label) {
    // The DOM callback parser scans a parent for discarded values after each object. Large
    // binding maps then take quadratic time even though our callback never discards anything.
    // Validate keys with the public SAX interface, then build the DOM without that callback.
    struct UniqueKeys final : nlohmann::json_sax<Json> {
        explicit UniqueKeys(std::string_view name) : label(name) {}
        std::string_view label;
        std::vector<std::unordered_set<std::string>> members;
        bool null() override { return true; }
        bool boolean(bool) override { return true; }
        bool number_integer(number_integer_t) override { return true; }
        bool number_unsigned(number_unsigned_t) override { return true; }
        bool number_float(number_float_t, const string_t&) override { return true; }
        bool string(string_t&) override { return true; }
        bool binary(binary_t&) override { return true; }
        bool start_object(std::size_t) override {
            members.emplace_back();
            return true;
        }
        bool key(string_t& key) override {
            if (!members.back().insert(key).second) {
                throw ArtifactError(std::string(label) + ": duplicate JSON member " + key);
            }
            return true;
        }
        bool end_object() override {
            members.pop_back();
            return true;
        }
        bool start_array(std::size_t) override { return true; }
        bool end_array() override { return true; }
        bool parse_error(std::size_t, const std::string&, const Json::exception& error) override {
            throw ArtifactError(std::string(label) + ": " + error.what());
        }
    };
    try {
        UniqueKeys keys(label);
        (void)Json::sax_parse(text.begin(), text.end(), &keys);
        return Json::parse(text.begin(), text.end());
    } catch (const Json::exception& error) {
        throw ArtifactError(std::string(label) + ": " + error.what());
    }
}

namespace {

std::string require_string(const Json& value, std::string_view label) {
    if (!value.is_string()) { throw ArtifactError(std::string(label) + " must be a string"); }
    auto result = value.get<std::string>();
    if (result.find('\0') != std::string::npos) {
        throw ArtifactError(std::string(label) + " must not contain NUL");
    }
    return result;
}

bool require_bool(const Json& value, std::string_view label) {
    if (!value.is_boolean()) { throw ArtifactError(std::string(label) + " must be a boolean"); }
    return value.get<bool>();
}

std::uint64_t require_xxh3(const Json& value, std::string_view label) {
    const auto text   = require_id(value, label);
    const auto parsed = parse_xxh3_hex(text);
    if (!parsed) {
        throw ArtifactError(std::string(label) + " must be 16 lowercase hexadecimal digits");
    }
    return *parsed;
}

ObjectCompression parse_compression(const Json& value, std::uint64_t logical_bytes,
                                    std::string_view label) {
    require_members(value, {"codec", "stored_bytes", "chunk_bytes", "chunk_stored_bytes"},
                    {"chunk_xxh3"}, label);
    ObjectCompression out;
    out.codec = parse_compression_codec(require_id(value.at("codec"), label));
    if (out.codec == CompressionCodec::None) {
        throw ArtifactError(std::string(label) + ": compression codec cannot be none");
    }
    out.stored_bytes = require_u64(value.at("stored_bytes"), label, true);
    out.chunk_bytes  = require_u64(value.at("chunk_bytes"), label, true);
    const auto& chunks = value.at("chunk_stored_bytes");
    if (!chunks.is_array() || chunks.empty()) {
        throw ArtifactError(std::string(label) + ": chunk_stored_bytes must be a nonempty array");
    }
    const std::uint64_t expected_chunks =
        checked_add(logical_bytes, out.chunk_bytes - 1, label) / out.chunk_bytes;
    if (chunks.size() != expected_chunks) {
        throw ArtifactError(std::string(label) +
                            ": chunk count differs from logical size / chunk_bytes");
    }
    out.chunk_stored_bytes.reserve(chunks.size());
    out.chunk_stored_offsets.reserve(chunks.size());
    std::uint64_t running = 0;
    for (const auto& entry : chunks) {
        const std::uint64_t sz = require_u64(entry, label, true);
        out.chunk_stored_offsets.push_back(running);
        out.chunk_stored_bytes.push_back(sz);
        running = checked_add(running, sz, label);
    }
    if (running != out.stored_bytes) {
        throw ArtifactError(std::string(label) +
                            ": sum of chunk_stored_bytes differs from stored_bytes");
    }
    if (value.contains("chunk_xxh3")) {
        const auto& hashes = value.at("chunk_xxh3");
        if (!hashes.is_array() || hashes.size() != chunks.size()) {
            throw ArtifactError(std::string(label) +
                                ": chunk_xxh3 length must match chunk_stored_bytes");
        }
        out.chunk_xxh3.reserve(hashes.size());
        for (const auto& h : hashes) { out.chunk_xxh3.push_back(require_xxh3(h, label)); }
    }
    return out;
}

IoHint parse_io_hint(const Json& value, std::string_view label) {
    require_members(value, {},
                    {"access_pattern", "sector_alignment", "read_unit_bytes",
                     "recommended_queue_depth", "gds_eligible", "prefer_direct", "stage",
                     "tp_rank"},
                    label);
    IoHint hint;
    if (value.contains("access_pattern")) {
        const auto pattern = require_id(value.at("access_pattern"), label);
        if (pattern == "sequential_load") {
            hint.access_pattern = IoAccessPattern::SequentialLoad;
        } else if (pattern == "random_row") {
            hint.access_pattern = IoAccessPattern::RandomRow;
        } else if (pattern == "expert_block") {
            hint.access_pattern = IoAccessPattern::ExpertBlock;
        } else if (pattern == "cold_resource") {
            hint.access_pattern = IoAccessPattern::ColdResource;
        } else {
            throw ArtifactError(std::string(label) + ": unknown access_pattern " + pattern);
        }
    }
    if (value.contains("sector_alignment")) {
        hint.sector_alignment = require_u64(value.at("sector_alignment"), label, true);
        if ((hint.sector_alignment & (hint.sector_alignment - 1)) != 0) {
            throw ArtifactError(std::string(label) + ": sector_alignment must be a power of two");
        }
    }
    if (value.contains("read_unit_bytes")) {
        hint.read_unit_bytes = require_u64(value.at("read_unit_bytes"), label);
    }
    if (value.contains("recommended_queue_depth")) {
        const auto qd = require_u64(value.at("recommended_queue_depth"), label, true);
        if (qd > 1024) {
            throw ArtifactError(std::string(label) + ": recommended_queue_depth exceeds 1024");
        }
        hint.recommended_queue_depth = static_cast<std::uint32_t>(qd);
    }
    if (value.contains("gds_eligible")) {
        hint.gds_eligible = require_bool(value.at("gds_eligible"), label);
    }
    if (value.contains("prefer_direct")) {
        hint.prefer_direct = require_bool(value.at("prefer_direct"), label);
    }
    if (value.contains("stage")) {
        const auto st = require_u64(value.at("stage"), label);
        if (st > std::numeric_limits<std::uint32_t>::max()) {
            throw ArtifactError(std::string(label) + ": stage overflows u32");
        }
        hint.stage = static_cast<std::uint32_t>(st);
    }
    if (value.contains("tp_rank")) {
        const auto rank = require_u64(value.at("tp_rank"), label);
        if (rank > std::numeric_limits<std::uint32_t>::max()) {
            throw ArtifactError(std::string(label) + ": tp_rank overflows u32");
        }
        hint.tp_rank = static_cast<std::uint32_t>(rank);
    }
    return hint;
}

Shape parse_shape(const Json& value, std::string_view label) {
    if (!value.is_array() || value.size() > 16) {
        throw ArtifactError(std::string(label) + ": shape must have rank 0 through 16");
    }
    Shape out;
    std::uint64_t elements = 1;
    for (const auto& item : value) {
        const auto dim = require_u64(item, label, true);
        elements       = checked_mul(elements, dim, label);
        out.push_back(dim);
    }
    return out;
}

ObjectHandle reference(const Directory& directory, const Json& value, std::string_view label,
                       bool tensor) {
    const auto name  = require_id(value, label);
    const auto found = directory.object_index.find(name);
    if (found == directory.object_index.end()) {
        throw ArtifactError(std::string(label) + ": missing object " + name);
    }
    if (std::holds_alternative<TensorObject>(directory.object(found->second)) != tensor) {
        throw ArtifactError(std::string(label) + ": wrong object kind for " + name);
    }
    return found->second;
}

Binding parse_binding(const Directory& directory, const Json& value, std::string_view label) {
    if (!value.is_object()) {
        throw ArtifactError(std::string(label) + ": expected Binding object");
    }
    Binding out;
    if (value.size() == 1 && value.contains("object")) {
        const auto handle  = reference(directory, value.at("object"), label, true);
        const auto& object = directory.tensor(handle);
        out.whole_object   = true;
        out.elements       = weight_element_count(object.shape);
        out.parts.push_back({handle, 0, out.elements});
        return out;
    }
    require_members(value, {"parts"}, {}, label);
    const auto& parts = value.at("parts");
    if (!parts.is_array() || parts.empty()) {
        throw ArtifactError(std::string(label) + ": parts must be a nonempty array");
    }
    for (const auto& part : parts) {
        require_members(part, {"object", "range"}, {}, label);
        const auto handle  = reference(directory, part.at("object"), label, true);
        const auto& bounds = part.at("range");
        if (!bounds.is_array() || bounds.size() != 2) {
            throw ArtifactError(std::string(label) + ": range must contain two integers");
        }
        const auto begin = require_u64(bounds[0], label);
        const auto end   = require_u64(bounds[1], label);
        if (begin >= end || end > weight_element_count(directory.tensor(handle).shape)) {
            throw ArtifactError(std::string(label) + ": Part exceeds source logical elements");
        }
        out.elements = checked_add(out.elements, end - begin, label);
        out.parts.push_back({handle, begin, end});
    }
    return out;
}

ActivationPolicy parse_activation_policy(const Json& value, std::string_view label) {
    const auto policy = require_id(value, label);
    if (policy == "A16Only") { return ActivationPolicy::A16Only; }
    if (policy == "AllowA8") { return ActivationPolicy::AllowA8; }
    if (policy == "AllowA4") { return ActivationPolicy::AllowA4; }
    throw ArtifactError(std::string(label) + ": unknown activation policy " + policy);
}

void parse_files(Directory& out, const Json& files, std::string_view entry_name) {
    if (!files.is_array() || files.empty()) {
        throw ArtifactError("files must be a nonempty array");
    }
    std::set<std::string, std::less<>> names{std::string(entry_name)};
    for (const auto& value : files) {
        require_members(value, {"path", "payload_bytes"}, {}, "file");
        FileRecord file;
        if (out.files.empty()) {
            if (!value.at("path").is_null()) { throw ArtifactError("files[0].path must be null"); }
        } else {
            file.path        = require_id(value.at("path"), "file path");
            const auto& path = *file.path;
            if (path == "." || path == ".." || path.find('/') != std::string::npos ||
                path.find('\\') != std::string::npos || !names.insert(path).second) {
                throw ArtifactError("invalid or duplicate sibling filename: " + path);
            }
        }
        file.payload_bytes = require_u64(value.at("payload_bytes"), "file payload bytes", true);
        file.logical_begin = out.payload_bytes;
        out.payload_bytes =
            checked_add(out.payload_bytes, file.payload_bytes, "total payload bytes");
        out.files.push_back(std::move(file));
    }
}

void parse_objects(Directory& out, const Json& objects) {
    if (!objects.is_array() || objects.empty()) {
        throw ArtifactError("objects must be a nonempty array");
    }
    std::uint64_t previous_end = 0;
    for (const auto& value : objects) {
        if (!value.is_object() || !value.contains("kind")) {
            throw ArtifactError("invalid object descriptor");
        }
        const auto kind = require_id(value.at("kind"), "object kind");
        if (kind == "tensor") {
            require_members(value, {"id", "kind", "shape", "format", "layout", "offset", "bytes"},
                            {"divisors", "xxh3", "compression", "io_hint"}, "tensor");
        } else if (kind == "resource") {
            require_members(value, {"id", "kind", "encoding", "offset", "bytes"},
                            {"xxh3", "compression", "io_hint"}, "resource");
        } else {
            throw ArtifactError("unknown object kind " + kind);
        }
        auto id           = require_id(value.at("id"), "object id");
        const auto offset = require_u64(value.at("offset"), id);
        const auto bytes  = require_u64(value.at("bytes"), id, true);

        std::optional<std::uint64_t> xxh3;
        if (value.contains("xxh3")) { xxh3 = require_xxh3(value.at("xxh3"), id + ".xxh3"); }
        std::optional<ObjectCompression> compression;
        if (value.contains("compression")) {
            compression = parse_compression(value.at("compression"), bytes, id + ".compression");
        }
        std::optional<IoHint> io_hint;
        if (value.contains("io_hint")) {
            io_hint = parse_io_hint(value.at("io_hint"), id + ".io_hint");
        }

        const std::uint64_t stored = compression ? compression->stored_bytes : bytes;
        const auto end             = checked_add(offset, stored, id);
        if (offset < previous_end || end > out.payload_bytes) {
            throw ArtifactError(id + ": object overlaps, is out of order or exceeds payload");
        }
        if (!out.object_index.emplace(id, ObjectHandle{out.objects.size()}).second) {
            throw ArtifactError("duplicate object id " + id);
        }
        previous_end = end;
        if (kind == "tensor") {
            const std::uint64_t divisors =
                value.contains("divisors") ? require_u64(value.at("divisors"), id, true) : 1;
            out.objects.emplace_back(TensorObject{
                id, parse_shape(value.at("shape"), id), require_id(value.at("format"), id),
                require_id(value.at("layout"), id), offset, bytes, divisors, xxh3,
                std::move(compression), std::move(io_hint)});
        } else {
            out.objects.emplace_back(ResourceObject{
                id, require_id(value.at("encoding"), id), offset, bytes, xxh3,
                std::move(compression), std::move(io_hint)});
        }
    }
}

void parse_components(Directory& out, const Json& values, DirectoryRole role) {
    if (!values.is_object() || values.empty()) {
        throw ArtifactError("components must be a nonempty object");
    }
    for (const auto& [name, value] : values.items()) {
        (void)require_id(Json(name), "component id");
        require_members(value, {"config"}, {"target", "resources", "proposal"}, name);
        Component component;
        component.config = value.at("config");
        if (!component.config.is_object()) {
            throw ArtifactError(name + ": config must be an object");
        }
        if (value.contains("target")) {
            component.target = require_id(value.at("target"), name + " target");
            if (role == DirectoryRole::Artifact && !values.contains(*component.target)) {
                throw ArtifactError(name + ": missing target " + *component.target);
            }
            if (role == DirectoryRole::Overlay && values.contains(*component.target)) {
                throw ArtifactError(name + ": an overlay component targets a base component");
            }
        } else if (role == DirectoryRole::Overlay) {
            throw ArtifactError(name + ": an overlay component needs a target");
        }
        if (value.contains("resources")) {
            const auto& resources = value.at("resources");
            if (!resources.is_object()) {
                throw ArtifactError(name + ": resources must be an object");
            }
            for (const auto& [rrole, ref] : resources.items()) {
                (void)require_id(Json(rrole), "resource role");
                component.resources.emplace(rrole, reference(out, ref, name + "/" + rrole, false));
            }
        }
        if (value.contains("proposal")) {
            if (name != "text") { throw ArtifactError("only text may declare proposal"); }
            const auto& p = value.at("proposal");
            require_members(p, {"domain"}, {"rows"}, "proposal");
            const auto domain = require_id(p.at("domain"), "proposal domain");
            if (domain == "full" && !p.contains("rows")) {
                component.proposal = Proposal{};
            } else if (domain == "indexed" && p.contains("rows")) {
                component.proposal =
                    Proposal{true, require_u64(p.at("rows"), "proposal rows", true)};
            } else {
                throw ArtifactError(
                    "proposal must be full without rows or indexed with positive rows");
            }
        }
        out.components.emplace(name, std::move(component));
    }
}

void parse_binding_banks(Directory& out, const Json& banks) {
    if (!banks.is_array()) { throw ArtifactError("binding_banks must be an array"); }
    out.binding_bank_count = banks.size();
    for (const auto& bank : banks) {
        require_members(
            bank, {"name_prefix", "name_suffix", "index_begin", "count", "elements", "begin",
                   "stride"},
            {"object", "objects", "index_step", "whole_object"}, "binding_bank");
        const auto prefix      = require_string(bank.at("name_prefix"), "binding_bank.name_prefix");
        const auto suffix      = require_string(bank.at("name_suffix"), "binding_bank.name_suffix");
        const auto index_begin = require_u64(bank.at("index_begin"), "binding_bank.index_begin");
        const auto index_step =
            bank.contains("index_step") ? require_u64(bank.at("index_step"), "binding_bank.index_step", true) : 1;
        const auto count    = require_u64(bank.at("count"), "binding_bank.count", true);
        const auto elements = require_u64(bank.at("elements"), "binding_bank.elements", true);
        const auto begin    = require_u64(bank.at("begin"), "binding_bank.begin");
        const auto stride   = require_u64(bank.at("stride"), "binding_bank.stride", true);
        const bool whole =
            bank.contains("whole_object") ? require_bool(bank.at("whole_object"), "binding_bank.whole_object") : false;
        const bool has_one  = bank.contains("object");
        const bool has_many = bank.contains("objects");
        if (has_one == has_many) {
            throw ArtifactError("binding_bank must specify exactly one of object or objects");
        }
        std::vector<ObjectHandle> targets;
        if (has_one) {
            targets.push_back(reference(out, bank.at("object"), "binding_bank.object", true));
        } else {
            const auto& arr = bank.at("objects");
            if (!arr.is_array() || arr.empty()) {
                throw ArtifactError("binding_bank.objects must be a nonempty array");
            }
            targets.reserve(arr.size());
            for (const auto& item : arr) {
                targets.push_back(reference(out, item, "binding_bank.objects", true));
            }
        }
        if (count % targets.size() != 0) {
            throw ArtifactError("binding_bank: count must be divisible by objects length");
        }
        const std::uint64_t per_target = count / targets.size();
        for (std::size_t t = 0; t < targets.size(); ++t) {
            const std::uint64_t obj_elems = weight_element_count(out.tensor(targets[t]).shape);
            const std::uint64_t last_begin =
                checked_add(begin, checked_mul(per_target - 1, stride, "binding_bank stride"),
                            "binding_bank begin");
            const std::uint64_t last_end = checked_add(last_begin, elements, "binding_bank end");
            if (last_end > obj_elems) {
                throw ArtifactError("binding_bank: expanded Part exceeds source logical elements");
            }
            if (whole && (per_target != 1 || begin != 0 || elements != obj_elems)) {
                throw ArtifactError("binding_bank: whole_object requires 1:1 full-object mapping");
            }
        }
        for (std::uint64_t k = 0; k < count; ++k) {
            const std::uint64_t idx =
                checked_add(index_begin, checked_mul(k, index_step, "binding_bank index"),
                            "binding_bank index");
            std::string name = prefix + std::to_string(idx) + suffix;
            if (name.empty()) { throw ArtifactError("binding_bank produced empty parameter name"); }
            const std::size_t stripe    = static_cast<std::size_t>(k / per_target);
            const std::uint64_t local   = k % per_target;
            const std::uint64_t p_begin = begin + local * stride;
            const std::uint64_t p_end   = p_begin + elements;
            Binding b;
            b.whole_object = whole;
            b.elements     = elements;
            b.parts.push_back({targets[stripe], p_begin, p_end});
            if (!out.bindings.emplace(std::move(name), std::move(b)).second) {
                throw ArtifactError("binding_bank: duplicate parameter binding");
            }
        }
    }
}

void parse_use_banks(Directory& out, const Json& banks) {
    if (!banks.is_array()) { throw ArtifactError("use_banks must be an array"); }
    out.use_bank_count = banks.size();
    for (const auto& bank : banks) {
        require_members(
            bank, {"parameter_prefix", "parameter_suffix", "index_begin", "count"},
            {"index_step", "input", "input_prefix", "input_suffix", "activation_policy"},
            "use_bank");
        const auto p_prefix = require_string(bank.at("parameter_prefix"), "use_bank.parameter_prefix");
        const auto p_suffix = require_string(bank.at("parameter_suffix"), "use_bank.parameter_suffix");
        const auto index_begin = require_u64(bank.at("index_begin"), "use_bank.index_begin");
        const auto index_step =
            bank.contains("index_step") ? require_u64(bank.at("index_step"), "use_bank.index_step", true) : 1;
        const auto count = require_u64(bank.at("count"), "use_bank.count", true);

        const bool fixed_input = bank.contains("input");
        const bool templ_input = bank.contains("input_prefix") || bank.contains("input_suffix");
        if (fixed_input == templ_input) {
            throw ArtifactError("use_bank must specify either input or input_prefix/input_suffix");
        }
        std::string fixed_in;
        std::string in_prefix;
        std::string in_suffix;
        if (fixed_input) {
            fixed_in = require_id(bank.at("input"), "use_bank.input");
        } else {
            if (!bank.contains("input_prefix") || !bank.contains("input_suffix")) {
                throw ArtifactError("use_bank templated input needs both input_prefix and input_suffix");
            }
            in_prefix = require_string(bank.at("input_prefix"), "use_bank.input_prefix");
            in_suffix = require_string(bank.at("input_suffix"), "use_bank.input_suffix");
        }
        std::optional<ActivationPolicy> policy;
        if (bank.contains("activation_policy")) {
            policy = parse_activation_policy(bank.at("activation_policy"), "use_bank.activation_policy");
        }
        for (std::uint64_t k = 0; k < count; ++k) {
            const std::uint64_t idx =
                checked_add(index_begin, checked_mul(k, index_step, "use_bank index"),
                            "use_bank index");
            std::string param = p_prefix + std::to_string(idx) + p_suffix;
            std::string inp   = fixed_input ? fixed_in : (in_prefix + std::to_string(idx) + in_suffix);
            if (param.empty() || inp.empty()) {
                throw ArtifactError("use_bank produced empty parameter or input name");
            }
            if (!out.bindings.contains(param)) {
                throw ArtifactError(param + "@" + inp + ": missing parameter");
            }
            Use use;
            use.parameter         = param;
            use.input             = inp;
            use.activation_policy = policy;
            auto key              = std::pair{param, inp};
            if (!out.uses.emplace(std::move(key), std::move(use)).second) {
                throw ArtifactError(param + "@" + inp + ": duplicate Use");
            }
        }
    }
}

void parse_derived_views(Directory& out, const Json& views) {
    if (!views.is_array()) { throw ArtifactError("derived_views must be an array"); }
    for (const auto& entry : views) {
        require_members(entry, {"source_object", "target_arch", "usage", "object"}, {},
                        "derived_view");
        DerivedView dv;
        dv.source_object = reference(out, entry.at("source_object"), "derived_view.source_object", true);
        dv.target_arch   = require_id(entry.at("target_arch"), "derived_view.target_arch");
        dv.usage         = require_id(entry.at("usage"), "derived_view.usage");
        dv.object        = reference(out, entry.at("object"), "derived_view.object", true);
        if (dv.source_object == dv.object) {
            throw ArtifactError("derived_view cannot reference source_object as its own derived object");
        }
        out.derived_views.push_back(std::move(dv));
    }
}

void parse_uses(Directory& out, const Json& values) {
    if (!values.is_array()) { throw ArtifactError("uses must be an array"); }
    for (const auto& value : values) {
        require_members(value, {"parameter", "input"}, {"activation_policy", "auxiliaries"}, "Use");
        Use use;
        use.parameter    = require_id(value.at("parameter"), "Use parameter");
        use.input        = require_id(value.at("input"), "Use input");
        const auto label = use.parameter + "@" + use.input;
        if (!out.bindings.contains(use.parameter)) {
            throw ArtifactError(label + ": missing parameter");
        }
        if (value.contains("activation_policy")) {
            use.activation_policy = parse_activation_policy(value.at("activation_policy"), label);
        }
        if (value.contains("auxiliaries")) {
            const auto& auxiliaries = value.at("auxiliaries");
            if (!auxiliaries.is_object()) {
                throw ArtifactError(label + ": auxiliaries must be an object");
            }
            for (const auto& [role, binding] : auxiliaries.items()) {
                (void)require_id(Json(role), "auxiliary role");
                use.auxiliaries.emplace(role, parse_binding(out, binding, label + "/" + role));
            }
        }
        const auto key = std::pair{use.parameter, use.input};
        if (!out.uses.emplace(key, std::move(use)).second) {
            throw ArtifactError(label + ": duplicate Use");
        }
    }
}

} // namespace

Directory parse_directory(const Json& root, std::string_view entry_name, DirectoryRole role) {
    require_members(root, {"components", "objects", "bindings", "uses", "files"},
                    {"metadata", "provenance", "binding_banks", "use_banks", "derived_views"},
                    "directory");
    const Json* const overlay_flag = root.contains("metadata") && root.at("metadata").is_object() &&
                                             root.at("metadata").contains("overlay")
                                         ? &root.at("metadata").at("overlay")
                                         : nullptr;
    if (overlay_flag != nullptr && !overlay_flag->is_boolean()) {
        throw ArtifactError("metadata.overlay must be a boolean");
    }
    const bool overlay = overlay_flag != nullptr && overlay_flag->get<bool>();
    if (overlay != (role == DirectoryRole::Overlay)) {
        throw ArtifactError(
            std::string(entry_name) +
            (overlay
                 ? ": a component overlay, which runs attached to a base artifact (--overlay / --vision-model / --draft-overlay / --loop-adapter)"
                 : ": not a component overlay"));
    }
    Directory out;
    parse_files(out, root.at("files"), entry_name);
    if (overlay && out.files.size() != 1) {
        throw ArtifactError(std::string(entry_name) + ": a component overlay is one file");
    }
    parse_objects(out, root.at("objects"));
    parse_components(out, root.at("components"), role);
    const auto& bindings = root.at("bindings");
    if (!bindings.is_object()) { throw ArtifactError("bindings must be an object"); }
    for (const auto& [name, value] : bindings.items()) {
        (void)require_id(Json(name), "parameter name");
        out.bindings.emplace(name, parse_binding(out, value, name));
    }
    if (root.contains("binding_banks")) { parse_binding_banks(out, root.at("binding_banks")); }
    parse_uses(out, root.at("uses"));
    if (root.contains("use_banks")) { parse_use_banks(out, root.at("use_banks")); }
    if (root.contains("derived_views")) { parse_derived_views(out, root.at("derived_views")); }
    if (root.contains("metadata")) { out.metadata = root.at("metadata"); }
    if (root.contains("provenance")) { out.provenance = root.at("provenance"); }
    if (!out.metadata.is_object() || !out.provenance.is_object()) {
        throw ArtifactError("metadata and provenance must be objects");
    }
    if (out.metadata.contains("name")) {
        (void)require_id(out.metadata.at("name"), "metadata.name");
    }
    return out;
}

} // namespace ninfer::artifact
