"""V3 and V4 directory records and structural validation, using only the standard library."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import prod
import re
from typing import ClassVar, Mapping, Sequence, TypeAlias

from .layouts import align_up, encoded_size, get_layout

U64_MAX = (1 << 64) - 1
RAW_BYTES_V1 = "raw_bytes_v1"
ACTIVATION_POLICIES = frozenset(("A16Only", "AllowA8", "AllowA4"))
COMPRESSION_CODECS = frozenset(("zstd", "lz4"))
IO_ACCESS_PATTERNS = frozenset(("sequential_load", "random_row", "expert_block", "cold_resource"))


class ArtifactError(ValueError):
    """A directory or file does not satisfy the NInfer v3/v4 contract."""


def integer(value: object, label: str, *, positive: bool = False) -> int:
    minimum = 1 if positive else 0
    if type(value) is not int or not minimum <= value <= U64_MAX:
        raise ArtifactError(f"{label}: expected integer in [{minimum},{U64_MAX}]")
    return value


def identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or "\0" in value:
        raise ArtifactError(f"{label}: expected nonempty string without NUL")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ArtifactError(f"{label}: invalid UTF-8 string") from error
    return value


def _string_no_nul(value: object, label: str) -> str:
    if not isinstance(value, str) or "\0" in value:
        raise ArtifactError(f"{label}: expected string without NUL")
    return value


def shape(value: object, label: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or len(value) > 16:
        raise ArtifactError(f"{label}: expected shape with rank 0 through 16")
    result = tuple(integer(dim, label, positive=True) for dim in value)
    integer(prod(result), f"{label} element count", positive=True)
    return result


def members(
    value: object,
    required: set[str],
    optional: set[str],
    label: str,
) -> dict:
    if not isinstance(value, dict):
        raise ArtifactError(f"{label}: expected object")
    missing = required - value.keys()
    extra = value.keys() - required - optional
    if missing or extra:
        raise ArtifactError(
            f"{label}: missing {sorted(missing)}, unknown {sorted(extra)}"
        )
    return value


def _validate_xxh3(value: object, label: str) -> str:
    s = identifier(value, label)
    if len(s) != 16 or any(c not in "0123456789abcdef" for c in s):
        raise ArtifactError(f"{label}: expected 16 lowercase hex digits")
    return s


def _validate_compression(value: object, logical_bytes: int, label: str) -> dict:
    c = members(
        value,
        {"codec", "stored_bytes", "chunk_bytes", "chunk_stored_bytes"},
        {"chunk_xxh3"},
        label,
    )
    codec = identifier(c["codec"], f"{label}.codec")
    if codec not in COMPRESSION_CODECS:
        raise ArtifactError(f"{label}: unsupported compression codec {codec!r}")
    stored_bytes = integer(c["stored_bytes"], f"{label}.stored_bytes", positive=True)
    chunk_bytes = integer(c["chunk_bytes"], f"{label}.chunk_bytes", positive=True)
    chunks = c["chunk_stored_bytes"]
    if not isinstance(chunks, list) or not chunks:
        raise ArtifactError(f"{label}: chunk_stored_bytes must be nonempty list")
    expected_chunks = (logical_bytes + chunk_bytes - 1) // chunk_bytes
    if len(chunks) != expected_chunks:
        raise ArtifactError(f"{label}: chunk count {len(chunks)} != {expected_chunks}")
    if sum(integer(x, label, positive=True) for x in chunks) != stored_bytes:
        raise ArtifactError(f"{label}: chunk_stored_bytes sum != stored_bytes")
    if "chunk_xxh3" in c:
        hashes = c["chunk_xxh3"]
        if not isinstance(hashes, list) or len(hashes) != len(chunks):
            raise ArtifactError(f"{label}: chunk_xxh3 length mismatch")
        for h in hashes:
            _validate_xxh3(h, f"{label}.chunk_xxh3")
    return c


def _validate_io_hint(value: object, label: str) -> dict:
    h = members(
        value,
        set(),
        {
            "access_pattern",
            "sector_alignment",
            "read_unit_bytes",
            "recommended_queue_depth",
            "gds_eligible",
            "prefer_direct",
            "stage",
            "tp_rank",
        },
        label,
    )
    if "access_pattern" in h:
        pat = identifier(h["access_pattern"], f"{label}.access_pattern")
        if pat not in IO_ACCESS_PATTERNS:
            raise ArtifactError(f"{label}: unknown access_pattern {pat!r}")
    if "sector_alignment" in h:
        sa = integer(h["sector_alignment"], f"{label}.sector_alignment", positive=True)
        if sa & (sa - 1):
            raise ArtifactError(f"{label}: sector_alignment must be power of two")
    if "read_unit_bytes" in h:
        integer(h["read_unit_bytes"], f"{label}.read_unit_bytes")
    if "recommended_queue_depth" in h:
        qd = integer(h["recommended_queue_depth"], f"{label}.recommended_queue_depth", positive=True)
        if qd > 1024:
            raise ArtifactError(f"{label}: recommended_queue_depth > 1024")
    for flag in ("gds_eligible", "prefer_direct"):
        if flag in h and type(h[flag]) is not bool:
            raise ArtifactError(f"{label}.{flag} must be boolean")
    for opt_u in ("stage", "tp_rank"):
        if opt_u in h:
            integer(h[opt_u], f"{label}.{opt_u}")
    return h


@dataclass(frozen=True, slots=True)
class TensorSpec:
    id: str
    shape: tuple[int, ...]
    format: str
    layout: str
    divisors: int = 1


@dataclass(frozen=True, slots=True)
class ResourceSpec:
    id: str
    bytes: int
    encoding: str = RAW_BYTES_V1


@dataclass(frozen=True, slots=True)
class TensorObject:
    id: str
    shape: tuple[int, ...]
    format: str
    layout: str
    offset: int
    bytes: int
    divisors: int = 1
    xxh3: str | None = None
    compression: dict | None = None
    io_hint: dict | None = None
    kind: ClassVar[str] = "tensor"

    @property
    def stored_bytes(self) -> int:
        return self.compression["stored_bytes"] if self.compression else self.bytes

    def to_json(self) -> dict:
        out: dict = {
            "id": self.id,
            "kind": self.kind,
            "shape": list(self.shape),
            "format": self.format,
            "layout": self.layout,
            "offset": self.offset,
            "bytes": self.bytes,
        }
        if self.divisors != 1:
            out["divisors"] = self.divisors
        if self.xxh3 is not None:
            out["xxh3"] = self.xxh3
        if self.compression is not None:
            out["compression"] = self.compression
        if self.io_hint is not None:
            out["io_hint"] = self.io_hint
        return out


@dataclass(frozen=True, slots=True)
class ResourceObject:
    id: str
    encoding: str
    offset: int
    bytes: int
    xxh3: str | None = None
    compression: dict | None = None
    io_hint: dict | None = None
    kind: ClassVar[str] = "resource"

    @property
    def stored_bytes(self) -> int:
        return self.compression["stored_bytes"] if self.compression else self.bytes

    def to_json(self) -> dict:
        out: dict = {
            "id": self.id,
            "kind": self.kind,
            "encoding": self.encoding,
            "offset": self.offset,
            "bytes": self.bytes,
        }
        if self.xxh3 is not None:
            out["xxh3"] = self.xxh3
        if self.compression is not None:
            out["compression"] = self.compression
        if self.io_hint is not None:
            out["io_hint"] = self.io_hint
        return out


ObjectSpec: TypeAlias = TensorSpec | ResourceSpec
ArtifactObject: TypeAlias = TensorObject | ResourceObject


@dataclass(frozen=True, slots=True)
class FileRecord:
    path: str | None
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class Directory:
    components: dict
    objects: tuple[ArtifactObject, ...]
    bindings: dict
    uses: tuple[dict, ...]
    files: tuple[FileRecord, ...]
    metadata: dict
    provenance: dict
    derived_views: tuple[dict, ...] = ()
    binding_bank_count: int = 0
    use_bank_count: int = 0

    @property
    def payload_bytes(self) -> int:
        return sum(file.payload_bytes for file in self.files)

    def to_json(self) -> dict:
        out: dict = {
            "components": self.components,
            "objects": [obj.to_json() for obj in self.objects],
            "bindings": self.bindings,
            "uses": list(self.uses),
            "files": [asdict(file) for file in self.files],
            "metadata": self.metadata,
            "provenance": self.provenance,
        }
        if self.derived_views:
            out["derived_views"] = list(self.derived_views)
        return out


def validate_encoding(obj: ArtifactObject, *, allow_prepacked: bool = False) -> None:
    """Interpret an object only when a consumer requests its encoding."""
    if isinstance(obj, ResourceObject):
        if obj.encoding != RAW_BYTES_V1:
            raise ArtifactError(
                f"{obj.id}: unsupported resource encoding {obj.encoding!r}"
            )
        return
    try:
        layout_name = obj.layout
        if allow_prepacked and layout_name == "row_split_panel4_v1":
            layout_name = "row_split_k128_v1"
        size = encoded_size(layout_name, obj.format, obj.shape, obj.divisors)
        alignment = get_layout(layout_name).alignment
    except (TypeError, ValueError) as error:
        raise ArtifactError(f"{obj.id}: {error}") from error
    integer(size, f"{obj.id} encoded size", positive=True)
    if obj.bytes != size or obj.offset % alignment:
        raise ArtifactError(
            f"{obj.id}: expected {size} encoded bytes and {alignment}-byte alignment, "
            f"got bytes={obj.bytes}, offset={obj.offset}"
        )


def plan_objects(specs: Sequence[ObjectSpec]) -> tuple[ArtifactObject, ...]:
    result = []
    seen = set()
    offset = 0
    for spec in specs:
        name = identifier(spec.id, "object id")
        if name in seen:
            raise ArtifactError(f"duplicate object id {name!r}")
        seen.add(name)
        if isinstance(spec, TensorSpec):
            dims = shape(spec.shape, name)
            try:
                start = align_up(offset, get_layout(spec.layout).alignment)
                size = encoded_size(spec.layout, spec.format, dims, spec.divisors)
            except (TypeError, ValueError) as error:
                raise ArtifactError(f"{name}: {error}") from error
            obj = TensorObject(
                name, dims, spec.format, spec.layout, start, size, spec.divisors
            )
        elif isinstance(spec, ResourceSpec):
            obj = ResourceObject(name, spec.encoding, offset, spec.bytes)
        else:
            raise TypeError(
                f"expected TensorSpec or ResourceSpec, got {type(spec).__name__}"
            )
        integer(obj.bytes, f"{name} bytes", positive=True)
        offset = integer(obj.offset + obj.bytes, f"{name} end")
        validate_encoding(obj)
        result.append(obj)
    if not result:
        raise ArtifactError("objects must not be empty")
    return tuple(result)


def _parse_object(value: object) -> ArtifactObject:
    if not isinstance(value, dict):
        raise ArtifactError("object descriptor must be an object")
    common = {"id", "kind", "offset", "bytes"}
    opt = {"xxh3", "compression", "io_hint"}
    kind = value.get("kind")
    if kind == "tensor":
        members(value, common | {"shape", "format", "layout"}, {"divisors"} | opt, "tensor")
    elif kind == "resource":
        members(value, common | {"encoding"}, opt, "resource")
    else:
        raise ArtifactError(f"unsupported object kind {kind!r}")
    name = identifier(value["id"], "object id")
    offset = integer(value["offset"], f"{name} offset")
    size = integer(value["bytes"], f"{name} bytes", positive=True)
    xxh3 = _validate_xxh3(value["xxh3"], f"{name}.xxh3") if "xxh3" in value else None
    compression = (
        _validate_compression(value["compression"], size, f"{name}.compression")
        if "compression" in value
        else None
    )
    io_hint = (
        _validate_io_hint(value["io_hint"], f"{name}.io_hint")
        if "io_hint" in value
        else None
    )
    stored = compression["stored_bytes"] if compression else size
    integer(offset + stored, f"{name} end")
    if kind == "resource":
        return ResourceObject(
            name, identifier(value["encoding"], name), offset, size, xxh3, compression, io_hint
        )
    return TensorObject(
        name,
        shape(value["shape"], name),
        identifier(value["format"], name),
        identifier(value["layout"], name),
        offset,
        size,
        integer(value.get("divisors", 1), f"{name} divisors", positive=True),
        xxh3,
        compression,
        io_hint,
    )


def binding_parts(
    binding: object,
    objects: Mapping[str, ArtifactObject],
    label: str = "binding",
) -> tuple[tuple[str, int, int], ...]:
    if not isinstance(binding, dict):
        raise ArtifactError(f"{label}: expected Binding object")

    def tensor(name: object) -> TensorObject:
        name = identifier(name, label)
        obj = objects.get(name)
        if not isinstance(obj, TensorObject):
            raise ArtifactError(f"{label}: {name!r} does not reference a tensor")
        return obj

    if set(binding) == {"object"}:
        obj = tensor(binding["object"])
        return ((obj.id, 0, prod(obj.shape)),)
    members(binding, {"parts"}, set(), label)
    values = binding["parts"]
    if not isinstance(values, list) or not values:
        raise ArtifactError(f"{label}: parts must be a nonempty array")
    result = []
    total = 0
    for part in values:
        members(part, {"object", "range"}, set(), label)
        obj = tensor(part["object"])
        bounds = part["range"]
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ArtifactError(f"{label}: range must contain two integers")
        begin, end = (integer(v, label) for v in bounds)
        if not begin < end <= prod(obj.shape):
            raise ArtifactError(
                f"{label}: range {bounds} is outside {obj.id} {obj.shape}"
            )
        total = integer(total + end - begin, f"{label} element count", positive=True)
        result.append((obj.id, begin, end))
    return tuple(result)


def _files(values: object, entry_name: str | None) -> tuple[FileRecord, ...]:
    if not isinstance(values, list) or not values:
        raise ArtifactError("files must be a nonempty array")
    result = []
    seen = {entry_name} if entry_name is not None else set()
    total = 0
    for index, value in enumerate(values):
        members(value, {"path", "payload_bytes"}, set(), f"files[{index}]")
        name = value["path"]
        if index == 0:
            if name is not None:
                raise ArtifactError("files[0].path must be null")
        else:
            name = identifier(name, f"files[{index}].path")
            if name in (".", "..") or "/" in name or "\\" in name or name in seen:
                raise ArtifactError(
                    f"files[{index}]: invalid or duplicate sibling filename {name!r}"
                )
            seen.add(name)
        size = integer(
            value["payload_bytes"], f"files[{index}] payload bytes", positive=True
        )
        total = integer(total + size, "total payload bytes", positive=True)
        result.append(FileRecord(name, size))
    return tuple(result)


def _expand_binding_banks(
    banks: object,
    bindings: dict,
    index: Mapping[str, ArtifactObject],
    outside,
) -> int:
    if not isinstance(banks, list):
        raise ArtifactError("binding_banks must be an array")
    for bank in banks:
        b = members(
            bank,
            {"name_prefix", "name_suffix", "index_begin", "count", "elements", "begin", "stride"},
            {"object", "objects", "index_step", "whole_object"},
            "binding_bank",
        )
        prefix = _string_no_nul(b["name_prefix"], "binding_bank.name_prefix")
        suffix = _string_no_nul(b["name_suffix"], "binding_bank.name_suffix")
        idx0 = integer(b["index_begin"], "binding_bank.index_begin")
        step = integer(b.get("index_step", 1), "binding_bank.index_step", positive=True)
        count = integer(b["count"], "binding_bank.count", positive=True)
        elems = integer(b["elements"], "binding_bank.elements", positive=True)
        begin = integer(b["begin"], "binding_bank.begin")
        stride = integer(b["stride"], "binding_bank.stride", positive=True)
        whole = b.get("whole_object", False)
        if type(whole) is not bool:
            raise ArtifactError("binding_bank.whole_object must be boolean")
        has_one = "object" in b
        has_many = "objects" in b
        if has_one == has_many:
            raise ArtifactError("binding_bank requires exactly one of object or objects")
        if has_one:
            targets = [identifier(b["object"], "binding_bank.object")]
        else:
            raw_t = b["objects"]
            if not isinstance(raw_t, list) or not raw_t:
                raise ArtifactError("binding_bank.objects must be nonempty list")
            targets = [identifier(x, "binding_bank.objects") for x in raw_t]
        if count % len(targets) != 0:
            raise ArtifactError("binding_bank: count not divisible by objects")
        per = count // len(targets)
        for tname in targets:
            obj = index.get(tname)
            if not isinstance(obj, TensorObject):
                raise ArtifactError(f"binding_bank: {tname!r} is not a tensor")
            last_end = begin + (per - 1) * stride + elems
            if last_end > prod(obj.shape):
                raise ArtifactError(f"binding_bank: range exceeds {tname} elements")
        for k in range(count):
            name = f"{prefix}{idx0 + k * step}{suffix}"
            if not name or name in bindings:
                raise ArtifactError(f"binding_bank: duplicate or empty binding {name!r}")
            if outside(name):
                raise ArtifactError(f"{name}: lies outside overlay components")
            tname = targets[k // per]
            p_begin = begin + (k % per) * stride
            if whole:
                bindings[name] = {"object": tname}
            else:
                bindings[name] = {"parts": [{"object": tname, "range": [p_begin, p_begin + elems]}]}
    return len(banks)


def _expand_use_banks(
    banks: object,
    bindings: Mapping[str, object],
    uses: list[dict],
    seen_uses: set[tuple[str, str]],
) -> int:
    if not isinstance(banks, list):
        raise ArtifactError("use_banks must be an array")
    for bank in banks:
        b = members(
            bank,
            {"parameter_prefix", "parameter_suffix", "index_begin", "count"},
            {"index_step", "input", "input_prefix", "input_suffix", "activation_policy"},
            "use_bank",
        )
        p_pre = _string_no_nul(b["parameter_prefix"], "use_bank.parameter_prefix")
        p_suf = _string_no_nul(b["parameter_suffix"], "use_bank.parameter_suffix")
        idx0 = integer(b["index_begin"], "use_bank.index_begin")
        step = integer(b.get("index_step", 1), "use_bank.index_step", positive=True)
        count = integer(b["count"], "use_bank.count", positive=True)
        fixed = "input" in b
        templ = "input_prefix" in b or "input_suffix" in b
        if fixed == templ:
            raise ArtifactError("use_bank requires input or input_prefix+input_suffix")
        policy = None
        if "activation_policy" in b:
            policy = identifier(b["activation_policy"], "use_bank.activation_policy")
            if policy not in ACTIVATION_POLICIES:
                raise ArtifactError(f"use_bank: unknown activation_policy {policy!r}")
        for k in range(count):
            idx = idx0 + k * step
            param = f"{p_pre}{idx}{p_suf}"
            inp = (
                identifier(b["input"], "use_bank.input")
                if fixed
                else f"{_string_no_nul(b['input_prefix'], 'use_bank.input_prefix')}{idx}"
                f"{_string_no_nul(b['input_suffix'], 'use_bank.input_suffix')}"
            )
            if param not in bindings or (param, inp) in seen_uses:
                raise ArtifactError(f"{param}@{inp}: missing parameter or duplicate Use")
            seen_uses.add((param, inp))
            rec = {"parameter": param, "input": inp}
            if policy is not None:
                rec["activation_policy"] = policy
            uses.append(rec)
    return len(banks)


def parse_directory(value: object, *, entry_name: str | None = None) -> Directory:
    root = members(
        value,
        {"components", "objects", "bindings", "uses", "files"},
        {"metadata", "provenance", "binding_banks", "use_banks", "derived_views"},
        "directory",
    )
    files = _files(root["files"], entry_name)
    raw_metadata = root.get("metadata", {})
    overlay = raw_metadata.get("overlay", False) if isinstance(raw_metadata, dict) else False
    if type(overlay) is not bool:
        raise ArtifactError("metadata.overlay must be a boolean")
    if overlay and len(files) != 1:
        raise ArtifactError("a component overlay is one file")
    raw_objects = root["objects"]
    if not isinstance(raw_objects, list) or not raw_objects:
        raise ArtifactError("objects must be a nonempty array")
    objects = tuple(_parse_object(item) for item in raw_objects)
    index = {}
    previous_end = 0
    payload_bytes = sum(file.payload_bytes for file in files)
    for obj in objects:
        if obj.id in index:
            raise ArtifactError(f"duplicate object id {obj.id!r}")
        stored = obj.stored_bytes
        if obj.offset < previous_end or obj.offset + stored > payload_bytes:
            raise ArtifactError(
                f"{obj.id}: object ranges overlap, are out of order, or exceed payload"
            )
        previous_end = obj.offset + stored
        index[obj.id] = obj

    components = root["components"]
    if not isinstance(components, dict) or not components:
        raise ArtifactError("components must be a nonempty object")
    for name, component in components.items():
        identifier(name, "component id")
        members(component, {"config"}, {"target", "resources", "proposal"}, name)
        if not isinstance(component["config"], dict):
            raise ArtifactError(f"{name}: config must be an object")
        if "target" in component:
            target = identifier(component["target"], f"{name} target")
            if not overlay and target not in components:
                raise ArtifactError(f"{name}: missing target {target!r}")
            if overlay and target in components:
                raise ArtifactError(f"{name}: an overlay component targets a base component")
        elif overlay:
            raise ArtifactError(f"{name}: an overlay component needs a target")
        resources = component.get("resources", {})
        if not isinstance(resources, dict):
            raise ArtifactError(f"{name}: resources must be an object")
        for role, object_id in resources.items():
            identifier(role, f"{name} resource role")
            object_id = identifier(object_id, f"{name}/{role}")
            if not isinstance(index.get(object_id), ResourceObject):
                raise ArtifactError(
                    f"{name}/{role}: missing resource object {object_id!r}"
                )
        if "proposal" in component:
            if name != "text":
                raise ArtifactError("only text may declare proposal")
            proposal = members(component["proposal"], {"domain"}, {"rows"}, "proposal")
            if proposal["domain"] == "full":
                if "rows" in proposal:
                    raise ArtifactError("full proposal must omit rows")
            elif proposal["domain"] == "indexed":
                integer(proposal.get("rows"), "proposal rows", positive=True)
            else:
                raise ArtifactError("proposal domain must be full or indexed")

    raw_bindings = root["bindings"]
    if not isinstance(raw_bindings, dict):
        raise ArtifactError("bindings must be an object")
    bindings = dict(raw_bindings)

    def outside(parameter: str) -> bool:
        return overlay and not any(parameter.startswith(c + "/") for c in components)

    for name, binding in bindings.items():
        identifier(name, "parameter")
        if outside(name):
            raise ArtifactError(f"{name}: lies outside the overlay's components")
        binding_parts(binding, index, name)

    binding_bank_count = 0
    if "binding_banks" in root:
        binding_bank_count = _expand_binding_banks(root["binding_banks"], bindings, index, outside)

    raw_uses = root["uses"]
    if not isinstance(raw_uses, list):
        raise ArtifactError("uses must be an array")
    uses = list(raw_uses)
    seen_uses: set[tuple[str, str]] = set()
    for use in uses:
        members(
            use, {"parameter", "input"}, {"activation_policy", "auxiliaries"}, "Use"
        )
        name = identifier(use["parameter"], "Use parameter")
        source = identifier(use["input"], f"{name} Use input")
        if name not in bindings or (name, source) in seen_uses:
            raise ArtifactError(f"{name}@{source}: missing parameter or duplicate Use")
        seen_uses.add((name, source))
        if "activation_policy" in use:
            policy = identifier(use["activation_policy"], f"{name} activation policy")
            if policy not in ACTIVATION_POLICIES:
                raise ArtifactError(f"{name}: unsupported activation policy {policy!r}")
        auxiliaries = use.get("auxiliaries", {})
        if not isinstance(auxiliaries, dict):
            raise ArtifactError(f"{name}: auxiliaries must be an object")
        for role, binding in auxiliaries.items():
            identifier(role, f"{name} auxiliary role")
            binding_parts(binding, index, f"{name}@{source}/{role}")

    use_bank_count = 0
    if "use_banks" in root:
        use_bank_count = _expand_use_banks(root["use_banks"], bindings, uses, seen_uses)

    derived_views: list[dict] = []
    if "derived_views" in root:
        raw_dv = root["derived_views"]
        if not isinstance(raw_dv, list):
            raise ArtifactError("derived_views must be an array")
        for entry in raw_dv:
            dv = members(entry, {"source_object", "target_arch", "usage", "object"}, set(), "derived_view")
            src = identifier(dv["source_object"], "derived_view.source_object")
            obj = identifier(dv["object"], "derived_view.object")
            identifier(dv["target_arch"], "derived_view.target_arch")
            identifier(dv["usage"], "derived_view.usage")
            if not isinstance(index.get(src), TensorObject) or not isinstance(index.get(obj), TensorObject):
                raise ArtifactError("derived_view must reference tensor objects")
            if src == obj:
                raise ArtifactError("derived_view cannot self-reference")
            derived_views.append(dv)

    metadata = root.get("metadata", {})
    provenance = root.get("provenance", {})
    if not isinstance(metadata, dict) or not isinstance(provenance, dict):
        raise ArtifactError("metadata and provenance must be objects")
    if "name" in metadata:
        identifier(metadata["name"], "metadata.name")
    return Directory(
        components,
        objects,
        bindings,
        tuple(uses),
        files,
        metadata,
        provenance,
        tuple(derived_views),
        binding_bank_count,
        use_bank_count,
    )


_INDEXED_RE = re.compile(r"^(.+/)(\d+)(/[^/]+)$")


def compact_bindings_and_uses(
    bindings: Mapping[str, dict],
    uses: Sequence[dict],
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    """Auto-compact repetitive indexed bindings/uses (e.g., 40*256*3 MoE experts) into
    structured `binding_banks` and `use_banks`. Returns (remaining_bindings, binding_banks,
    remaining_uses, use_banks)."""
    remaining_bindings = dict(bindings)
    binding_banks: list[dict] = []

    groups: dict[tuple[str, str], list[tuple[int, str, str, int, int]]] = {}
    for name, b in bindings.items():
        if "parts" not in b or len(b["parts"]) != 1:
            continue
        m = _INDEXED_RE.match(name)
        if not m:
            continue
        pre, idx_s, suf = m.group(1), m.group(2), m.group(3)
        if idx_s != str(int(idx_s)):
            continue
        part = b["parts"][0]
        begin, end = part["range"]
        groups.setdefault((pre, suf), []).append((int(idx_s), name, part["object"], begin, end))

    for (pre, suf), items in sorted(groups.items()):
        if len(items) < 4:
            continue
        items.sort(key=lambda x: x[0])
        idx0 = items[0][0]
        step = items[1][0] - idx0
        if step <= 0 or any(items[k][0] != idx0 + k * step for k in range(len(items))):
            continue
        elems = items[0][4] - items[0][3]
        if any((e - b) != elems for _, _, _, b, e in items):
            continue
        # Partition into contiguous stripes by object id.
        stripes: list[tuple[str, list[tuple[int, int]]]] = []
        for _, _, obj_id, b, e in items:
            if not stripes or stripes[-1][0] != obj_id:
                stripes.append((obj_id, [(b, e)]))
            else:
                stripes[-1][1].append((b, e))
        per = len(stripes[0][1])
        if per < 2 or any(len(s[1]) != per for s in stripes):
            continue
        begin0 = stripes[0][1][0][0]
        stride = stripes[0][1][1][0] - begin0
        if stride <= 0:
            continue
        valid = True
        for _, ranges in stripes:
            for j, (b, _) in enumerate(ranges):
                if b != begin0 + j * stride:
                    valid = False
                    break
            if not valid:
                break
        if not valid:
            continue
        bank: dict = {
            "name_prefix": pre,
            "name_suffix": suf,
            "index_begin": idx0,
            "count": len(items),
            "elements": elems,
            "begin": begin0,
            "stride": stride,
        }
        if step != 1:
            bank["index_step"] = step
        if len(stripes) == 1:
            bank["object"] = stripes[0][0]
        else:
            bank["objects"] = [s[0] for s in stripes]
        binding_banks.append(bank)
        for _, name, _, _, _ in items:
            del remaining_bindings[name]

    remaining_uses: list[dict] = []
    use_banks: list[dict] = []
    ugroups: dict[tuple, list[tuple[int, dict]]] = {}
    for u in uses:
        if u.get("auxiliaries"):
            remaining_uses.append(u)
            continue
        m = _INDEXED_RE.match(u["parameter"])
        if not m:
            remaining_uses.append(u)
            continue
        pre, idx_s, suf = m.group(1), m.group(2), m.group(3)
        if idx_s != str(int(idx_s)):
            remaining_uses.append(u)
            continue
        idx = int(idx_s)
        inp = u["input"]
        policy = u.get("activation_policy")
        mi = _INDEXED_RE.match(inp)
        if mi and mi.group(2) == idx_s:
            key = (pre, suf, policy, "templ", mi.group(1), mi.group(3))
        else:
            key = (pre, suf, policy, "fixed", inp, "")
        ugroups.setdefault(key, []).append((idx, u))

    for key, items in sorted(ugroups.items(), key=lambda kv: str(kv[0])):
        if len(items) < 4:
            remaining_uses.extend(u for _, u in items)
            continue
        items.sort(key=lambda x: x[0])
        idx0 = items[0][0]
        step = items[1][0] - idx0
        if step <= 0 or any(items[k][0] != idx0 + k * step for k in range(len(items))):
            remaining_uses.extend(u for _, u in items)
            continue
        pre, suf, policy, kind, a, b_suf = key
        ub: dict = {
            "parameter_prefix": pre,
            "parameter_suffix": suf,
            "index_begin": idx0,
            "count": len(items),
        }
        if step != 1:
            ub["index_step"] = step
        if kind == "fixed":
            ub["input"] = a
        else:
            ub["input_prefix"] = a
            ub["input_suffix"] = b_suf
        if policy is not None:
            ub["activation_policy"] = policy
        use_banks.append(ub)

    return remaining_bindings, binding_banks, remaining_uses, use_banks


def _unique_members(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ArtifactError(f"duplicate JSON member {key!r}")
        result[key] = value
    return result


def _nonfinite(value: str) -> None:
    raise ArtifactError(f"nonfinite JSON number {value}")


def decode_directory(data: bytes, *, entry_name: str | None = None) -> Directory:
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_members,
            parse_constant=_nonfinite,
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ArtifactError(f"invalid directory JSON: {error}") from error
    return parse_directory(value, entry_name=entry_name)


def encode_directory(directory: Directory | dict) -> bytes:
    value = directory.to_json() if isinstance(directory, Directory) else directory
    try:
        return json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
    except (UnicodeError, ValueError, TypeError) as error:
        raise ArtifactError(f"cannot encode directory JSON: {error}") from error
