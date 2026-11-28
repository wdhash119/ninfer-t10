"""Pair artifact parameter names to the exact bytes the engine reads for them.

Why this exists: a v3 manifest names tensors only by opaque id (`weight/000250`) and a
**payload-relative** `offset`. The only place where the model's own names appear is
`bindings` (parameter -> one object, or a list of byte-part ranges into a shared object,
which is how `mlp/gate` + `mlp/up` and the qkv quartet are packed together), cross-checked
by `uses` (parameter -> input activation, i.e. which parameters a component really
consumes). Everything else has to be derived.

Matching a tensor by **shape** instead of by name is what made one byte-level comparison
worthless: the first `gguf_q4_k` object of shape [5120, 17408] belongs to layer 12, and it
was compared against layer 3's source weight. Two unrelated weights of the same shape land
at relative L1 **1.416**, which is the fingerprint of independent samples
(sqrt(2) = 1.41421 for zero-mean gaussian entries) and not of a layout bug - the layout
conclusion that number supported was unfalsifiable either way.

`binding_parts` in `schema.py` already resolves names to (object, element range); this module
turns element ranges into byte ranges (blocks are not one byte per element) and reads them.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from math import prod

from .reader import Artifact
from .schema import ArtifactObject, TensorObject, binding_parts


@dataclass(frozen=True, slots=True)
class BytePart:
    """One contiguous slice of payload bytes that backs part of a parameter."""

    object_id: str
    offset: int
    bytes: int
    element_range: tuple[int, int]

    @property
    def object(self) -> str:
        return self.object_id


class ParameterMap:
    """Name -> object(s), with the format/layout the manifest declares for each.

    Built from a decoded `Directory`, so it is cheap: no payload is touched until
    :meth:`read` is called.
    """

    def __init__(self, artifact: Artifact) -> None:
        self.artifact = artifact
        directory = artifact.directory
        self.objects: dict[str, ArtifactObject] = {
            obj.id: obj for obj in directory.objects
        }
        self.bindings: dict[str, tuple[BytePart, ...]] = {}
        for name, binding in directory.bindings.items():
            self.bindings[name] = self._bytes(name, binding)
        self.uses: dict[str, list[str]] = defaultdict(list)
        for use in directory.uses:
            self.uses[use["parameter"]].append(use["input"])

    def _tensor(self, object_id: str) -> TensorObject:
        obj = self.objects[object_id]
        if not isinstance(obj, TensorObject):
            raise ValueError(f"{object_id}: not a tensor object")
        return obj

    def _bytes(self, name: str, binding: object) -> tuple[BytePart, ...]:
        parts = []
        for object_id, begin, end in binding_parts(binding, self.objects, f"binding {name}"):
            obj = self._tensor(object_id)
            unit = self._unit(name, obj)
            for bound in (begin, end):
                if bound % unit:
                    raise ValueError(
                        f"{name}: part boundary {bound} cuts a {unit}-element "
                        f"{obj.layout} unit of {obj.id}"
                    )
            offset = obj.offset + obj.bytes * begin // prod(obj.shape)
            size = obj.bytes * (end - begin) // prod(obj.shape)
            parts.append(BytePart(object_id, offset, size, (begin, end)))
        return tuple(parts)

    @staticmethod
    def _unit(name: str, obj: TensorObject) -> int:
        """Smallest element run that is also a whole number of bytes on disk.

        A `contiguous_le_v1` tensor is one fixed-width element per element, so any element
        boundary is a byte boundary and the unit is 1 (the vision bias quartets are packed
        that way). A `gguf_blocks_v1` tensor is 144 bytes per 256 values, so the only legal
        cuts are whole blocks, and a block never straddles a row: the unit is one row.
        Anything else gets the row, which is the strictest cut the packing scheme can offer.
        """
        elements = prod(obj.shape)
        if obj.bytes % elements == 0:
            return 1
        return obj.shape[-1]

    # ---- queries -------------------------------------------------------------

    def name_of(self, object_id: str) -> list[str]:
        """Every parameter that reads this object; gate/up pairs share one tensor."""
        return sorted(n for n, parts in self.bindings.items()
                      if any(p.object_id == object_id for p in parts))

    def parts(self, name: str) -> tuple[BytePart, ...]:
        return self.bindings[name]

    def tensor_object(self, name: str) -> TensorObject:
        """The object behind a one-part parameter; packed parameters have several."""
        parts = self.parts(name)
        if len(parts) != 1:
            raise ValueError(f"{name}: {len(parts)} parts, not a single tensor")
        obj = self.objects[parts[0].object_id]
        if not isinstance(obj, TensorObject):
            raise ValueError(f"{name}: {obj.id} is not a tensor")
        return obj

    def first_object(self, name: str) -> TensorObject:
        return self._tensor(self.parts(name)[0].object_id)

    def logical_shape(self, name: str) -> tuple[int, int]:
        """Shape of the parameter, which is not the object's shape when it is packed.

        `mlp/gate` binds the first half of a `(34816, K)` gate_up object, so reading the
        object's shape as the parameter's would quantize twice the rows - and the byte census
        would bill the same 90 MB once per name. Element counts come from the binding ranges;
        the column count is shared, because a packed parameter is whole rows of one object.
        """
        parts = self.parts(name)
        cols = self.first_object(name).shape[-1]
        if any(self._tensor(p.object_id).shape[-1] != cols for p in parts):
            raise ValueError(f"{name}: parts disagree on the contiguous dimension")
        elements = sum(p.element_range[1] - p.element_range[0] for p in parts)
        if elements % cols:
            raise ValueError(f"{name}: {elements} elements is not a whole number of rows of {cols}")
        return elements // cols, cols

    def shape(self, name: str) -> tuple[int, int]:
        return self.logical_shape(name)

    def format(self, name: str) -> str:
        return self.first_object(name).format

    def layout(self, name: str) -> str:
        return self.first_object(name).layout

    def shared_with(self, name: str) -> list[str]:
        """Other parameters whose bytes live in the same object (gate shares with up)."""
        return [n for n in self.name_of(self.parts(name)[0].object_id) if n != name]

    def is_used(self, name: str) -> bool:
        """True when some component declares an input edge to this parameter."""
        return bool(self.uses.get(name))

    def read(self, name: str) -> bytes:
        chunks = [self.artifact.read_range(p.offset, p.bytes) for p in self.parts(name)]
        return b"".join(chunks)

    def iter_names(self, prefix: str = "") -> Iterator[str]:
        """Tensor-valued parameter names, optionally under a path prefix.

        `bias`-valued and `resource`-backed names are skipped only when they are not tensors;
        packed names are included because their bytes are as readable as single-object ones.
        """
        for name in sorted(self.bindings):
            if prefix and not name.startswith(prefix):
                continue
            try:
                self.first_object(name)
            except (ValueError, KeyError):
                continue
            yield name

    def census(self, prefix: str = "text/", role: str | None = None) -> dict[tuple[str, str], dict]:
        """Bytes per (role, format), counting each object once even when it is packed.

        Shared objects (gate+up, qkvz) are attributed to the first name that binds them and
        billed once, so the totals are the artifact's real byte bill rather than the sum over
        parameter names - the distinction that makes gate's 3.92 GiB the price of *both*
        halves rather than a number that doubles when `up` is counted too.
        """
        seen: set[str] = set()
        tally: dict[tuple[str, str], dict] = {}
        for name in self.iter_names(prefix):
            obj = self._tensor(self.parts(name)[0].object_id)
            if obj.id in seen:
                continue
            seen.add(obj.id)
            found_role = name.rsplit("/", 1)[-1]
            if role is not None and found_role != role:
                continue
            key = (found_role, obj.format)
            row = tally.setdefault(key, {"bytes": 0, "tensors": 0, "objects": set(), "layers": []})
            row["bytes"] += obj.bytes
            row["tensors"] += 1
            row["objects"].add(obj.id)
            parts = name.split("/")
            if len(parts) > 2 and parts[1] == "layers":
                row["layers"].append(int(parts[2]))
        return tally


def load(path: str) -> ParameterMap:
    return ParameterMap(Artifact.open(path))
