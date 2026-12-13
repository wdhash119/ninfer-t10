"""`create_bundle`'s readable naming rule, its content record, and its overwrite safety."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from tools.artifact.bundle import create_bundle, create_gguf_bundle, load_bundle
from tools.artifact.xxh3 import xxh3_64bits


def _payload(path: Path, seed: int, size: int = 4096) -> Path:
    """A distinct pseudo-content file: two seeds never share bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hashlib.sha256(f"seed-{seed}".encode()).digest() * (size // 32))
    return path


def test_readable_component_names_follow_the_naming_rule(tmp_path: Path):
    text = _payload(tmp_path / "src" / "text-artifact.ninfer", 1)
    vision = _payload(tmp_path / "src" / "vision-weights.gguf", 2)
    # A source without a suffix still gets a component suffix, so no target is extension-less.
    mtp = _payload(tmp_path / "src" / "mtp-artifact", 3)
    manifest = create_bundle(
        tmp_path / "dist" / "Qwen4-35B-A3B-unc.ninfer-bundle",
        {"text": text, "vision": vision, "mtp": mtp},
        name="Qwen4-35B-A3B-unc",
        labels={"text": "UD-Q4_K_XL", "vision": "FP16"},
    )
    dist = tmp_path / "dist"
    assert manifest["components"]["text"]["path"] == "Qwen4-35B-A3B-unc-text-UD-Q4_K_XL.ninfer"
    assert manifest["components"]["vision"]["path"] == "Qwen4-35B-A3B-unc-vision-FP16.gguf"
    assert manifest["components"]["mtp"]["path"] == "Qwen4-35B-A3B-unc-mtp.ninfer"
    for role, src in (("text", text), ("vision", vision), ("mtp", mtp)):
        assert (dist / manifest["components"][role]["path"]).read_bytes() == src.read_bytes()
    # No content-addressed store is written behind the readable names.
    assert not (dist / "blobs").exists()


def test_manifest_records_the_content_of_each_component(tmp_path: Path):
    src = _payload(tmp_path / "text.ninfer", 7)
    manifest = create_bundle(tmp_path / "m.ninfer-bundle", {"text": src}, name="m")
    data = src.read_bytes()
    assert manifest["components"]["text"] == {
        "path": "m-text.ninfer",
        "sha256": hashlib.sha256(data).hexdigest(),
        "xxh3": f"{xxh3_64bits(data):016x}",
        "bytes": len(data),
    }
    assert load_bundle(tmp_path / "m.ninfer-bundle", verify=True)["components"] == manifest["components"]


def test_manifest_over_legacy_sha_named_blobs_still_loads(tmp_path: Path):
    data = b"a component written by the content-addressed layout"
    store = tmp_path / "blobs" / "sha256"
    store.mkdir(parents=True)
    sha256_hex = hashlib.sha256(data).hexdigest()
    (store / f"{sha256_hex}.ninfer").write_bytes(data)
    manifest_path = tmp_path / "legacy.ninfer-bundle"
    manifest_path.write_text(
        json.dumps(
            {
                "format": "ninfer-bundle-v1",
                "name": "legacy",
                "created_by": "ninfer-v4",
                "components": {
                    "text": {
                        "path": f"blobs/sha256/{sha256_hex}.ninfer",
                        "sha256": sha256_hex,
                        "xxh3": f"{xxh3_64bits(data):016x}",
                        "bytes": len(data),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_bundle(manifest_path, verify=True)
    assert loaded["components"]["text"]["path"] == f"blobs/sha256/{sha256_hex}.ninfer"


@pytest.mark.parametrize("bad_name", ["", "   ", ".", "..", "a/b", "a\\b", "/abs", "tab\there", "nul\x00"])
def test_invalid_bundle_name_is_refused(tmp_path: Path, bad_name: str):
    src = _payload(tmp_path / "text.ninfer", 11)
    with pytest.raises((TypeError, ValueError), match="bundle name"):
        create_bundle(tmp_path / "m.ninfer-bundle", {"text": src}, name=bad_name)
    assert not (tmp_path / "m.ninfer-bundle").exists()
    assert not (tmp_path / "m-text.ninfer").exists()


@pytest.mark.parametrize("bad_role", ["", "  ", ".", "..", "a/b", "../escape", "a\\b", "nul\x00"])
def test_invalid_role_is_refused(tmp_path: Path, bad_role: str):
    src = _payload(tmp_path / "text.ninfer", 12)
    with pytest.raises((TypeError, ValueError), match="bundle role"):
        create_bundle(tmp_path / "m.ninfer-bundle", {bad_role: src}, name="m")
    assert not (tmp_path / "m.ninfer-bundle").exists()


@pytest.mark.parametrize("bad_label", ["", "  ", ".", "..", "a/b", "../escape", "a\\b", "bell\x07"])
def test_invalid_label_is_refused(tmp_path: Path, bad_label: str):
    src = _payload(tmp_path / "text.ninfer", 13)
    with pytest.raises((TypeError, ValueError), match="label of role"):
        create_bundle(tmp_path / "m.ninfer-bundle", {"text": src}, name="m", labels={"text": bad_label})
    assert not (tmp_path / "m-text.ninfer").exists()


def test_label_of_an_absent_role_is_refused(tmp_path: Path):
    src = _payload(tmp_path / "text.ninfer", 14)
    with pytest.raises(ValueError, match="labels name no component role: vision"):
        create_bundle(tmp_path / "m.ninfer-bundle", {"text": src}, name="m", labels={"vision": "FP16"})


def test_two_roles_naming_one_file_are_refused(tmp_path: Path):
    # Role "x-y" without a label and role "x" labelled "y" both want `<name>-x-y.ninfer`.
    first = _payload(tmp_path / "first.ninfer", 15)
    second = _payload(tmp_path / "second.ninfer", 16)
    with pytest.raises(ValueError, match="both name 'm-x-y.ninfer'"):
        create_bundle(
            tmp_path / "m.ninfer-bundle",
            {"x-y": first, "x": second},
            name="m",
            labels={"x": "y"},
        )
    assert not (tmp_path / "m-x-y.ninfer").exists()


def test_target_holding_other_bytes_is_refused(tmp_path: Path):
    src = _payload(tmp_path / "src" / "text.ninfer", 17)
    dist = tmp_path / "dist"
    dist.mkdir()
    squatter = dist / "m-text.ninfer"
    squatter.write_bytes(b"another model's weights, already shipped under this name")
    with pytest.raises(FileExistsError, match="different bytes"):
        create_bundle(dist / "m.ninfer-bundle", {"text": src}, name="m")
    assert squatter.read_bytes() == b"another model's weights, already shipped under this name"
    assert not (dist / "m.ninfer-bundle").exists()


def test_second_run_over_the_same_content_reuses_the_existing_files(tmp_path: Path):
    src = _payload(tmp_path / "text.ninfer", 18)
    first = create_bundle(tmp_path / "m.ninfer-bundle", {"text": src}, name="m")
    inode = (tmp_path / "m-text.ninfer").stat().st_ino
    second = create_bundle(tmp_path / "m.ninfer-bundle", {"text": src}, name="m")
    assert second == first
    assert (tmp_path / "m-text.ninfer").stat().st_ino == inode


def test_same_bytes_under_two_roles_share_one_copy(tmp_path: Path):
    data = b"identical bytes named for two roles"
    text_src = tmp_path / "text.ninfer"
    vision_src = tmp_path / "vision.gguf"
    text_src.write_bytes(data)
    vision_src.write_bytes(data)
    manifest = create_bundle(tmp_path / "m.ninfer-bundle", {"text": text_src, "vision": vision_src}, name="m")
    text_file = tmp_path / manifest["components"]["text"]["path"]
    vision_file = tmp_path / manifest["components"]["vision"]["path"]
    assert text_file.name == "m-text.ninfer" and vision_file.name == "m-vision.gguf"
    assert text_file.read_bytes() == vision_file.read_bytes() == data
    assert manifest["components"]["text"]["sha256"] == manifest["components"]["vision"]["sha256"]
    assert os.stat(text_file).st_ino == os.stat(vision_file).st_ino


def test_move_blobs_keeps_a_source_that_two_roles_share(tmp_path: Path):
    shared = _payload(tmp_path / "shared.ninfer", 19)
    data = shared.read_bytes()
    manifest = create_bundle(
        tmp_path / "m.ninfer-bundle",
        {"text": shared, "ple": shared},
        name="m",
        move_blobs=True,
    )
    assert not shared.exists()
    for role in ("text", "ple"):
        stored = tmp_path / manifest["components"][role]["path"]
        assert stored.read_bytes() == data
    assert manifest["components"]["text"]["sha256"] == manifest["components"]["ple"]["sha256"]


def test_move_blobs_never_removes_a_path_that_is_a_bundle_target(tmp_path: Path):
    dist = tmp_path / "dist"
    dist.mkdir()
    data = b"bytes already stored under their bundle name"
    in_place = dist / "m-text.ninfer"
    in_place.write_bytes(data)
    alias = tmp_path / "alias.gguf"
    alias.write_bytes(data)
    manifest = create_bundle(
        dist / "m.ninfer-bundle",
        {"text": in_place, "vision": alias},
        name="m",
        move_blobs=True,
    )
    assert in_place.read_bytes() == data
    assert not alias.exists()
    assert (dist / manifest["components"]["vision"]["path"]).read_bytes() == data


def test_explicit_blobs_dir_uses_the_same_readable_names(tmp_path: Path):
    src = _payload(tmp_path / "text.ninfer", 20)
    manifest = create_bundle(
        tmp_path / "m.ninfer-bundle",
        {"text": src},
        name="m",
        blobs_dir=tmp_path / "store",
    )
    assert manifest["components"]["text"]["path"] == "store/m-text.ninfer"
    assert (tmp_path / "store" / "m-text.ninfer").read_bytes() == src.read_bytes()


def test_shared_content_is_copied_when_hard_links_are_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = b"identical bytes without hard-link support"
    text_src = tmp_path / "text.ninfer"
    vision_src = tmp_path / "vision.ninfer"
    text_src.write_bytes(data)
    vision_src.write_bytes(data)

    def refuse_a_link(source, target):
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", refuse_a_link)
    manifest = create_bundle(tmp_path / "m.ninfer-bundle", {"text": text_src, "vision": vision_src}, name="m")
    text_file = tmp_path / manifest["components"]["text"]["path"]
    vision_file = tmp_path / manifest["components"]["vision"]["path"]
    assert text_file.read_bytes() == vision_file.read_bytes() == data
    assert os.stat(text_file).st_ino != os.stat(vision_file).st_ino


def _gguf(path: Path, seed: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + hashlib.sha256(f"gguf-{seed}".encode()).digest() * 8)
    return path


def test_native_gguf_bundle_names_and_records_every_shard(tmp_path: Path):
    source = tmp_path / "source"
    first = _gguf(source / "release-text-00001-of-00002.gguf", 30)
    second = _gguf(source / "release-text-00002-of-00002.gguf", 31)
    vision = _gguf(source / "mmproj.gguf", 32)
    mtp = _gguf(source / "mtp.gguf", 33)
    manifest_path = tmp_path / "dist" / "Qwen4.gguf-bundle"
    manifest = create_gguf_bundle(
        manifest_path,
        {"text": first, "vision": vision, "mtp": mtp},
        name="Qwen4",
        labels={"text": "UD-Q4_K_XL", "vision": "FP16", "mtp": "Q8_0"},
    )
    text = manifest["components"]["text"]
    assert text["path"] == "Qwen4-text-UD-Q4_K_XL-00001-of-00002.gguf"
    assert [record["path"] for record in text["shards"]] == [
        "Qwen4-text-UD-Q4_K_XL-00001-of-00002.gguf",
        "Qwen4-text-UD-Q4_K_XL-00002-of-00002.gguf",
    ]
    assert manifest["components"]["vision"]["path"] == "Qwen4-vision-FP16.gguf"
    assert manifest["components"]["mtp"]["path"] == "Qwen4-mtp-Q8_0.gguf"
    assert (manifest_path.parent / text["shards"][0]["path"]).read_bytes() == first.read_bytes()
    assert (manifest_path.parent / text["shards"][1]["path"]).read_bytes() == second.read_bytes()
    assert load_bundle(manifest_path, verify=True) == manifest


def test_native_gguf_bundle_missing_later_shard_moves_nothing(tmp_path: Path):
    first = _gguf(tmp_path / "source" / "release-00001-of-00002.gguf", 34)
    before = first.read_bytes()
    with pytest.raises(FileNotFoundError, match="shard 2"):
        create_gguf_bundle(tmp_path / "m.gguf-bundle", {"text": first}, name="m", move_blobs=True)
    assert first.read_bytes() == before
    assert not (tmp_path / "m.gguf-bundle").exists()
    assert not (tmp_path / "m-text-00001-of-00002.gguf").exists()


def test_native_gguf_bundle_rejects_alias_pairs(tmp_path: Path):
    text = _gguf(tmp_path / "text.gguf", 35)
    mtp = _gguf(tmp_path / "mtp.gguf", 36)
    with pytest.raises(ValueError, match="only one of the mtp and draft"):
        create_gguf_bundle(
            tmp_path / "m.gguf-bundle", {"text": text, "mtp": mtp, "draft": mtp}, name="m"
        )
    assert not (tmp_path / "m.gguf-bundle").exists()


def test_native_gguf_bundle_requires_actual_gguf_bytes(tmp_path: Path):
    text = _payload(tmp_path / "text.gguf", 37)
    with pytest.raises(ValueError, match="not a GGUF"):
        create_gguf_bundle(tmp_path / "m.gguf-bundle", {"text": text}, name="m")
    assert not (tmp_path / "m.gguf-bundle").exists()


def test_move_blobs_copies_across_a_file_system_it_cannot_rename_into(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src = _payload(tmp_path / "src" / "text.ninfer", 21)
    data = src.read_bytes()
    replace = os.replace

    def refuse_a_cross_device_move(source, target):
        if Path(target).name == "m-text.ninfer":
            raise OSError(18, "Invalid cross-device link")
        return replace(source, target)

    monkeypatch.setattr(os, "replace", refuse_a_cross_device_move)
    manifest = create_bundle(tmp_path / "dist" / "m.ninfer-bundle", {"text": src}, name="m", move_blobs=True)
    assert (tmp_path / "dist" / manifest["components"]["text"]["path"]).read_bytes() == data
    assert not src.exists()


def test_slim_ninfer_and_gguf_bundles_round_trip(tmp_path: Path):
    text = _payload(tmp_path / "src" / "text.ninfer", 40)
    ple = _payload(tmp_path / "src" / "ple.ninfer", 41)
    vision = _payload(tmp_path / "src" / "vision.ninfer", 42)
    ninfer_path = tmp_path / "dist" / "Qwen4-Slim.ninfer-bundle"
    ninfer_manifest = create_bundle(
        ninfer_path,
        {"text": text, "ple": ple, "vision": vision},
        name="Qwen4-Slim",
        architecture="qwen4exp",
        slim=True,
    )
    assert ninfer_manifest == {
        "format": "ninfer-bundle-v1",
        "name": "Qwen4-Slim",
        "architecture": "qwen4exp",
        "components": {
            "text": "Qwen4-Slim-text.ninfer",
            "ple": "Qwen4-Slim-ple.ninfer",
            "vision": "Qwen4-Slim-vision.ninfer",
        },
    }
    assert load_bundle(ninfer_path, verify=True) == ninfer_manifest

    g1 = _gguf(tmp_path / "gsrc" / "model-00001-of-00002.gguf", 43)
    g2 = _gguf(tmp_path / "gsrc" / "model-00002-of-00002.gguf", 44)
    gple = _gguf(tmp_path / "gsrc" / "ple.gguf", 45)
    gguf_path = tmp_path / "gdist" / "Qwen4-Slim.gguf-bundle"
    gguf_manifest = create_gguf_bundle(
        gguf_path,
        {"text": g1, "ple": gple},
        name="Qwen4-Slim",
        architecture="qwen4exp",
        sidecar=tmp_path / "gdist" / "sidecar",
        slim=True,
    )
    assert gguf_manifest["architecture"] == "qwen4exp"
    assert gguf_manifest["components"]["text"] == "Qwen4-Slim-text-00001-of-00002.gguf"
    assert gguf_manifest["components"]["shards"] == [
        "Qwen4-Slim-text-00001-of-00002.gguf",
        "Qwen4-Slim-text-00002-of-00002.gguf",
    ]
    assert gguf_manifest["components"]["ple"] == "Qwen4-Slim-ple.gguf"
    assert gguf_manifest["components"]["sidecar"] == "sidecar"
    assert load_bundle(gguf_path, verify=True) == gguf_manifest

