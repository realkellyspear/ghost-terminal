# SPDX-FileCopyrightText: 2026 Kelly Spear
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared multi-folder GGUF model registry and recursive scanner for the GHoSt suite."""
from __future__ import annotations

import os
import re
import json
import struct
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

SUITE_PATHS_FILE = Path.home() / ".ghost" / "suite_paths.json"
_SPLIT_GGUF_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_GIB = 1024 ** 3


def canonical_path_key(path: Path | str) -> str:
    """Return a normalized realpath key for deduplication across drives, junctions, and shortcuts."""
    resolved = os.path.realpath(str(path))
    return resolved.lower() if os.name == "nt" else resolved


def parse_split_gguf_name(filename: str) -> Optional[Tuple[str, int, int]]:
    """Parse `<prefix>-00001-of-0000N.gguf` into `(prefix, part_index, total_parts)`."""
    match = _SPLIT_GGUF_RE.match(str(filename or "").strip())
    if not match:
        return None
    return match.group(1), int(match.group(2)), int(match.group(3))


def load_suite_model_dirs(registry_path: Optional[Path] = None) -> List[str]:
    """Read custom GGUF directories from `~/.ghost/suite_paths.json`."""
    target = Path(registry_path) if registry_path is not None else SUITE_PATHS_FILE
    try:
        if not target.is_file():
            return []
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return []
        raw_dirs = payload.get("model_dirs")
        if not isinstance(raw_dirs, list):
            return []
        cleaned: List[str] = []
        seen: Set[str] = set()
        for item in raw_dirs:
            text = str(item or "").strip()
            if not text:
                continue
            key = canonical_path_key(text)
            if key not in seen:
                seen.add(key)
                cleaned.append(text)
        return cleaned
    except Exception:
        return []


def save_suite_model_dirs(dirs: Iterable[str], registry_path: Optional[Path] = None) -> List[str]:
    """Atomically save `{\"model_dirs\": [...]}` to `~/.ghost/suite_paths.json`."""
    target = Path(registry_path) if registry_path is not None else SUITE_PATHS_FILE
    existing_payload: Dict[str, Any] = {}
    try:
        if target.is_file():
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_payload = loaded
    except Exception:
        existing_payload = {}

    cleaned: List[str] = []
    seen: Set[str] = set()
    for item in dirs:
        text = str(item or "").strip()
        if not text:
            continue
        key = canonical_path_key(text)
        if key not in seen:
            seen.add(key)
            cleaned.append(text)

    existing_payload["model_dirs"] = cleaned
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    tmp_path.write_text(json.dumps(existing_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, target)
    return cleaned


def get_all_model_dirs(
    default_dir: Path,
    registry_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Return deduplicated list of active model directories across local, env, and shared registry."""
    entries: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def _append_dir(raw_path: Path | str, builtin: bool, source: str) -> None:
        text = str(raw_path or "").strip()
        if not text:
            return
        try:
            real_str = os.path.realpath(text)
        except OSError:
            real_str = text
        key = real_str.lower() if os.name == "nt" else real_str
        if key in seen:
            return
        seen.add(key)
        p = Path(real_str)
        entries.append({
            "path": real_str,
            "exists": p.is_dir(),
            "builtin": builtin,
            "source": source,
        })

    _append_dir(default_dir, builtin=True, source="local")

    env_raw = str(os.environ.get("GHOST_MODELS_DIR") or "").strip()
    if env_raw:
        for chunk in env_raw.split(os.pathsep):
            chunk = chunk.strip().strip('"').strip("'")
            if chunk:
                _append_dir(chunk, builtin=False, source="env")

    for item in load_suite_model_dirs(registry_path=registry_path):
        _append_dir(item, builtin=False, source="registry")

    return entries


def add_suite_model_dir(
    dir_path: str,
    default_dir: Path,
    registry_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Validate and persist a shared GGUF folder into `~/.ghost/suite_paths.json`."""
    raw = str(dir_path or "").strip().strip('"').strip("'")
    if not raw:
        raise ValueError("Directory path is empty.")
    resolved = Path(os.path.realpath(raw))
    if not resolved.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {raw}")

    dirs = load_suite_model_dirs(registry_path=registry_path)
    default_key = canonical_path_key(default_dir)
    new_key = canonical_path_key(resolved)
    if new_key != default_key:
        dirs.append(str(resolved))
        save_suite_model_dirs(dirs, registry_path=registry_path)
    return get_all_model_dirs(default_dir, registry_path=registry_path)


def remove_suite_model_dir(
    dir_path: str,
    default_dir: Path,
    registry_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Remove a custom folder from `~/.ghost/suite_paths.json` (never removes builtin local dir)."""
    raw = str(dir_path or "").strip()
    if not raw:
        return get_all_model_dirs(default_dir, registry_path=registry_path)
    rm_key = canonical_path_key(raw)
    if rm_key == canonical_path_key(default_dir):
        raise ValueError("Cannot remove the default ./ghost_models directory.")
    kept = [d for d in load_suite_model_dirs(registry_path=registry_path) if canonical_path_key(d) != rm_key]
    save_suite_model_dirs(kept, registry_path=registry_path)
    return get_all_model_dirs(default_dir, registry_path=registry_path)


def _read_cstring(buf: bytes, offset: int, encoding: str = "mbcs") -> str:
    if offset < 0 or offset >= len(buf):
        return ""
    end = buf.find(b"\x00", offset)
    if end < 0:
        end = len(buf)
    return buf[offset:end].decode(encoding, errors="replace")


def _read_ucstring(buf: bytes, offset: int) -> str:
    if offset < 0 or offset + 2 > len(buf):
        return ""
    pos = offset
    while pos + 1 < len(buf):
        if buf[pos] == 0 and buf[pos + 1] == 0:
            break
        pos += 2
    return buf[offset:pos].decode("utf-16-le", errors="replace")


def _parse_lnk_binary(data: bytes) -> Optional[str]:
    """Extract target path from a Windows ShellLink (.lnk) binary header + LinkInfo structure."""
    if len(data) < 76:
        return None
    header_size, clsid = struct.unpack_from("<I16s", data, 0)
    expected_clsid = b"\x01\x14\x02\x00\x00\x00\x00\x00\xc0\x00\x00\x00\x00\x00\x00\x46"
    if header_size != 0x4C or clsid != expected_clsid:
        return None
    link_flags = struct.unpack_from("<I", data, 20)[0]
    pos = 76
    # Skip LinkTargetIDList if present (HasLinkTargetIDList = 0x01)
    if link_flags & 0x01:
        if pos + 2 > len(data):
            return None
        id_list_size = struct.unpack_from("<H", data, pos)[0]
        pos += 2 + id_list_size
    # Read LinkInfo structure if present (HasLinkInfo = 0x02)
    if link_flags & 0x02:
        if pos + 28 <= len(data):
            info_start = pos
            info_size, info_hdr_size, info_flags = struct.unpack_from("<III", data, info_start)
            if info_flags & 0x01:  # VolumeIDAndLocalBasePath
                local_base_off, _, common_suffix_off = struct.unpack_from("<III", data, info_start + 16)
                if info_hdr_size >= 0x24 and info_start + 36 <= len(data):
                    u_local_off, u_suffix_off = struct.unpack_from("<II", data, info_start + 28)
                    base = _read_ucstring(data, info_start + u_local_off)
                    suffix = _read_ucstring(data, info_start + u_suffix_off)
                    joined = os.path.join(base, suffix) if suffix else base
                    if joined:
                        return joined
                base = _read_cstring(data, info_start + local_base_off)
                suffix = _read_cstring(data, info_start + common_suffix_off)
                joined = os.path.join(base, suffix) if suffix else base
                if joined:
                    return joined
    return None


def resolve_lnk_target(lnk_path: Path) -> Optional[Path]:
    """Resolve a Windows `.lnk` shortcut to an existing `.gguf` file or directory."""
    try:
        target_str = _parse_lnk_binary(lnk_path.read_bytes())
        if target_str:
            candidate = Path(target_str)
            if candidate.exists():
                return candidate
    except Exception:
        pass

    if os.name == "nt":
        try:
            script = (
                "$sh = New-Object -ComObject WScript.Shell; "
                f"$sc = $sh.CreateShortcut('{str(lnk_path).replace(chr(39), chr(39)*2)}'); "
                "Write-Output $sc.TargetPath"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                capture_output=True,
                text=True,
                timeout=3,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            out = (res.stdout or "").strip()
            if out and Path(out).exists():
                return Path(out)
        except Exception:
            pass
    return None


def _collect_ggufs_under_dir(
    root_dir: Path,
    source_root: str,
    visited_dirs: Set[str],
    discovered: Dict[str, Dict[str, Any]],
) -> None:
    """Recursively collect `.gguf` files (resolving junctions, symlinks, and `.lnk` shortcuts)."""
    if not root_dir.is_dir():
        return
    try:
        root_real = canonical_path_key(root_dir)
    except OSError:
        return
    if root_real in visited_dirs:
        return
    visited_dirs.add(root_real)

    pending_shortcut_dirs: List[Path] = []
    for current, dirnames, filenames in os.walk(str(root_dir), followlinks=True):
        # Cycle guard on symlinked / junctioned subdirectories
        kept_dirs: List[str] = []
        for dname in sorted(dirnames):
            sub_path = os.path.join(current, dname)
            try:
                sub_key = canonical_path_key(sub_path)
            except OSError:
                continue
            if sub_key not in visited_dirs:
                visited_dirs.add(sub_key)
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = Path(current) / fname
            low = fname.lower()
            target_file: Optional[Path] = None
            if low.endswith(".gguf"):
                target_file = fpath
            elif low.endswith(".lnk"):
                resolved_lnk = resolve_lnk_target(fpath)
                if resolved_lnk is not None:
                    if resolved_lnk.is_dir():
                        pending_shortcut_dirs.append(resolved_lnk)
                    elif resolved_lnk.is_file() and resolved_lnk.name.lower().endswith(".gguf"):
                        target_file = resolved_lnk

            if target_file is not None and target_file.is_file():
                try:
                    real_file = Path(os.path.realpath(str(target_file)))
                    f_key = canonical_path_key(real_file)
                except OSError:
                    continue
                if f_key not in discovered:
                    discovered[f_key] = {
                        "path_obj": real_file,
                        "source_dir": source_root,
                        "external": False,
                    }

    for sc_dir in pending_shortcut_dirs:
        _collect_ggufs_under_dir(sc_dir, source_root, visited_dirs, discovered)


def scan_gguf_inventory(
    default_dir: Path,
    extra_files: Iterable[Path] = (),
    registry_path: Optional[Path] = None,
    is_mmproj_fn: Optional[Callable[[str], bool]] = None,
    looks_like_vision_fn: Optional[Callable[[str], bool]] = None,
    pair_mmproj_fn: Optional[Callable[[str, str, bool], Optional[str]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Scan all configured directories and one-off external files for models and mmproj projectors."""
    if not default_dir.exists():
        default_dir.mkdir(parents=True, exist_ok=True)

    is_mmproj = is_mmproj_fn or (lambda name: "mmproj" in str(name or "").lower())
    looks_vision = looks_like_vision_fn or (lambda _name: False)

    discovered: Dict[str, Dict[str, Any]] = {}
    visited_dirs: Set[str] = set()
    for dinfo in get_all_model_dirs(default_dir, registry_path=registry_path):
        dpath = Path(dinfo["path"])
        if dpath.is_dir():
            _collect_ggufs_under_dir(dpath, dinfo["path"], visited_dirs, discovered)

    for ext in extra_files or ():
        try:
            ext_real = Path(os.path.realpath(str(ext)))
            if ext_real.is_file() and ext_real.name.lower().endswith(".gguf"):
                f_key = canonical_path_key(ext_real)
                if f_key not in discovered:
                    discovered[f_key] = {
                        "path_obj": ext_real,
                        "source_dir": str(ext_real.parent),
                        "external": True,
                    }
        except OSError:
            continue

    raw_models: List[Dict[str, Any]] = []
    raw_mmprojs: List[Dict[str, Any]] = []
    split_sizes: Dict[Tuple[str, str], int] = {}

    for rec in discovered.values():
        p: Path = rec["path_obj"]
        try:
            fsize = p.stat().st_size
            mtime = int(p.stat().st_mtime)
        except OSError:
            fsize = 0
            mtime = 0
        item = {
            "path_obj": p,
            "name": p.name,
            "path": str(p),
            "source_dir": rec["source_dir"],
            "external": bool(rec["external"]),
            "created": mtime,
            "file_size_bytes": fsize,
        }
        if is_mmproj(p.name):
            raw_mmprojs.append(item)
        else:
            split_info = parse_split_gguf_name(p.name)
            if split_info:
                prefix, _part, total = split_info
                split_key = (canonical_path_key(p.parent), f"{prefix.lower()}#{total}")
                split_sizes[split_key] = split_sizes.get(split_key, 0) + fsize
            raw_models.append(item)

    def _assign_ids(entries: List[Dict[str, Any]]) -> None:
        name_counts: Dict[str, int] = {}
        for e in entries:
            k = e["name"].lower()
            name_counts[k] = name_counts.get(k, 0) + 1
        used_ids: Set[str] = set()
        for e in entries:
            p = e["path_obj"]
            base_id = e["name"]
            if name_counts[base_id.lower()] > 1:
                candidate_id = f"{p.parent.name}/{base_id}"
                if candidate_id.lower() in used_ids:
                    candidate_id = str(p)
                e["id"] = candidate_id
            else:
                e["id"] = base_id
            used_ids.add(e["id"].lower())

    # Collapse split parts to part 1 before computing IDs
    grouped_models: List[Dict[str, Any]] = []
    for item in raw_models:
        p = item["path_obj"]
        split_info = parse_split_gguf_name(p.name)
        if split_info:
            prefix, part, total = split_info
            if part != 1:
                continue
            split_key = (canonical_path_key(p.parent), f"{prefix.lower()}#{total}")
            total_bytes = split_sizes.get(split_key, item["file_size_bytes"])
            item = {
                **item,
                "file_size_bytes": total_bytes,
                "part_count": total,
            }
        else:
            item["part_count"] = 1
        grouped_models.append(item)

    grouped_models.sort(key=lambda e: (e["name"].lower(), str(e["path"]).lower()))
    raw_mmprojs.sort(key=lambda e: (e["name"].lower(), str(e["path"]).lower()))
    _assign_ids(grouped_models)
    _assign_ids(raw_mmprojs)

    mmproj_out: List[Dict[str, Any]] = []
    for mm in raw_mmprojs:
        sz = int(mm["file_size_bytes"])
        mmproj_out.append({
            "id": mm["id"],
            "name": mm["name"],
            "path": mm["path"],
            "source_dir": mm["source_dir"],
            "external": mm["external"],
            "size_gb": round(sz / _GIB, 2),
            "file_size_bytes": sz,
            "file_size_gib": round(sz / _GIB, 3),
        })

    models_out: List[Dict[str, Any]] = []
    for m in grouped_models:
        sz = int(m["file_size_bytes"])
        auto_mm = pair_mmproj_fn(m["id"], "auto", False) if callable(pair_mmproj_fn) else None
        models_out.append({
            "id": m["id"],
            "name": m["name"],
            "path": m["path"],
            "source_dir": m["source_dir"],
            "external": m["external"],
            "object": "model",
            "created": m["created"],
            "owned_by": "GHoSt-Terminal-Local",
            "part_count": m["part_count"],
            "size_gb": round(sz / _GIB, 2),
            "file_size_bytes": sz,
            "file_size_gib": round(sz / _GIB, 3),
            "auto_mmproj": auto_mm,
            "vision_likely": bool(auto_mm) or looks_vision(m["name"]),
        })
    return models_out, mmproj_out


def resolve_model_file(
    model_ref: str,
    default_dir: Path,
    extra_files: Iterable[Path] = (),
    registry_path: Optional[Path] = None,
) -> Path:
    """Resolve a model ID or explicit `.gguf` file path safely without moving files."""
    ref = str(model_ref or "").strip()
    if not ref:
        raise ValueError("Model identifier is empty.")
    if ".." in Path(ref).parts:
        raise ValueError("Invalid path traversal in model identifier.")

    cand = Path(ref)
    if cand.is_absolute() and cand.is_file() and cand.name.lower().endswith(".gguf"):
        return Path(os.path.realpath(str(cand)))

    direct = default_dir / ref
    if direct.is_file() and direct.name.lower().endswith(".gguf"):
        return Path(os.path.realpath(str(direct)))

    models, mmprojs = scan_gguf_inventory(
        default_dir,
        extra_files=extra_files,
        registry_path=registry_path,
    )
    for entry in models + mmprojs:
        if entry["id"] == ref or entry["path"] == ref or entry["name"] == ref:
            return Path(entry["path"])

    raise FileNotFoundError(f"Model '{ref}' not found in configured GGUF directories.")


def resolve_model_parts(model_path: Path) -> Tuple[List[Path], int]:
    """Return `[part_1, part_2, ...]` for split GGUFs or `[model_path]` for single files."""
    split_info = parse_split_gguf_name(model_path.name)
    if not split_info or split_info[2] <= 1:
        return [model_path], 1
    prefix, _part, total = split_info
    parts = [model_path.parent / f"{prefix}-{idx:05d}-of-{total:05d}.gguf" for idx in range(1, total + 1)]
    existing = [p for p in parts if p.is_file()]
    if len(existing) == total:
        return existing, total
    return [model_path], 1
