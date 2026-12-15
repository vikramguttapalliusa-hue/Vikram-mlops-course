from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def create_snapshot(
    version_id: str,
    source_dir: Path = Path("project/data/processed"),
    versions_root: Path = Path("project/data/versions"),
    description: str = "",
) -> dict[str, object]:
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")
    files = sorted([p for p in source_dir.iterdir() if p.is_file()])
    if not files:
        raise ValueError(f"No files found in source directory to snapshot: {source_dir}")

    snap_dir = versions_root / version_id
    if snap_dir.exists():
        raise FileExistsError(f"Dataset version '{version_id}' already exists at {snap_dir}")
    snap_dir.mkdir(parents=True, exist_ok=False)

    file_records: list[dict[str, object]] = []
    for src_file in files:
        dst_file = snap_dir / src_file.name
        shutil.copy2(src_file, dst_file)
        file_records.append(
            {
                "name": src_file.name,
                "size_bytes": dst_file.stat().st_size,
                "sha256": _sha256_file(dst_file),
            }
        )

    manifest = {
        "version_id": version_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source_dir),
        "description": description,
        "files": file_records,
    }
    (snap_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    pointer_path = versions_root / "current_version.json"
    pointer_path.write_text(
        json.dumps({"active_version": version_id, "updated_at_utc": manifest["created_at_utc"]}, indent=2),
        encoding="utf-8",
    )
    return manifest


def list_versions(versions_root: Path = Path("project/data/versions")) -> dict[str, object]:
    if not versions_root.exists():
        return {"active_version": None, "versions": []}
    pointer_path = versions_root / "current_version.json"
    active = None
    if pointer_path.exists():
        active = json.loads(pointer_path.read_text(encoding="utf-8")).get("active_version")

    versions = []
    for sub in sorted(versions_root.iterdir()):
        manifest_file = sub / "manifest.json"
        if sub.is_dir() and manifest_file.exists():
            m = json.loads(manifest_file.read_text(encoding="utf-8"))
            versions.append(
                {
                    "version_id": m["version_id"],
                    "created_at_utc": m["created_at_utc"],
                    "description": m.get("description", ""),
                    "file_count": len(m.get("files", [])),
                }
            )
    return {"active_version": active, "versions": versions}


def rollback_version(
    version_id: str,
    target_dir: Path = Path("project/data/processed"),
    versions_root: Path = Path("project/data/versions"),
) -> dict[str, object]:
    snap_dir = versions_root / version_id
    manifest_file = snap_dir / "manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(f"Version '{version_id}' not found under {versions_root}")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    target_dir.mkdir(parents=True, exist_ok=True)

    restored: list[str] = []
    for rec in manifest["files"]:
        fname = rec["name"]
        src_file = snap_dir / fname
        dst_file = target_dir / fname
        shutil.copy2(src_file, dst_file)
        actual_hash = _sha256_file(dst_file)
        if actual_hash != rec["sha256"]:
            raise RuntimeError(f"Checksum mismatch while rolling back file '{fname}'")
        restored.append(fname)

    pointer_path = versions_root / "current_version.json"
    pointer_path.write_text(
        json.dumps(
            {
                "active_version": version_id,
                "rolled_back_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"active_version": version_id, "restored_files": restored}


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage versioned fleet datasets and rollback.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_snap = sub.add_parser("snapshot", help="Create a versioned snapshot from processed data.")
    p_snap.add_argument("--version", required=True)
    p_snap.add_argument("--description", default="")
    p_snap.add_argument("--source-dir", type=Path, default=Path("project/data/processed"))
    p_snap.add_argument("--versions-root", type=Path, default=Path("project/data/versions"))

    p_list = sub.add_parser("list", help="List available dataset versions.")
    p_list.add_argument("--versions-root", type=Path, default=Path("project/data/versions"))

    p_rb = sub.add_parser("rollback", help="Roll back processed data to a prior version.")
    p_rb.add_argument("--version", required=True)
    p_rb.add_argument("--target-dir", type=Path, default=Path("project/data/processed"))
    p_rb.add_argument("--versions-root", type=Path, default=Path("project/data/versions"))

    args = parser.parse_args()
    if args.command == "snapshot":
        out = create_snapshot(args.version, args.source_dir, args.versions_root, args.description)
    elif args.command == "list":
        out = list_versions(args.versions_root)
    elif args.command == "rollback":
        out = rollback_version(args.version, args.target_dir, args.versions_root)
    else:
        raise ValueError(f"Unknown command: {args.command}")

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
