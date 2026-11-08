#!/usr/bin/env python3
"""Export one experiment as a verified, portable evidence ZIP.

Only files declared by the experiment manifest are exported. Build caches such
as ``target/`` are never scanned or included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, record: dict, label: str) -> None:
    if not path.is_file():
        raise ValueError(f"Missing {label}: {path}")
    expected_size = int(record["bytes"])
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"Size mismatch for {label}: expected {expected_size}, found {actual_size}"
        )
    expected_hash = str(record["sha256"])
    actual_hash = sha256_file(path)
    if actual_hash != expected_hash:
        raise ValueError(
            f"SHA-256 mismatch for {label}: expected {expected_hash}, found {actual_hash}"
        )


def safe_artifact_path(run_dir: Path, value: str) -> Path:
    relative = PurePosixPath(value)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError(f"Unsafe artifact path in manifest: {value}")
    candidate = run_dir.joinpath(*relative.parts).resolve()
    try:
        candidate.relative_to(run_dir.resolve())
    except ValueError as error:
        raise ValueError(f"Artifact escapes experiment directory: {value}") from error
    return candidate


def collect_entries(run_dir: Path, include_source: bool) -> tuple[dict, list[tuple[Path, str]]]:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Experiment manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    experiment_id = str(manifest.get("experiment_id") or run_dir.name)
    prefix = PurePosixPath("experiment") / experiment_id

    entries: list[tuple[Path, str]] = [(manifest_path, str(prefix / "manifest.json"))]
    for name, record in sorted(manifest.get("artifacts", {}).items()):
        artifact_path = safe_artifact_path(run_dir, str(record["path"]))
        verify_file(artifact_path, record, f"artifact '{name}'")
        entries.append((artifact_path, str(prefix / PurePosixPath(str(record["path"])))))

    source_record = manifest.get("input_jsonl")
    if include_source:
        if not isinstance(source_record, dict):
            raise ValueError("Manifest does not contain input_jsonl metadata")
        source_path = Path(str(source_record["path"])).expanduser().resolve()
        verify_file(source_path, source_record, "source JSONL")
        entries.append((source_path, str(PurePosixPath("source") / source_path.name)))

    return manifest, entries


def export_experiment(run_dir: Path, output_path: Path, include_source: bool = True) -> tuple[str, int]:
    run_dir = run_dir.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if output_path.exists():
        raise ValueError(f"Output already exists; refusing to overwrite: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    manifest, entries = collect_entries(run_dir, include_source)
    package_entries = []
    for source_path, archive_path in entries:
        package_entries.append(
            {
                "path": archive_path,
                "sha256": sha256_file(source_path),
                "bytes": source_path.stat().st_size,
            }
        )
    package_manifest = {
        "format": "blender-rust-ai-evidence-v1",
        "experiment_id": manifest.get("experiment_id"),
        "source_included": include_source,
        "target_included": False,
        "entries": package_entries,
    }

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        with zipfile.ZipFile(
            temporary_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as archive:
            for source_path, archive_path in entries:
                archive.write(source_path, archive_path)
            archive.writestr(
                "evidence_manifest.json",
                json.dumps(package_manifest, ensure_ascii=False, indent=2) + "\n",
            )
        with zipfile.ZipFile(temporary_path, "r") as archive:
            corrupt = archive.testzip()
            if corrupt is not None:
                raise ValueError(f"ZIP integrity check failed at: {corrupt}")
        os.replace(temporary_path, output_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    zip_hash = sha256_file(output_path)
    checksum_path = output_path.with_suffix(output_path.suffix + ".sha256")
    checksum_path.write_text(f"{zip_hash}  {output_path.name}\n", encoding="utf-8")
    return zip_hash, output_path.stat().st_size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Experiment directory containing manifest.json")
    parser.add_argument("--output", required=True, type=Path, help="New evidence ZIP path")
    parser.add_argument(
        "--no-source",
        action="store_true",
        help="Do not include source JSONL (its hash remains in the experiment manifest)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        zip_hash, byte_count = export_experiment(
            args.run_dir, args.output, include_source=not args.no_source
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}")
        return 1
    print(f"Evidence ZIP: {args.output.expanduser().resolve()}")
    print(f"Bytes: {byte_count}")
    print(f"SHA-256: {zip_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
