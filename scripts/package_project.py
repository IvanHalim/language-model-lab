"""Verify the release inventory and build a deterministic source-and-lessons ZIP."""

import argparse
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from language_model_lab.files import atomic_file


def package(root, output):
    manifest = (root / "SHA256SUMS.txt").read_bytes()
    entries = {}
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ", 1)
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or name in entries:
            raise ValueError(f"Invalid or repeated release path: {name}")
        source = root / name
        if source.is_symlink() or root not in source.resolve().parents:
            raise ValueError(f"Release file outside the project: {name}")
        content = source.read_bytes()
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"Release checksum mismatch: {name}")
        entries[name] = content
    entries["SHA256SUMS.txt"] = manifest
    with atomic_file(output) as stream:
        with ZipFile(stream, "w") as archive:
            for name, content in sorted(entries.items()):
                info = ZipInfo("language-model-lab/" + name, date_time=(2026, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive integrity check failed.")
    print(f"{output} ({len(entries)} files), SHA-256 {sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package(Path(__file__).resolve().parents[1], args.output)
