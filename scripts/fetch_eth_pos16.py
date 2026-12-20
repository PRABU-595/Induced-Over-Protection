"""Resumable 8-connection HTTP Range downloader for ETH Zurich pos16 HDF5 files.

Extracts pos16_power_relative.h5 and pos16_sensor_relative.h5 directly from
2019_08_processed.tar on Zenodo (DOI 10.5281/zenodo.3363925) using exact
tar byte offsets, verifies byte length and SHA-256 against
2019_08_processed.files.md, and validates with h5py.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

import h5py

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "eth_zurich"
TAR_URL = "https://zenodo.org/api/records/3363925/files/2019_08_processed.tar/content"

TARGETS = [
    {
        "name": "pos16_power_relative.h5",
        "tar_data_offset": 32322121728 + 512,
        "size": 179789688,
        "sha256": "e781fdff077a340495a88c7351f423bea21ebf7d12359cd996377d1591d44b89",
    },
    {
        "name": "pos16_sensor_relative.h5",
        "tar_data_offset": 25297538048 + 512,
        "size": 209753416,
        "sha256": "1e1bd4df517cff4a87ff2b0eb59d0f6092a83d5451ba2dfc49da716af20fd8b9",
    },
]

CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB chunks
WORKERS = 8


def _fetch_chunk(tar_offset: int, rel_start: int, length: int, part_path: Path) -> int:
    """Download one byte range and write it at rel_start in part_path (with retries)."""
    abs_start = tar_offset + rel_start
    abs_end = abs_start + length - 1
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                TAR_URL, headers={"Range": f"bytes={abs_start}-{abs_end}"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:
                    raise RuntimeError(f"Expected HTTP 206, got {resp.status}")
                data = resp.read()
            if len(data) != length:
                raise RuntimeError(f"Short read: expected {length}, got {len(data)}")
            with open(part_path, "r+b") as f:
                f.seek(rel_start)
                f.write(data)
            return rel_start
        except Exception as exc:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Unreachable")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(4 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def download_target(spec: dict) -> Path:
    final_path = DATA_DIR / spec["name"]
    if final_path.exists() and final_path.stat().st_size == spec["size"]:
        digest = _sha256_file(final_path)
        if digest == spec["sha256"]:
            print(f"[SKIP] {spec['name']} already present and SHA-256 verified.")
            return final_path

    part_path = DATA_DIR / f"{spec['name']}.part"
    meta_path = DATA_DIR / f"{spec['name']}.meta.json"
    size = spec["size"]

    if not part_path.exists() or part_path.stat().st_size != size:
        with open(part_path, "wb") as f:
            f.truncate(size)
        completed: set[int] = set()
    elif meta_path.exists():
        completed = set(json.loads(meta_path.read_text(encoding="utf-8")))
    else:
        completed = set()

    chunks = []
    pos = 0
    while pos < size:
        clen = min(CHUNK_SIZE, size - pos)
        if pos not in completed:
            chunks.append((pos, clen))
        pos += clen

    total_chunks = (size + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(
        f"[DOWNLOAD] {spec['name']} ({size / (1024**2):.1f} MiB): "
        f"{len(chunks)}/{total_chunks} chunks remaining..."
    )
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = {
            pool.submit(_fetch_chunk, spec["tar_data_offset"], s, l, part_path): s
            for s, l in chunks
        }
        done_count = len(completed)
        for fut in as_completed(futs):
            s = fut.result()
            completed.add(s)
            done_count += 1
            meta_path.write_text(json.dumps(sorted(completed)), encoding="utf-8")
            if done_count % 8 == 0 or done_count == total_chunks:
                elapsed = time.perf_counter() - t0
                print(
                    f"  {spec['name']}: {done_count}/{total_chunks} chunks "
                    f"({elapsed:.1f}s)",
                    flush=True,
                )

    actual_size = part_path.stat().st_size
    if actual_size != size:
        raise RuntimeError(f"Size mismatch for {spec['name']}: {actual_size} != {size}")

    digest = _sha256_file(part_path)
    if digest != spec["sha256"]:
        raise RuntimeError(
            f"SHA-256 mismatch for {spec['name']}: {digest} != {spec['sha256']}"
        )

    if final_path.exists():
        final_path.unlink()
    part_path.rename(final_path)
    if meta_path.exists():
        meta_path.unlink()
    print(f"[OK] {spec['name']} verified: size={actual_size} B, sha256={digest}")
    return final_path


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for spec in TARGETS:
        p = download_target(spec)
        with h5py.File(p, "r") as f:
            keys = list(f.keys())
        print(f"[H5PY OK] {p.name} keys={keys}")


if __name__ == "__main__":
    main()
