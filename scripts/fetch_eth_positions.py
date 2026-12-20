"""Resumable 8-connection HTTP Range downloader for ETH Zurich HDF5 positions.

Verifies byte length, SHA-256 against 2019_08_processed.files.md, and h5py open.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import h5py

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "eth_zurich"
TAR_URL = "https://zenodo.org/api/records/3363925/files/2019_08_processed.tar/content"

CATALOG = {
    "pos16": [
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
    ],
    "pos06": [
        {
            "name": "pos06_power_relative.h5",
            "tar_data_offset": 15952789504 + 512,
            "size": 2828945592,
            "sha256": "cd6783dbad714fcc8f64dbaa273b8180c345951878314a7d48a2738e216c95a1",
        },
        {
            "name": "pos06_sensor_relative.h5",
            "tar_data_offset": 29005614080 + 512,
            "size": 3316506968,
            "sha256": "042559d2460388052a6944a6bd2e9f6a8cfa4b0adfb7cc72fff0d4b00c012c5f",
        },
    ],
    "pos13": [
        {
            "name": "pos13_power_relative.h5",
            "tar_data_offset": 6515762688 + 512,
            "size": 2971598280,
            "sha256": "8ed8343def6e09871a114c5c3ae8385599289794942883fc3bff2f3cb70c36c7",
        },
        {
            "name": "pos13_sensor_relative.h5",
            "tar_data_offset": 12485924352 + 512,
            "size": 3466864616,
            "sha256": "f57aa94ebaa57705c8a843930b0f9d87471c981876fea606f435cb306efa9de8",
        },
    ],
    "pos14": [
        {
            "name": "pos14_power_relative.h5",
            "tar_data_offset": 3508363776 + 512,
            "size": 3007397976,
            "sha256": "aa3d70ca87a7fff3f536e071f1d9cabbe7dfd7905ae1db2cdb3ddd1f29436d6a",
        },
        {
            "name": "pos14_sensor_relative.h5",
            "tar_data_offset": 21788907008 + 512,
            "size": 3508630312,
            "sha256": "b4064c4db7881f01ca57a968c2f0aaaad52d6dee516ab4abb1cd179a29d6a500",
        },
    ],
    "pos17": [
        {
            "name": "pos17_power_relative.h5",
            "tar_data_offset": 18781735936 + 512,
            "size": 3007170504,
            "sha256": "62ec21123b4d546f7ab65a90cc73421251cd54d8767f87d75e7e06af2fe4de77",
        },
        {
            "name": "pos17_sensor_relative.h5",
            "tar_data_offset": 512 + 512,
            "size": 3508362688,
            "sha256": "36d7ff408a7293fcbf9160edd98c03fa5c2e16bf6b4af8d474a16346ffb5c31f",
        },
    ],
    "pos18": [
        {
            "name": "pos18_power_relative.h5",
            "tar_data_offset": 9487361536 + 512,
            "size": 2998561944,
            "sha256": "350cc2527179771d5436cab1e7e058632742ebb310fdeb374bfdee836e42a307",
        },
        {
            "name": "pos18_sensor_relative.h5",
            "tar_data_offset": 25507292160 + 512,
            "size": 3498321328,
            "sha256": "77b00f4405b37e9e4709ddb02b7c9bc7e43345a6c86418601b1ce6463e3c9b14",
        },
    ],
}

CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB
WORKERS = 8


def _fetch_chunk(tar_offset: int, rel_start: int, length: int, part_path: Path) -> int:
    abs_start = tar_offset + rel_start
    abs_end = abs_start + length - 1
    for attempt in range(6):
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
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("Unreachable")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def download_target(spec: dict) -> Path:
    final_path = DATA_DIR / spec["name"]
    if final_path.exists() and final_path.stat().st_size == spec["size"]:
        digest = _sha256_file(final_path)
        if digest == spec["sha256"]:
            print(f"[SKIP] {spec['name']} already present and SHA-256 verified.", flush=True)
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
        f"[DOWNLOAD] {spec['name']} ({size / (1024**3):.2f} GiB): "
        f"{len(chunks)}/{total_chunks} chunks remaining...",
        flush=True,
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
            if done_count % 16 == 0 or done_count == total_chunks:
                meta_path.write_text(json.dumps(sorted(completed)), encoding="utf-8")
                elapsed = time.perf_counter() - t0
                pct = 100.0 * done_count / total_chunks
                print(
                    f"  {spec['name']}: {done_count}/{total_chunks} ({pct:.1f}%, {elapsed:.1f}s)",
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
    print(f"[OK] {spec['name']} verified: size={actual_size} B, sha256={digest}", flush=True)
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--positions", nargs="+", default=["pos06", "pos13"])
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for pos in args.positions:
        for spec in CATALOG[pos]:
            p = download_target(spec)
            with h5py.File(p, "r") as f:
                keys = list(f.keys())
            print(f"[H5PY OK] {p.name} keys={keys}", flush=True)


if __name__ == "__main__":
    main()
