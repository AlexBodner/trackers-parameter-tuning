#!/usr/bin/env python3
"""Download MOT17 or DanceTrack and lay it out exactly as this repo had it on 1 Dec 2026.

Every file comes from a public zip, and two MOT17 ground-truth folders are derived from it. `--verify` then checks
every file against `dataset_manifests/<dataset>.jsonl.gz`, the size and CRC32 of each file as it was on disk when the
local copies were deleted.

    python scripts/restore_datasets.py mot17
    python scripts/restore_datasets.py dancetrack --only val_frames gt dets
    python scripts/restore_datasets.py dancetrack --verify

Sources:
    MOT17 frames and public detections: the trackers library's bucket (what `trackers download mot17` fetches).
    DanceTrack frames: the official release on Hugging Face (noahcao/dancetrack).
    YOLOX detections and TrackEval ground truth: the Google Drive zips from mot17/setup.ipynb and
    dancetrack/setup.ipynb.

The Google Drive zips (24 MB) are also kept in `dataset_sources/`, because those links belong to someone else; the
script uses those copies when present. The rest is downloaded into `<root>/.restore_tmp/` and deleted after
extraction, so the peak extra space is one zip (4.2 GB for DanceTrack val).

What the data is and the quirks to know before using it (split, frame numbering, which detections to use) are in
`dataset_manifests/README.md`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = Path(__file__).resolve().parent / "dataset_manifests"
BACKUPS = Path(__file__).resolve().parent / "dataset_sources"  # copies of the Google Drive zips, used when present

GCS_MOT17 = "https://storage.googleapis.com/com-roboflow-marketing/trackers/datasets/mot17-v2"
HF_DANCETRACK = "https://huggingface.co/datasets/noahcao/dancetrack/resolve/main"
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="

# name: list of (url, prefix inside the zip, destination folder under root)
SOURCES = {
    "mot17": {
        "val_frames": [(f"{GCS_MOT17}/mot17-val-frames.zip", "mot17/val/", "mot17/val")],
        "test_frames": [
            (f"{GCS_MOT17}/mot17-test-frames.zip", "mot17/test/", "mot17/test"),
            (f"{GCS_MOT17}/mot17-test-public-detections.zip", "mot17/test/", "mot17/test"),
        ],
        "dets": [(f"{DRIVE}1BuXtPWf8QbPU_y1i2xY2IbTE-rj3l6qT", "", "mot17/MOT17_yolox_dets")],
        "gt": [(f"{DRIVE}1CpEMfN6BvYQh3msftSIdXEKy6vC--uQR", "", "mot17/TrackEval/data/gt")],
    },
    "dancetrack": {
        "train_frames": [
            (f"{HF_DANCETRACK}/train1.zip", "train1/", "dancetrack/train_images"),
            (f"{HF_DANCETRACK}/train2.zip", "train2/", "dancetrack/train_images"),
        ],
        "val_frames": [(f"{HF_DANCETRACK}/val.zip", "val/", "dancetrack/val_images")],
        "test_frames": [
            (f"{HF_DANCETRACK}/test1.zip", "test1/", "dancetrack/test_images"),
            (f"{HF_DANCETRACK}/test2.zip", "test2/", "dancetrack/test_images"),
        ],
        "dets": [(f"{DRIVE}1WsW0W1ei_JU19Ma3x3Yjy_sxxvhU6JMJ", "", "dancetrack/dancetrack_yolox_dets")],
        "gt": [(f"{DRIVE}1L-P6lUbmQVUSHCwR9YxLhGNHS9Gp6wDl", "", "dancetrack/TrackEval/data/gt")],
    },
}

# Folders derived from other parts; verified together with the part they are derived from.
DERIVED = {"mot17": {"gt": ["mot17/TrackEval/data/gt/MOT17_val_half", "mot17/TrackEval/data/gt/MOT17_yolox_val"]}}


def download(url: str, path: Path) -> None:
    """Stream `url` to `path`, printing progress every 10%."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, path.open("wb") as f:
        total = int(response.headers.get("Content-Length", 0))
        done, next_report = 0, 0.1
        while chunk := response.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            if total and done / total >= next_report:
                print(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB")
                next_report += 0.1


def zip_mtime(info: zipfile.ZipInfo) -> float:
    """Modification time of a zip member: the UTC extended timestamp when present (as `unzip` uses), else the
    local-time DOS field."""
    extra, i = info.extra, 0
    while i + 4 <= len(extra):
        tag, size = struct.unpack("<HH", extra[i : i + 4])
        if tag == 0x5455 and size >= 5 and extra[i + 4] & 1:
            return struct.unpack("<I", extra[i + 5 : i + 9])[0]
        i += 4 + size
    return time.mktime((*info.date_time, 0, 0, -1))


def extract(zip_path: Path, prefix: str, dest: Path) -> int:
    """Extract members under `prefix` into `dest` without the prefix, keeping their timestamps."""
    count = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or not name.startswith(prefix) or name.endswith(".DS_Store") or "__MACOSX" in name:
                continue
            target = dest / name[len(prefix) :]
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            mtime = zip_mtime(info)
            os.utime(target, (mtime, mtime))
            count += 1
    return count


def derive_mot17_gt(root: Path) -> None:
    """Build MOT17_val_half and MOT17_yolox_val from the MOT17 ground truth, as mot17/setup.ipynb did.

    MOT17_val_half is MOT17/train_val with gt.txt replaced by gt_val_half.txt. MOT17_yolox_val keeps the full-sequence
    ground truth only on the frames where YOLOX val detections exist (the second half of each sequence).
    """
    gt_root = root / "mot17/TrackEval/data/gt"
    dets = root / "mot17/MOT17_yolox_dets/val"
    for seq in sorted((gt_root / "MOT17/train_val").iterdir()):
        if not seq.is_dir():
            continue
        half = gt_root / "MOT17_val_half/train_val" / seq.name
        (half / "gt").mkdir(parents=True, exist_ok=True)
        shutil.copy2(seq / "seqinfo.ini", half / "seqinfo.ini")
        shutil.copy2(seq / "gt/gt_val_half.txt", half / "gt/gt.txt")
        shutil.copy2(seq / "gt/gt_val_half.txt", half / "gt/gt_val_half.txt")

        det_file = dets / f"{seq.name.split('-FRCNN')[0]}_val.txt"
        frames = [int(line.split(",")[0]) for line in det_file.read_text().splitlines() if line.strip()]
        lo, hi = min(frames), max(frames)
        kept = [
            line.strip()
            for line in (seq / "gt/gt.txt").read_text().splitlines()
            if line.strip() and lo <= int(line.split(",")[0]) <= hi
        ]
        yolox = gt_root / "MOT17_yolox_val/train_val" / seq.name
        (yolox / "gt").mkdir(parents=True, exist_ok=True)
        (yolox / "seqinfo.ini").write_bytes((seq / "seqinfo.ini").read_bytes())
        (yolox / "gt/gt.txt").write_text("\n".join(kept) + ("\n" if kept else ""))


def crc32(path: Path) -> int:
    crc = 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            crc = zlib.crc32(chunk, crc)
    return crc


def verify(dataset: str, parts: list[str], root: Path) -> bool:
    """Check every manifest file under the selected parts for presence, size and CRC32."""
    folders = {dest for part in parts for _, _, dest in SOURCES[dataset][part]}
    folders |= {f for part in parts for f in DERIVED.get(dataset, {}).get(part, [])}
    missing, different, ok = [], [], 0
    with gzip.open(MANIFESTS / f"{dataset}.jsonl.gz", "rt") as f:
        for line in f:
            rel, size, crc = json.loads(line)
            if not any(rel.startswith(folder + "/") for folder in folders):
                continue
            path = root / rel
            if not path.is_file():
                missing.append(rel)
            elif path.stat().st_size != size or crc32(path) != crc:
                different.append(rel)
            else:
                ok += 1
    print(f"[verify] {dataset} {', '.join(parts)}: {ok} identical, {len(missing)} missing, {len(different)} different")
    for rel in (missing + different)[:10]:
        print(f"  {rel}")
    return not missing and not different


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("--only", nargs="+", metavar="PART", help="parts to fetch: " + "; ".join(
        f"{d}: {', '.join(p)}" for d, p in SOURCES.items()))
    parser.add_argument("--root", type=Path, default=ROOT, help="folder that holds mot17/ and dancetrack/")
    parser.add_argument("--verify", action="store_true", help="only check the files on disk against the manifest")
    args = parser.parse_args()

    parts = args.only or list(SOURCES[args.dataset])
    unknown = set(parts) - set(SOURCES[args.dataset])
    if unknown:
        parser.error(f"unknown parts for {args.dataset}: {', '.join(sorted(unknown))}")
    root = args.root.resolve()

    if not args.verify:
        tmp = root / ".restore_tmp"
        for part in parts:
            for url, prefix, dest in SOURCES[args.dataset][part]:
                backup = BACKUPS / f"{args.dataset}_{part}.zip"
                if backup.is_file():
                    zip_path = backup
                    print(f"[local copy] {part}: {backup.name}")
                else:
                    zip_path = tmp / f"{args.dataset}_{part}.zip"
                    print(f"[download] {part}: {url}")
                    download(url, zip_path)
                    if not zipfile.is_zipfile(zip_path):
                        sys.exit(f"{url} did not return a zip; the source may be gone")
                n = extract(zip_path, prefix, root / dest)
                if zip_path != backup:
                    zip_path.unlink()
                print(f"[extract] {n} files into {dest}")
        if args.dataset == "mot17" and "gt" in parts:
            if not (root / "mot17/MOT17_yolox_dets/val").is_dir():
                sys.exit("MOT17_yolox_val needs the YOLOX val detections: add 'dets' to --only")
            derive_mot17_gt(root)
            print("[derive] MOT17_val_half and MOT17_yolox_val")
        shutil.rmtree(tmp, ignore_errors=True)

    sys.exit(0 if verify(args.dataset, parts, root) else 1)


if __name__ == "__main__":
    main()
