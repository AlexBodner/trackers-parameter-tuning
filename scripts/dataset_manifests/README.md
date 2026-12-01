# MOT17 and DanceTrack in this repo

`restore_datasets.py` rebuilds both datasets from public zips. `mot17.jsonl.gz` and `dancetrack.jsonl.gz` hold the path, size and CRC32 of every file as it was on disk on 1 Dec 2026, and `--verify` checks a restored copy against them. Everything below was checked on that copy.

## Where each folder comes from

| Folder | Source | Changes |
| :--- | :--- | :--- |
| `mot17/val` | trackers bucket, `mot17-v2/mot17-val-frames.zip` | none; the val annotations and detections zips were not extracted |
| `mot17/test` | trackers bucket, `mot17-test-frames.zip` and `mot17-test-public-detections.zip` | none |
| `mot17/MOT17_yolox_dets` | Google Drive zip from `mot17/setup.ipynb` | none |
| `mot17/TrackEval/data/gt/MOT17` | Google Drive zip from `mot17/setup.ipynb` | none |
| `mot17/TrackEval/data/gt/MOT17_val_half` | built here | `MOT17/train_val` with `gt.txt` replaced by `gt_val_half.txt` |
| `mot17/TrackEval/data/gt/MOT17_yolox_val` | built here (`make_mot17_val_half_gt.py`) | full ground truth kept on the frames that have YOLOX val detections |
| `dancetrack/train_images` | Hugging Face `noahcao/dancetrack`, `train1.zip` and `train2.zip` | the two zips merged into one folder |
| `dancetrack/val_images` | same, `val.zip` | none |
| `dancetrack/test_images` | same, `test1.zip` and `test2.zip` | merged into one folder |
| `dancetrack/dancetrack_yolox_dets` | Google Drive zip from `dancetrack/setup.ipynb` | none |
| `dancetrack/TrackEval/data/gt` | Google Drive zip from `dancetrack/setup.ipynb` | none; the notebook's step that copies val ground truth into flat files was never run here |

The four Google Drive zips are also kept in `../dataset_sources/`. The MOT17 frames are the official JPEGs, byte-identical to frames in motchallenge.net's `MOT17.zip`.

## MOT17

**Val is the second half of each train sequence.** This is ByteTrack's split. For a sequence of N frames, the train half is frames 1 to N//2+1 and val is frames N//2+2 to N. The train half frames are not stored here; the trackers bucket has them in `mot17-train-frames.zip`.

**The same val frames have two numberings.**
- Renumbered from 1: the `mot17/val` images (their `seqinfo.ini` gives the val length as `seqLength`) and `MOT17_val_half`.
- Original numbers: `MOT17_yolox_dets/val` and `MOT17_yolox_val` (their `seqinfo.ini` gives the full length).

So val image k is original frame k + N//2+1. The tuning notebooks pair YOLOX detections with `MOT17_yolox_val`, which share the original numbers, so they need no offset. Anything that draws on the `mot17/val` images does need it, as `trackers-explainer/ep2/data.py` does with 376 for MOT17-13.

| Sequence | N | Val frames (original) | Val images | Offset | fps | Size |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| MOT17-02 | 600 | 302 to 600 | 299 | 301 | 30 | 1920x1080 |
| MOT17-04 | 1050 | 527 to 1050 | 524 | 526 | 30 | 1920x1080 |
| MOT17-05 | 837 | 420 to 837 | 418 | 419 | 14 | 640x480 |
| MOT17-09 | 525 | 264 to 525 | 262 | 263 | 30 | 1920x1080 |
| MOT17-10 | 654 | 329 to 654 | 326 | 328 | 30 | 1920x1080 |
| MOT17-11 | 900 | 452 to 900 | 449 | 451 | 30 | 1920x1080 |
| MOT17-13 | 750 | 377 to 750 | 374 | 376 | 25 | 1920x1080 |

**Scoring against `TrackEval/data/gt/MOT17` scores whole sequences.** Its `gt.txt` covers all N frames, and its two seqmaps, `MOT17-train.txt` and `MOT17-val.txt`, list the same 7 sequences. For val, score against `MOT17_yolox_val` (original numbers) or `MOT17_val_half` (numbered from 1).

**Use the val YOLOX detections for val.** Per their README, `val/` comes from ByteTrack's ablation model (`bytetrack_ablation.pth.tar`), while `train/` and `test/` come from `bytetrack_x_mot17.pth.tar`, trained on the full MOT17 train set. The `train/` files cover whole sequences, val frames included, with a model that saw those frames. The detection files are `frame,x1,y1,x2,y2,conf` with corners, not MOT's `left,top,width,height`, and they keep every box down to confidence 0.01.

**Val only has FRCNN folders.** In `mot17/test`, the images live in the `-FRCNN` folders; the `-DPM` and `-SDP` folders hold only their `det/det.txt`, over the same frames. Test keeps its original numbering and has no ground truth here (it is scored on the MOTChallenge server).

**Two val ground truths that differ only in rounding.** The trackers bucket's `mot17-val-annotations.zip` has the same rows as `gt_val_half.txt`, but `gt_val_half.txt` rounds the visibility column to 6 decimals (at most 0.0000005 apart). TrackEval's MOT scoring does not use visibility.

Frame files are named with 6 digits (`000001.jpg`).

## DanceTrack

| Split | Sequences | Ground truth | fps | Sizes |
| :--- | ---: | :--- | ---: | :--- |
| train | 40 | in `gt/gt.txt` and in TrackEval | 20 | 27 at 1920x1080, 12 at 1280x720, 1 at 1920x988 |
| val | 25 | in `gt/gt.txt` and in TrackEval | 20 | 19 at 1920x1080, 5 at 1280x720, 1 at 1440x1080 |
| test | 35 | none (scored on Codabench) | 20 | 29 at 1920x1080, 5 at 1280x720, 1 at 1440x1080 |

- Every sequence is numbered from 1 to N, in the frames, the ground truth and the YOLOX detections alike. Frame files are named with 8 digits (`00000001.jpg`).
- The TrackEval ground truth and `seqinfo.ini` are byte-identical to the ones inside the image folders, and the two seqmaps list exactly the train and val sequences.
- All three splits' YOLOX detections come from one model, `bytetrack_x_dancetrack.pth.tar`. Check what it was trained on before reading val scores as held out.
- The Re-ID crops cut from these frames were removed on 9 Nov 2026; `dancetrack/CROPS_REMOVED_2026-11-09.md` explains how to rebuild them, including a one-frame difference in where the train half ends between re-ID code versions.
