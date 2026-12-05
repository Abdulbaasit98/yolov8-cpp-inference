"""COCO mAP for prediction files written by yolo_infer --json or python_pipeline.py --json.

Usage: python tools/eval_coco.py --ann instances_val2017.json --pred cpp.json [--pred py.json ...]
Writes a JSON summary next to each prediction file (<name>_map.json).
"""

import argparse
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

try:
    from ultralytics.data.converter import coco80_to_coco91_class
    COCO91 = coco80_to_coco91_class()
except ImportError:  # same mapping, written out
    COCO91 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32,
              33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
              60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]


def evaluate(gt, pred_path):
    preds = json.loads(Path(pred_path).read_text())
    dets = [{"image_id": int(p["file"]), "category_id": COCO91[p["cls"]], "bbox": [round(v, 3) for v in p["bbox"]],
             "score": round(p["score"], 5)} for p in preds]
    # Score every annotated image, so images where nothing was detected still count as misses.
    image_ids = sorted(gt.getImgIds())
    if not dets:
        raise SystemExit(f"{pred_path}: no detections")
    dt = gt.loadRes(dets)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = image_ids
    ev.evaluate(); ev.accumulate(); ev.summarize()
    out = {"pred": str(pred_path), "images": len(image_ids), "mAP50-95": ev.stats[0], "mAP50": ev.stats[1]}
    Path(pred_path).with_name(Path(pred_path).stem + "_map.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--pred", action="append", required=True)
    args = ap.parse_args()
    gt = COCO(args.ann)
    rows = [evaluate(gt, p) for p in args.pred]
    print("\n| Predictions | Images | mAP50-95 | mAP50 |\n|---|---|---|---|")
    for r in rows:
        print(f"| {Path(r['pred']).name} | {r['images']} | {r['mAP50-95']:.4f} | {r['mAP50']:.4f} |")


if __name__ == "__main__":
    main()
