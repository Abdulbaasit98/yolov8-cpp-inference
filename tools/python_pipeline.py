"""Python reference pipeline with the same model and settings as yolo_infer.

Two modes, matching the C++ app:
  --json out.json   predictions in the same format as yolo_infer --json (for mAP with eval_coco.py)
  --bench N         timing of preprocess / inference / postprocess on the first image

Preprocessing is Ultralytics' LetterBox; postprocessing is Ultralytics' NMS and scale_boxes.

Usage:
  python tools/python_pipeline.py --model yolov8n.onnx --source images_dir --val --json py.json [--cuda]
  python tools/python_pipeline.py --model yolov8n.onnx --source bus.jpg --bench 200 [--cuda]
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    non_max_suppression = ops.non_max_suppression


def list_images(source):
    p = Path(source)
    if p.is_dir():
        return sorted(str(x) for x in p.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if p.suffix == ".txt":
        return [line.strip() for line in p.read_text().splitlines() if line.strip()]
    return [str(p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--json")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--val", action="store_true")
    args = ap.parse_args()

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.cuda else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(args.model, providers=providers)
    print("providers:", sess.get_providers())
    name = sess.get_inputs()[0].name
    conf, multi = (0.001, True) if args.val else (0.25, False)
    letterbox = LetterBox((640, 640), auto=False)

    def run(img):
        t0 = time.perf_counter()
        x = letterbox(image=img)
        x = np.ascontiguousarray(x[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0
        t1 = time.perf_counter()
        raw = sess.run(None, {name: x})[0]
        t2 = time.perf_counter()
        det = non_max_suppression(torch.from_numpy(raw), conf_thres=conf, iou_thres=0.7, multi_label=multi, max_det=300)[0]
        det[:, :4] = ops.scale_boxes((640, 640), det[:, :4], img.shape[:2])
        t3 = time.perf_counter()
        return det.numpy(), ((t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3)

    files = list_images(args.source)
    if args.bench:
        img = cv2.imread(files[0])
        for _ in range(20):
            run(img)
        times = [run(img)[1] for _ in range(args.bench)]
        print(f"{'CUDA' if args.cuda else 'CPU'}, {args.bench} runs on {files[0]} (image read excluded)")
        for k, label in enumerate(("preprocess", "inference", "postprocess")):
            v = sorted(t[k] for t in times)
            print(f"  {label:<12} mean {statistics.mean(v):7.3f} ms   p50 {v[len(v)//2]:7.3f} ms   p95 {v[int(len(v)*0.95)-1]:7.3f} ms")
        tot = sorted(sum(t) for t in times)
        print(f"  {'total':<12} mean {statistics.mean(tot):7.3f} ms   p50 {tot[len(tot)//2]:7.3f} ms   p95 {tot[int(len(tot)*0.95)-1]:7.3f} ms")
        return

    preds = []
    for f in files:
        img = cv2.imread(f)
        det, _ = run(img)
        for x1, y1, x2, y2, s, c in det.tolist():
            preds.append({"file": Path(f).stem, "cls": int(c), "score": s, "bbox": [x1, y1, x2 - x1, y2 - y1]})
    if args.json:
        Path(args.json).write_text(json.dumps(preds))
    print(f"{len(files)} images, {len(preds)} detections")


if __name__ == "__main__":
    main()
