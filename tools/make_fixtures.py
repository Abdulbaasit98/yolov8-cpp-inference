"""Write test fixtures so the C++ core can be checked against Ultralytics' own Python functions.

For one image it saves:
  resized.bin   resized BGR image (uint8), the input to fill_input_tensor
  tensor.bin    Ultralytics' letterboxed CHW float tensor (expected fill_input_tensor output)
  output.bin    raw ONNX output [84, 8400] (float32)
  meta.json     image size, letterbox numbers and Ultralytics reference detections

Usage: python tools/make_fixtures.py --model yolov8n.onnx --image bus.jpg --out tests/fixtures
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

try:  # moved in newer Ultralytics releases
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    non_max_suppression = ops.non_max_suppression


def reference(raw, img_shape, conf, iou, multi_label):
    pred = torch.from_numpy(raw[None])  # [1, 84, 8400]
    det = non_max_suppression(pred, conf_thres=conf, iou_thres=iou, multi_label=multi_label, max_det=300)[0]
    det[:, :4] = ops.scale_boxes((640, 640), det[:, :4], img_shape)
    return det.numpy().tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="tests/fixtures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(args.image)
    h, w = img.shape[:2]
    r = min(640 / h, 640 / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    resized.tofile(out / "resized.bin")

    lb = LetterBox((640, 640), auto=False)(image=img)  # BGR, 640x640, padded with 114
    tensor = np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1)).astype(np.float32) / 255.0
    tensor.tofile(out / "tensor.bin")

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    raw = sess.run(None, {sess.get_inputs()[0].name: tensor[None]})[0][0].astype(np.float32)
    raw.tofile(out / "output.bin")

    meta = {
        "img_w": w, "img_h": h, "new_w": new_w, "new_h": new_h,
        "rows": int(raw.shape[0]), "anchors": int(raw.shape[1]),
        "ref_predict": reference(raw, (h, w), 0.25, 0.7, False),   # predict settings
        "ref_val": reference(raw, (h, w), 0.001, 0.7, True),       # validation settings (mAP)
    }
    (out / "meta.json").write_text(json.dumps(meta))
    # Plain-text copy for the C++ test (no JSON dependency).
    lines = [f"{w} {h} {new_w} {new_h} {meta['rows']} {meta['anchors']}"]
    for key in ("ref_predict", "ref_val"):
        lines.append(f"{key} {len(meta[key])}")
        lines += [" ".join(f"{v:.6f}" for v in d[:5]) + f" {int(d[5])}" for d in meta[key]]
    (out / "meta.txt").write_text("\n".join(lines) + "\n")
    print(f"{args.image}: {w}x{h} -> {new_w}x{new_h}, predict dets {len(meta['ref_predict'])}, val dets {len(meta['ref_val'])}")


if __name__ == "__main__":
    main()
