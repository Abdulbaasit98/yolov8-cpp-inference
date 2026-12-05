# YOLOv8 inference in C++ (OpenCV + ONNX Runtime)

A C++17 command-line app that runs a YOLOv8 ONNX model on CPU or CUDA, with its own pre- and
post-processing, and a check that it gives the same detections as Ultralytics' Python code.

```
yolo_infer --model yolov8n.onnx --source bus.jpg --save out.jpg          # detect and draw
yolo_infer --model yolov8n.onnx --source val2017/ --val --cuda --json p.json   # predictions for COCO mAP
yolo_infer --model yolov8n.onnx --source bus.jpg --bench 200 --cuda       # per-stage latency
```

## Design

| Part | File | Depends on |
|---|---|---|
| Letterbox, input tensor, decode, per-class NMS, box rescaling | `src/yolo_core.cpp` | nothing (standard library only) |
| Image I/O, ONNX Runtime session (CPU or CUDA), CLI, timing | `src/main.cpp` | OpenCV, ONNX Runtime |
| Python reference with the same model and settings | `tools/python_pipeline.py` | Ultralytics, onnxruntime |
| COCO mAP for both pipelines | `tools/eval_coco.py` | pycocotools |

The core reproduces Ultralytics' arithmetic on purpose: letterbox sizes use Python's round-half-to-even,
padding is 114, NMS is per class with IoU > 0.7 suppression, and validation uses multi-label candidates
with conf 0.001 and at most 300 detections. That makes C++ and Python results directly comparable.

## Correctness

`tests/test_core.cpp` compares the C++ core with Ultralytics' own `LetterBox`, `non_max_suppression` and
`scale_boxes` on the same raw ONNX output (fixtures from `tools/make_fixtures.py`):

| Image | Input tensor | Predict settings (conf 0.25) | Validation settings (conf 0.001, multi-label) |
|---|---|---|---|
| bus.jpg (810×1080, side padding) | identical (max diff 0) | 5 of 5 detections match | 284 of 284 match |
| zidane.jpg (1280×720, top/bottom padding) | identical (max diff 0) | 3 of 3 match | 300 of 300 match |

A detection matches when class is the same, score differs by less than 1e-4 and IoU is above 0.99.

## Results

Run `yolov8_cpp_colab.ipynb` in Colab to fill this section: latency for C++ vs Python on CPU and CUDA,
and COCO val2017 mAP (5,000 images) for both pipelines.

https://colab.research.google.com/github/Abdulbaasit98/yolov8-cpp-inference/blob/main/yolov8_cpp_colab.ipynb

## Build

```bash
sudo apt install libopencv-dev cmake
# ONNX Runtime C++ package, e.g. onnxruntime-linux-x64-gpu-1.20.1.tgz from the ONNX Runtime releases
cmake -S . -B build -DORT_DIR=/path/to/onnxruntime-linux-x64-gpu-1.20.1
cmake --build build -j
./build/test_core fixtures/bus     # after: python tools/make_fixtures.py --model yolov8n.onnx --image bus.jpg --out fixtures/bus
```

`-DBUILD_APP=OFF` builds only the core and its test, with no OpenCV or ONNX Runtime needed.

## Limits

- Batch size 1 and a static 640×640 input.
- The CUDA path copies the input from host memory on every call; no I/O binding or pinned memory yet.
- Detection models only (no segmentation or pose heads).
