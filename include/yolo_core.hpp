// Dependency-free pre- and post-processing for YOLOv8 detection models.
// Matches the Ultralytics letterbox and NMS so that C++ results can be compared with Python.
#pragma once

#include <cstdint>
#include <vector>

namespace yolo {

struct Letterbox {
  float scale = 1.f;  // resize gain applied to the original image
  int new_w = 0;      // size of the resized image before padding
  int new_h = 0;
  int pad_left = 0;   // padding added on each side to reach the network size
  int pad_top = 0;
  int pad_right = 0;
  int pad_bottom = 0;
};

// Same arithmetic as ultralytics.data.augment.LetterBox(auto=False, center=True).
Letterbox compute_letterbox(int img_w, int img_h, int net_w, int net_h);

// Fill a CHW float tensor (RGB, values / 255) from an already resized BGR image
// (lb.new_w x lb.new_h, row stride = new_w * 3), padding with 114 as Ultralytics does.
void fill_input_tensor(const uint8_t* resized_bgr, const Letterbox& lb, int net_w, int net_h,
                       std::vector<float>& chw);

struct Detection {
  float x1, y1, x2, y2;  // box in original image pixels
  float score;
  int cls;
};

struct NmsConfig {
  float conf = 0.25f;     // minimum class score
  float iou = 0.7f;       // IoU threshold for suppression
  int max_det = 300;      // detections kept per image
  int max_nms = 30000;    // candidates passed to NMS
  bool multi_label = false;  // one candidate per class above conf (used for mAP evaluation)
};

// Decode a raw YOLOv8 output of shape [4 + num_classes, num_anchors] (batch 1, row-major),
// run per-class NMS, and map boxes back to the original image.
std::vector<Detection> postprocess(const float* out, int num_rows, int num_anchors, const Letterbox& lb,
                                   int img_w, int img_h, const NmsConfig& cfg);

float iou(const Detection& a, const Detection& b);

}  // namespace yolo
