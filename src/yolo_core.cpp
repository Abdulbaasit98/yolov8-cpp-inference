#include "yolo_core.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace yolo {

namespace {

// Python's round() rounds halves to even; std::nearbyint does the same in the default rounding mode.
int py_round(double v) { return static_cast<int>(std::nearbyint(v)); }


}  // namespace

Letterbox compute_letterbox(int img_w, int img_h, int net_w, int net_h) {
  Letterbox lb;
  const double r = std::min(static_cast<double>(net_h) / img_h, static_cast<double>(net_w) / img_w);
  lb.scale = static_cast<float>(r);
  lb.new_w = py_round(img_w * r);
  lb.new_h = py_round(img_h * r);
  const double dw = (net_w - lb.new_w) / 2.0;
  const double dh = (net_h - lb.new_h) / 2.0;
  lb.pad_top = py_round(dh - 0.1);
  lb.pad_bottom = py_round(dh + 0.1);
  lb.pad_left = py_round(dw - 0.1);
  lb.pad_right = py_round(dw + 0.1);
  return lb;
}

void fill_input_tensor(const uint8_t* resized_bgr, const Letterbox& lb, int net_w, int net_h,
                       std::vector<float>& chw) {
  const size_t plane = static_cast<size_t>(net_w) * net_h;
  chw.assign(3 * plane, 114.f / 255.f);
  float* r = chw.data();
  float* g = r + plane;
  float* b = g + plane;
  for (int y = 0; y < lb.new_h; ++y) {
    const uint8_t* row = resized_bgr + static_cast<size_t>(y) * lb.new_w * 3;
    const size_t base = static_cast<size_t>(y + lb.pad_top) * net_w + lb.pad_left;
    for (int x = 0; x < lb.new_w; ++x) {
      b[base + x] = row[3 * x + 0] / 255.f;
      g[base + x] = row[3 * x + 1] / 255.f;
      r[base + x] = row[3 * x + 2] / 255.f;
    }
  }
}

float iou(const Detection& a, const Detection& b) {
  const float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
  const float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
  const float inter = std::max(0.f, ix2 - ix1) * std::max(0.f, iy2 - iy1);
  const float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return ua > 0.f ? inter / ua : 0.f;
}

std::vector<Detection> postprocess(const float* out, int num_rows, int num_anchors, const Letterbox& lb,
                                   int img_w, int img_h, const NmsConfig& cfg) {
  const int num_classes = num_rows - 4;
  std::vector<Detection> cand;
  for (int a = 0; a < num_anchors; ++a) {
    const float cx = out[0 * num_anchors + a], cy = out[1 * num_anchors + a];
    const float w = out[2 * num_anchors + a], h = out[3 * num_anchors + a];
    const Detection box{cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, 0.f, 0};
    if (cfg.multi_label) {
      for (int c = 0; c < num_classes; ++c) {
        const float s = out[(4 + c) * num_anchors + a];
        if (s > cfg.conf) cand.push_back({box.x1, box.y1, box.x2, box.y2, s, c});
      }
    } else {
      int best = 0;
      float s = out[4 * num_anchors + a];
      for (int c = 1; c < num_classes; ++c) {
        const float v = out[(4 + c) * num_anchors + a];
        if (v > s) { s = v; best = c; }
      }
      if (s > cfg.conf) cand.push_back({box.x1, box.y1, box.x2, box.y2, s, best});
    }
  }

  std::vector<int> order(cand.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return cand[i].score > cand[j].score; });
  if (static_cast<int>(order.size()) > cfg.max_nms) order.resize(cfg.max_nms);

  // Per-class greedy NMS. Ultralytics shifts each class by kMaxWH so boxes of different classes never
  // overlap; running greedy NMS inside each class gives the same kept set and is much faster.
  std::vector<std::vector<int>> by_class(num_classes);
  for (int idx : order) by_class[cand[idx].cls].push_back(idx);  // stays sorted by score
  std::vector<int> kept;
  for (const auto& list : by_class) {
    std::vector<char> removed(list.size(), 0);
    for (size_t i = 0; i < list.size(); ++i) {
      if (removed[i]) continue;
      kept.push_back(list[i]);
      for (size_t j = i + 1; j < list.size(); ++j) {
        if (!removed[j] && iou(cand[list[i]], cand[list[j]]) > cfg.iou) removed[j] = 1;
      }
    }
  }
  std::stable_sort(kept.begin(), kept.end(), [&](int i, int j) { return cand[i].score > cand[j].score; });
  if (static_cast<int>(kept.size()) > cfg.max_det) kept.resize(cfg.max_det);
  std::vector<Detection> keep;
  keep.reserve(kept.size());
  for (int idx : kept) keep.push_back(cand[idx]);

  // Map from network input back to the original image, then clip.
  for (auto& d : keep) {
    d.x1 = std::clamp((d.x1 - lb.pad_left) / lb.scale, 0.f, static_cast<float>(img_w));
    d.x2 = std::clamp((d.x2 - lb.pad_left) / lb.scale, 0.f, static_cast<float>(img_w));
    d.y1 = std::clamp((d.y1 - lb.pad_top) / lb.scale, 0.f, static_cast<float>(img_h));
    d.y2 = std::clamp((d.y2 - lb.pad_top) / lb.scale, 0.f, static_cast<float>(img_h));
  }
  return keep;
}

}  // namespace yolo
