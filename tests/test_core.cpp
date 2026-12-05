// Checks the C++ core against Ultralytics' Python results saved by tools/make_fixtures.py.
// Usage: test_core <fixture_dir>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "yolo_core.hpp"

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}

template <typename T>
std::vector<T> read_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) { std::printf("missing file: %s\n", path.c_str()); return {}; }
  std::vector<T> v(static_cast<size_t>(f.tellg()) / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
  return v;
}

std::vector<yolo::Detection> read_dets(std::ifstream& f) {
  std::string key;
  int n = 0;
  f >> key >> n;
  std::vector<yolo::Detection> d(n);
  for (auto& x : d) f >> x.x1 >> x.y1 >> x.x2 >> x.y2 >> x.score >> x.cls;
  return d;
}

// Every reference detection must have a C++ detection of the same class with IoU > 0.99 and close score.
int unmatched(const std::vector<yolo::Detection>& ref, const std::vector<yolo::Detection>& got) {
  int miss = 0;
  for (const auto& r : ref) {
    bool found = false;
    for (const auto& g : got) {
      if (g.cls == r.cls && std::fabs(g.score - r.score) < 1e-4f && yolo::iou(g, r) > 0.99f) { found = true; break; }
    }
    if (!found) ++miss;
  }
  return miss;
}

void unit_tests() {
  // Letterbox for a 810x1080 portrait image: scale 640/1080, new size 480x640, 80 px each side.
  const auto lb = yolo::compute_letterbox(810, 1080, 640, 640);
  check(lb.new_w == 480 && lb.new_h == 640 && lb.pad_left == 80 && lb.pad_right == 80 && lb.pad_top == 0,
        "letterbox 810x1080 -> 480x640 with 80 px side padding");
  // IoU of identical and disjoint boxes.
  const yolo::Detection a{0, 0, 10, 10, 1.f, 0}, b{20, 20, 30, 30, 1.f, 0};
  check(std::fabs(yolo::iou(a, a) - 1.f) < 1e-6f && yolo::iou(a, b) == 0.f, "IoU of identical and disjoint boxes");
}

}  // namespace

int main(int argc, char** argv) {
  unit_tests();
  if (argc < 2) {
    std::printf("No fixture dir given: only unit tests ran.\n");
    return failures ? 1 : 0;
  }
  const std::string dir = argv[1];
  std::ifstream meta(dir + "/meta.txt");
  int w, h, new_w, new_h, rows, anchors;
  meta >> w >> h >> new_w >> new_h >> rows >> anchors;
  const auto ref_predict = read_dets(meta);
  const auto ref_val = read_dets(meta);

  const auto lb = yolo::compute_letterbox(w, h, 640, 640);
  check(lb.new_w == new_w && lb.new_h == new_h, "letterbox size matches Ultralytics");

  const auto resized = read_bin<uint8_t>(dir + "/resized.bin");
  const auto expected = read_bin<float>(dir + "/tensor.bin");
  std::vector<float> chw;
  yolo::fill_input_tensor(resized.data(), lb, 640, 640, chw);
  float max_diff = 0.f;
  for (size_t i = 0; i < chw.size() && i < expected.size(); ++i) max_diff = std::fmax(max_diff, std::fabs(chw[i] - expected[i]));
  check(chw.size() == expected.size() && max_diff < 1e-6f, "input tensor matches Ultralytics (max diff " + std::to_string(max_diff) + ")");

  const auto out = read_bin<float>(dir + "/output.bin");
  yolo::NmsConfig pcfg;  // predict defaults: conf 0.25, single label
  const auto got_p = yolo::postprocess(out.data(), rows, anchors, lb, w, h, pcfg);
  check(got_p.size() == ref_predict.size() && unmatched(ref_predict, got_p) == 0,
        "predict detections match (" + std::to_string(got_p.size()) + " vs " + std::to_string(ref_predict.size()) + ")");

  yolo::NmsConfig vcfg;
  vcfg.conf = 0.001f;
  vcfg.multi_label = true;
  const auto got_v = yolo::postprocess(out.data(), rows, anchors, lb, w, h, vcfg);
  const int miss = unmatched(ref_val, got_v);
  check(got_v.size() == ref_val.size() && miss == 0,
        "validation detections match (" + std::to_string(got_v.size()) + " vs " + std::to_string(ref_val.size()) +
            ", unmatched " + std::to_string(miss) + ")");

  std::printf("%s\n", failures ? "SOME TESTS FAILED" : "ALL TESTS PASSED");
  return failures ? 1 : 0;
}
