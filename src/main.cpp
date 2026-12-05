// yolo_infer: YOLOv8 ONNX inference in C++ with OpenCV and ONNX Runtime (CPU or CUDA).
//
//   yolo_infer --model yolov8n.onnx --source bus.jpg --save out.jpg
//   yolo_infer --model yolov8n.onnx --source images_dir --val --json preds.json --cuda
//   yolo_infer --model yolov8n.onnx --source bus.jpg --bench 200 --cuda
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "yolo_core.hpp"

namespace fs = std::filesystem;

namespace {

const char* kNames[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"};

struct Args {
  std::string model, source, json, save;
  bool cuda = false, val = false;
  int bench = 0, threads = 0;
  float conf = 0.25f, iou = 0.7f;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[++i];
    };
    if (k == "--model") a.model = next();
    else if (k == "--source") a.source = next();
    else if (k == "--json") a.json = next();
    else if (k == "--save") a.save = next();
    else if (k == "--bench") a.bench = std::stoi(next());
    else if (k == "--threads") a.threads = std::stoi(next());
    else if (k == "--conf") a.conf = std::stof(next());
    else if (k == "--iou") a.iou = std::stof(next());
    else if (k == "--cuda") a.cuda = true;
    else if (k == "--val") a.val = true;
    else throw std::runtime_error("unknown argument " + k);
  }
  if (a.model.empty() || a.source.empty()) throw std::runtime_error("--model and --source are required");
  return a;
}

std::vector<std::string> list_images(const std::string& source) {
  std::vector<std::string> files;
  if (fs::is_directory(source)) {
    for (const auto& e : fs::directory_iterator(source)) {
      const auto ext = e.path().extension().string();
      if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") files.push_back(e.path().string());
    }
    std::sort(files.begin(), files.end());
  } else if (fs::path(source).extension() == ".txt") {
    std::ifstream f(source);
    for (std::string line; std::getline(f, line);) if (!line.empty()) files.push_back(line);
  } else {
    files.push_back(source);
  }
  return files;
}

class Detector {
 public:
  Detector(const Args& a) : env_(ORT_LOGGING_LEVEL_WARNING, "yolo_infer") {
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (a.threads > 0) so.SetIntraOpNumThreads(a.threads);
    if (a.cuda) {
      OrtCUDAProviderOptions cuda{};
      cuda.device_id = 0;
      so.AppendExecutionProvider_CUDA(cuda);
    }
    session_ = std::make_unique<Ort::Session>(env_, a.model.c_str(), so);
    Ort::AllocatorWithDefaultOptions alloc;
    in_name_ = session_->GetInputNameAllocated(0, alloc).get();
    out_name_ = session_->GetOutputNameAllocated(0, alloc).get();
    auto in_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();  // [1,3,H,W]
    net_h_ = static_cast<int>(in_shape[2]);
    net_w_ = static_cast<int>(in_shape[3]);
    cfg_.conf = a.val ? 0.001f : a.conf;
    cfg_.iou = a.iou;
    cfg_.multi_label = a.val;
  }

  struct Timing { double pre = 0, infer = 0, post = 0; };

  std::vector<yolo::Detection> run(const cv::Mat& img, Timing* t = nullptr) {
    using clock = std::chrono::steady_clock;
    auto ms = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    const auto t0 = clock::now();
    const auto lb = yolo::compute_letterbox(img.cols, img.rows, net_w_, net_h_);
    cv::Mat resized;
    if (lb.new_w != img.cols || lb.new_h != img.rows) cv::resize(img, resized, cv::Size(lb.new_w, lb.new_h), 0, 0, cv::INTER_LINEAR);
    else resized = img;
    if (!resized.isContinuous()) resized = resized.clone();
    yolo::fill_input_tensor(resized.data, lb, net_w_, net_h_, chw_);

    const auto t1 = clock::now();
    const std::array<int64_t, 4> shape{1, 3, net_h_, net_w_};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(mem, chw_.data(), chw_.size(), shape.data(), shape.size());
    const char* in_names[] = {in_name_.c_str()};
    const char* out_names[] = {out_name_.c_str()};
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);

    const auto t2 = clock::now();
    const auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();  // [1, 4+nc, anchors]
    const float* data = outputs[0].GetTensorData<float>();
    auto dets = yolo::postprocess(data, static_cast<int>(out_shape[1]), static_cast<int>(out_shape[2]), lb, img.cols, img.rows, cfg_);
    const auto t3 = clock::now();
    if (t) *t = {ms(t0, t1), ms(t1, t2), ms(t2, t3)};
    return dets;
  }

 private:
  Ort::Env env_;
  std::unique_ptr<Ort::Session> session_;
  std::string in_name_, out_name_;
  int net_w_ = 640, net_h_ = 640;
  yolo::NmsConfig cfg_;
  std::vector<float> chw_;
};

void report(const char* name, std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
  std::printf("  %-12s mean %7.3f ms   p50 %7.3f ms   p95 %7.3f ms\n", name, mean, v[v.size() / 2], v[static_cast<size_t>(v.size() * 0.95) - 1]);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args a = parse(argc, argv);
    Detector det(a);
    const auto files = list_images(a.source);
    if (files.empty()) throw std::runtime_error("no images found in " + a.source);

    if (a.bench > 0) {
      const cv::Mat img = cv::imread(files[0]);
      if (img.empty()) throw std::runtime_error("cannot read " + files[0]);
      for (int i = 0; i < 20; ++i) det.run(img);  // warm-up
      std::vector<double> pre, inf, post, total;
      for (int i = 0; i < a.bench; ++i) {
        Detector::Timing t;
        det.run(img, &t);
        pre.push_back(t.pre); inf.push_back(t.infer); post.push_back(t.post); total.push_back(t.pre + t.infer + t.post);
      }
      std::printf("%s, %d runs on %s (image read excluded)\n", a.cuda ? "CUDA" : "CPU", a.bench, files[0].c_str());
      report("preprocess", pre); report("inference", inf); report("postprocess", post); report("total", total);
      return 0;
    }

    std::ofstream json;
    if (!a.json.empty()) { json.open(a.json); json << "[\n"; }
    bool first = true;
    size_t n_det = 0;
    for (const auto& f : files) {
      cv::Mat img = cv::imread(f);
      if (img.empty()) { std::fprintf(stderr, "skip unreadable %s\n", f.c_str()); continue; }
      const auto dets = det.run(img);
      n_det += dets.size();
      if (json.is_open()) {
        const std::string stem = fs::path(f).stem().string();
        for (const auto& d : dets) {
          json << (first ? "" : ",\n") << "{\"file\":\"" << stem << "\",\"cls\":" << d.cls << ",\"score\":" << d.score
               << ",\"bbox\":[" << d.x1 << "," << d.y1 << "," << (d.x2 - d.x1) << "," << (d.y2 - d.y1) << "]}";
          first = false;
        }
      }
      if (files.size() == 1) {
        for (const auto& d : dets)
          std::printf("%-14s %.3f  [%.1f, %.1f, %.1f, %.1f]\n", kNames[d.cls % 80], d.score, d.x1, d.y1, d.x2, d.y2);
      }
      if (!a.save.empty() && files.size() == 1) {
        for (const auto& d : dets) {
          cv::rectangle(img, cv::Point2f(d.x1, d.y1), cv::Point2f(d.x2, d.y2), cv::Scalar(0, 200, 0), 2);
          cv::putText(img, std::string(kNames[d.cls % 80]) + " " + std::to_string(d.score).substr(0, 4),
                      cv::Point2f(d.x1, std::max(12.f, d.y1 - 4)), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 200, 0), 2);
        }
        cv::imwrite(a.save, img);
      }
    }
    if (json.is_open()) json << "\n]\n";
    std::printf("%zu images, %zu detections\n", files.size(), n_det);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
