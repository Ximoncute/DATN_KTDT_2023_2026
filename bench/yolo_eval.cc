#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "compiler.h"
#include "eval_util.h"
#include "npu_delegate.h"
#include "tee_log.h"

using namespace npu;

static const char *kCoco[80] = {"person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign",
                                "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
                                "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
                                "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
                                "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor",
                                "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
                                "scissors", "teddy bear", "hair drier", "toothbrush"};

static const float kAnchors[6][2] = {{10, 14}, {23, 27}, {37, 58}, {81, 82}, {135, 169}, {344, 319}};

struct Box {
  float x1, y1, x2, y2, score;
  int cls;
};

static float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static float iou(const Box &a, const Box &b) {
  const float w = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
  const float h = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
  const float i = w * h;
  const float u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - i;
  return u > 0 ? i / u : 0;
}

static std::vector<Box> decode(const tflite::Interpreter &in, float score_th, float iou_th) {
  std::vector<Box> all;
  for (int id : in.outputs()) {
    const TfLiteTensor *t = in.tensor(id);
    const int g = t->dims->data[1], na = t->dims->data[3], nc = t->dims->data[4] - 5;
    const int mask0 = g <= 13 ? 3 : 0;
    const float s = t->params.scale;
    const int zp = t->params.zero_point;
    auto deq = [&](size_t i) { return ((int)t->data.int8[i] - zp) * s; };
    for (int gy = 0; gy < g; ++gy)
      for (int gx = 0; gx < g; ++gx)
        for (int a = 0; a < na; ++a) {
          const size_t base = (((size_t)gy * g + gx) * na + a) * (nc + 5);
          const float obj = sig(deq(base + 4));
          if (obj < score_th) continue;
          int best = 0;
          float bp = 0;
          for (int c = 0; c < nc; ++c) {
            const float p = sig(deq(base + 5 + c));
            if (p > bp) {
              bp = p;
              best = c;
            }
          }
          const float sc = obj * bp;
          if (sc < score_th) continue;
          const float cx = (sig(deq(base)) + gx) / g, cy = (sig(deq(base + 1)) + gy) / g;
          const float w = std::exp(deq(base + 2)) * kAnchors[mask0 + a][0] / 416.0f, h = std::exp(deq(base + 3)) * kAnchors[mask0 + a][1] / 416.0f;
          all.push_back({cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, sc, best});
        }
  }
  std::stable_sort(all.begin(), all.end(), [](const Box &a, const Box &b) { return a.score > b.score; });
  std::vector<Box> keep;
  for (const Box &b : all) {
    bool ok = true;
    for (const Box &k : keep)
      if (k.cls == b.cls && iou(k, b) > iou_th) {
        ok = false;
        break;
      }
    if (ok) keep.push_back(b);
    if (keep.size() >= 100) break;
  }
  return keep;
}

struct Match {
  int same = 0, only_a = 0, only_b = 0;
  float max_dscore = 0, min_iou = 1;
};

static Match compare(const std::vector<Box> &a, const std::vector<Box> &b) {
  Match m;
  std::vector<bool> used(b.size(), false);
  for (const Box &x : a) {
    int bi = -1;
    float bv = 0.5f;
    for (size_t j = 0; j < b.size(); ++j)
      if (!used[j] && b[j].cls == x.cls && iou(x, b[j]) >= bv) {
        bv = iou(x, b[j]);
        bi = (int)j;
      }
    if (bi < 0) {
      ++m.only_a;
      continue;
    }
    used[bi] = true;
    ++m.same;
    m.max_dscore = std::max(m.max_dscore, std::fabs(x.score - b[bi].score));
    m.min_iou = std::min(m.min_iou, bv);
  }
  for (bool u : used) m.only_b += !u;
  return m;
}

static std::string describe(const std::vector<Box> &v) {
  std::ostringstream o;
  for (size_t i = 0; i < v.size() && i < 6; ++i) {
    char b[120];
    std::snprintf(b, sizeof b, "%s%s %.2f [%.2f %.2f %.2f %.2f]", i ? "; " : "", kCoco[v[i].cls], v[i].score, v[i].x1, v[i].y1, v[i].x2, v[i].y2);
    o << b;
  }
  if (v.size() > 6) o << "; +" << v.size() - 6 << " more";
  return o.str();
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: yolo_eval <log> <model.tflite> <list.txt: path ...> [score 0.5] [iou 0.5]\n");
    return 2;
  }
  TeeLog log(argv[1]);
  const std::string mpath = argv[2];
  const float sth = argc > 4 ? std::atof(argv[4]) : 0.5f, ith = argc > 5 ? std::atof(argv[5]) : 0.5f;
  std::vector<std::string> items;
  {
    std::ifstream lf(argv[3]);
    std::string l;
    while (std::getline(lf, l)) {
      std::istringstream ss(l);
      std::string p;
      if (ss >> p) items.push_back(p);
    }
  }
  FlatModel fm;
  if (!fm.load(mpath)) {
    log.printf("yolo_eval FAIL: cannot load %s\n", mpath.c_str());
    return 1;
  }
  const Model model = load_model(mpath);
  const Compiled comp = compile_model(model);
  BoardNpu npu;
  std::string err;
  if (!npu.open(err)) {
    log.printf("yolo_eval FAIL: %s\n", err.c_str());
    return 1;
  }
  BoardBackend hw(npu);
  DelegateContext dc;
  prepare_delegate_context(dc, model, comp, hw, npu.ddr());
  TfLiteDelegate *d = create_npu_delegate(&dc);
  BuildOpt ro, xo, no;
  xo.kind = CpuKind::Xnnpack;
  xo.threads = 2;
  no.kind = CpuKind::Builtin;
  no.threads = 2;
  no.extra = d;
  auto ref = build_interp(*fm.fb, ro), xnn = build_interp(*fm.fb, xo), nin = build_interp(*fm.fb, no);
  if (!ref || !xnn || !nin) {
    log.printf("yolo_eval FAIL: interpreter build (%s)\n", dc.error.c_str());
    return 1;
  }
  log.printf("yolo_eval %s: decode as yolov3-tf2 YoloV3Tiny (anchors /416, 13x13 grid mask 3,4,5, 26x26 grid mask 0,1,2, sigmoid xy/obj/class, exp wh, score = obj x class), hard NMS per class, score >= %.2f, IoU > %.2f suppressed; input center crop, bilinear 416x416, q = pixel - 128\n",
             mpath.c_str(), sth, ith);
  int n = 0, npu_bad = 0, xnn_bad = 0, boxes_ref = 0;
  Match mn, mx;
  for (const auto &path : items) {
    auto in = make_input(*ref->interp, path, err);
    if (in.empty()) {
      log.printf("skip %s: %s\n", path.c_str(), err.c_str());
      continue;
    }
    for (auto *c : {ref.get(), xnn.get(), nin.get()}) {
      put_inputs(*c->interp, in);
      if (c->interp->Invoke() != kTfLiteOk) {
        log.printf("yolo_eval FAIL: invoke on %s (%s)\n", path.c_str(), dc.error.c_str());
        return 1;
      }
    }
    const auto br = decode(*ref->interp, sth, ith), bx = decode(*xnn->interp, sth, ith), bn = decode(*nin->interp, sth, ith);
    const bool nsame = get_outputs(*nin->interp) == get_outputs(*ref->interp);
    const Match a = compare(br, bn), b = compare(br, bx);
    ++n;
    boxes_ref += (int)br.size();
    npu_bad += a.only_a + a.only_b > 0;
    xnn_bad += b.only_a + b.only_b > 0;
    mn.same += a.same;
    mn.only_a += a.only_a;
    mn.only_b += a.only_b;
    mn.max_dscore = std::max(mn.max_dscore, a.max_dscore);
    mn.min_iou = std::min(mn.min_iou, a.min_iou);
    mx.same += b.same;
    mx.only_a += b.only_a;
    mx.only_b += b.only_b;
    mx.max_dscore = std::max(mx.max_dscore, b.max_dscore);
    mx.min_iou = std::min(mx.min_iou, b.min_iou);
    const size_t sl = path.rfind('/');
    log.printf("%s: ref %zu boxes, NPU raw output %s ref, XNNPACK %zu boxes (matched %d, ref only %d, XNNPACK only %d)\n   ref: %s\n", path.substr(sl == std::string::npos ? 0 : sl + 1).c_str(),
               br.size(), nsame ? "identical to" : "DIFFERENT from", bx.size(), b.same, b.only_a, b.only_b, describe(br).c_str());
    if (b.only_a + b.only_b) log.printf("   xnn: %s\n", describe(bx).c_str());
  }
  log.printf("summary %s, %d images, %d boxes from reference:\n", mpath.c_str(), n, boxes_ref);
  log.printf("  NPU vs reference:     matched %d, only in reference %d, only in NPU %d, images with any box difference %d, max |score diff| %.4f, min IoU of matched %.3f\n", mn.same,
             mn.only_a, mn.only_b, npu_bad, mn.max_dscore, mn.same ? mn.min_iou : 0.0f);
  log.printf("  XNNPACK vs reference: matched %d, only in reference %d, only in XNNPACK %d, images with any box difference %d, max |score diff| %.4f, min IoU of matched %.3f\n", mx.same,
             mx.only_a, mx.only_b, xnn_bad, mx.max_dscore, mx.same ? mx.min_iou : 0.0f);
  nin.reset();
  delete_npu_delegate(d);
  log.printf("yolo_eval done\n");
  return 0;
}
