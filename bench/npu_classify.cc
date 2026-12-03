#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#include "stb_image.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "bench_util.h"
#include "image_util.h"
#include "compiler.h"
#include "npu_delegate.h"
#include "tee_log.h"

using namespace npu;

struct Top {
  int idx;
  double p;
};

static std::vector<Top> top5(const tflite::Interpreter &in) {
  const TfLiteTensor *t = in.tensor(in.outputs()[0]);
  const int n = (int)t->bytes;
  std::vector<Top> v;
  for (int i = 0; i < n; ++i) v.push_back({i, (t->data.int8[i] - t->params.zero_point) * (double)t->params.scale});
  std::stable_sort(v.begin(), v.end(), [](const Top &a, const Top &b) { return a.p > b.p; });
  v.resize(std::min(5, n));
  return v;
}

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: npu_classify <model.tflite> <image> <labels.txt> <log> [runs] [warmup]\n");
    return 2;
  }
  const std::string mpath = argv[1], ipath = argv[2], lpath = argv[3];
  TeeLog log(argv[4]);
  const int runs = argc > 5 ? std::atoi(argv[5]) : 20;
  const int warmup = argc > 6 ? std::atoi(argv[6]) : 3;

  std::vector<std::string> labels;
  {
    std::ifstream lf(lpath);
    std::string s;
    while (std::getline(lf, s)) {
      while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
      labels.push_back(s);
    }
  }
  int w = 0, h = 0, ch = 0;
  uint8_t *img = stbi_load(ipath.c_str(), &w, &h, &ch, 3);
  if (!img) {
    log.printf("npu_classify FAIL: cannot decode %s (%s)\n", ipath.c_str(), stbi_failure_reason());
    return 1;
  }
  FlatModel fm;
  if (!fm.load(mpath)) {
    log.printf("npu_classify FAIL: cannot load %s\n", mpath.c_str());
    return 1;
  }
  auto cpu = make_interp(*fm.fb, CpuKind::Xnnpack, 2);
  const TfLiteTensor *it = cpu->interp->tensor(cpu->interp->inputs()[0]);
  const int ih = it->dims->data[1], iw = it->dims->data[2];
  const double t0 = now_ms();
  const auto rgb = crop_resize(img, w, h, 3, iw, ih);
  stbi_image_free(img);
  std::vector<std::vector<char>> in(1, quantize_pixels(rgb, 3, it->params.scale, it->params.zero_point, it->bytes));
  log.printf("image %s: %dx%d, %d channels -> centre crop + bilinear resize to %dx%d RGB, scaled to [-1,1], quantized (scale %.8f, zero point %d), preprocessing %.1f ms\n",
             ipath.c_str(), w, h, ch, iw, ih, it->params.scale, it->params.zero_point, now_ms() - t0);

  put_inputs(*cpu->interp, in);
  std::vector<double> tc;
  for (int i = 0; i < warmup + runs; ++i) {
    const double s = now_ms();
    cpu->interp->Invoke();
    if (i >= warmup) tc.push_back(now_ms() - s);
  }
  const auto top_c = top5(*cpu->interp);
  const auto out_c = get_outputs(*cpu->interp);

  std::string err;
  BoardNpu npu;
  if (!npu.open(err)) {
    log.printf("npu_classify FAIL: %s\n", err.c_str());
    return 1;
  }
  BoardBackend hw(npu);
  const Model model = load_model(mpath);
  const Compiled comp = compile_model(model);
  DelegateContext dc;
  prepare_delegate_context(dc, model, comp, hw, npu.ddr());
  TfLiteDelegate *d = create_npu_delegate(&dc);
  auto np = make_interp(*fm.fb, CpuKind::Builtin, 2, d);
  if (!np) {
    log.printf("npu_classify FAIL: delegate (%s)\n", dc.error.c_str());
    return 1;
  }
  auto ref = make_interp(*fm.fb, CpuKind::Reference, 1);
  put_inputs(*ref->interp, in);
  ref->interp->Invoke();
  const auto out_r = get_outputs(*ref->interp);
  ref.reset();
  auto bi = make_interp(*fm.fb, CpuKind::Builtin, 2);
  put_inputs(*bi->interp, in);
  bi->interp->Invoke();
  const auto out_b = get_outputs(*bi->interp);
  bi.reset();

  put_inputs(*np->interp, in);
  std::vector<double> tn;
  int bad_runs = 0;
  for (int i = 0; i < warmup + runs; ++i) {
    const double s = now_ms();
    np->interp->Invoke();
    if (i >= warmup) tn.push_back(now_ms() - s);
    bad_runs += count_diff(get_outputs(*np->interp), out_r) != 0;
  }
  const auto top_n = top5(*np->interp);
  const auto out_n = get_outputs(*np->interp);

  auto name = [&](int i) { return i < (int)labels.size() ? labels[i] : std::string("?"); };
  log.printf("\n%-4s %-34s %9s   %-34s %9s\n", "rank", "CPU (XNNPACK 2 threads)", "prob", "NPU (delegate)", "prob");
  for (size_t k = 0; k < top_c.size(); ++k)
    log.printf("%-4zu %-34s %8.2f%%   %-34s %8.2f%%\n", k + 1, name(top_c[k].idx).substr(0, 34).c_str(), 100 * top_c[k].p, name(top_n[k].idx).substr(0, 34).c_str(),
               100 * top_n[k].p);
  log.printf("time per image (median of %d, first %d dropped): CPU %.2f ms, NPU %.2f ms, speedup %.2fx\n", runs, warmup, median_of(tc), median_of(tn), median_of(tc) / median_of(tn));
  log.printf("output bytes: NPU vs CPU reference kernels differ %zu, NPU vs XNNPACK differ %zu (of %zu)\n", count_diff(out_n, out_r), count_diff(out_n, out_c), out_n[0].size());
  log.printf("NPU runs not matching CPU reference kernels: %d of %d\n", bad_runs, warmup + runs);
  log.printf("CPU builtin kernels without NPU: vs reference differ %zu, vs NPU differ %zu\n", count_diff(out_b, out_r), count_diff(out_b, out_n));
  for (size_t i = 0; i < out_n[0].size() && i < out_r[0].size(); ++i)
    if (out_n[0][i] != out_r[0][i])
      log.printf("  byte %zu (%s): reference %d, NPU %d, XNNPACK %d\n", i, name((int)i).c_str(), (int)(int8_t)out_r[0][i], (int)(int8_t)out_n[0][i], (int)(int8_t)out_c[0][i]);
  if (top_c[0].idx != top_n[0].idx)
    log.printf("TOP-1 DIFFERS: CPU says '%s', NPU says '%s'\n", name(top_c[0].idx).c_str(), name(top_n[0].idx).c_str());
  else
    log.printf("top-1 identical on CPU and NPU: %s\n", name(top_n[0].idx).c_str());
  np.reset();
  delete_npu_delegate(d);
  return 0;
}
