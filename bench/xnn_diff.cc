#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#include "stb_image.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "bench_util.h"
#include "compiler.h"
#include "image_util.h"
#include "npu_delegate.h"
#include "tee_log.h"

using namespace npu;

struct Diff {
  uint64_t bytes = 0, differ = 0, d1 = 0, d2 = 0, d3 = 0, sum = 0;
  int maxd = 0;
  void add(const std::vector<std::vector<char>> &a, const std::vector<std::vector<char>> &b) {
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
      for (size_t k = 0; k < a[i].size() && k < b[i].size(); ++k) {
        const int d = std::abs((int)(int8_t)a[i][k] - (int)(int8_t)b[i][k]);
        ++bytes;
        sum += d;
        maxd = std::max(maxd, d);
        if (d) ++differ;
        if (d == 1) ++d1;
        else if (d == 2) ++d2;
        else if (d >= 3) ++d3;
      }
  }
  void merge(const Diff &o) {
    bytes += o.bytes;
    differ += o.differ;
    d1 += o.d1;
    d2 += o.d2;
    d3 += o.d3;
    sum += o.sum;
    maxd = std::max(maxd, o.maxd);
  }
};

static int argmax(const std::vector<char> &v) {
  int best = 0;
  for (size_t i = 1; i < v.size(); ++i)
    if ((int8_t)v[i] > (int8_t)v[best]) best = (int)i;
  return best;
}

static void print_diff(TeeLog &log, const char *what, const Diff &d) {
  log.printf("  %-32s bytes %9llu  differ %9llu (%5.1f%%)  max|d| %3d LSB  mean|d| over all %.4f, over differing %.3f LSB  |d|=1: %llu  |d|=2: %llu  |d|>=3: %llu\n", what,
             (unsigned long long)d.bytes, (unsigned long long)d.differ, d.bytes ? 100.0 * d.differ / d.bytes : 0.0, d.maxd, d.bytes ? (double)d.sum / d.bytes : 0.0,
             d.differ ? (double)d.sum / d.differ : 0.0, (unsigned long long)d.d1, (unsigned long long)d.d2, (unsigned long long)d.d3);
}

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: xnn_diff <log> <random_inputs> <labels.txt> <model.tflite> [image...]\n");
    return 2;
  }
  TeeLog log(argv[1]);
  const int seeds = std::atoi(argv[2]);
  const std::string lpath = argv[3], mpath = argv[4];
  std::vector<std::string> images(argv + 5, argv + argc);
  std::vector<std::string> labels;
  {
    std::ifstream lf(lpath);
    std::string s;
    while (std::getline(lf, s)) labels.push_back(s);
  }
  FlatModel fm;
  if (!fm.load(mpath)) {
    log.printf("xnn_diff FAIL: cannot load %s\n", mpath.c_str());
    return 1;
  }
  std::string err;
  BoardNpu npu;
  if (!npu.open(err)) {
    log.printf("xnn_diff FAIL: %s\n", err.c_str());
    return 1;
  }
  BoardBackend hw(npu);
  const Model model = load_model(mpath);
  const Compiled comp = compile_model(model);
  DelegateContext dc;
  prepare_delegate_context(dc, model, comp, hw, npu.ddr());
  TfLiteDelegate *d = create_npu_delegate(&dc);
  auto ref = make_interp(*fm.fb, CpuKind::Reference, 1);
  auto xnn = make_interp(*fm.fb, CpuKind::Xnnpack, 2);
  auto np = make_interp(*fm.fb, CpuKind::Builtin, 2, d);
  if (!ref || !xnn || !np) {
    log.printf("xnn_diff FAIL: interpreter setup (%s)\n", dc.error.c_str());
    return 1;
  }
  const TfLiteTensor *it = ref->interp->tensor(ref->interp->inputs()[0]);
  const int ih = it->dims->data[1], iw = it->dims->data[2], ic = it->dims->size > 3 ? it->dims->data[3] : 1;
  const bool classifier = get_outputs(*ref->interp).size() == 1 && get_outputs(*ref->interp)[0].size() == labels.size();
  log.printf("model %s: input %dx%dx%d, outputs:", model.name.c_str(), ih, iw, ic);
  for (int id : ref->interp->outputs()) {
    const TfLiteTensor *t = ref->interp->tensor(id);
    log.printf(" %zu B (1 LSB = %.6f, zero point %d)", t->bytes, t->params.scale, t->params.zero_point);
  }
  log.printf("\n");

  Diff rnd_xr, rnd_nr, img_xr, img_nr;
  int top1_rnd = 0, top1_img = 0;
  auto run = [&](const std::vector<std::vector<char>> &in, Diff &xr, Diff &nr, int &top1, const std::string &tag) {
    put_inputs(*ref->interp, in);
    put_inputs(*xnn->interp, in);
    put_inputs(*np->interp, in);
    ref->interp->Invoke();
    xnn->interp->Invoke();
    np->interp->Invoke();
    const auto r = get_outputs(*ref->interp), x = get_outputs(*xnn->interp), n = get_outputs(*np->interp);
    Diff one;
    one.add(x, r);
    xr.merge(one);
    nr.add(n, r);
    std::string extra;
    if (classifier) {
      const int a = argmax(r[0]), b = argmax(x[0]), c = argmax(n[0]);
      if (a != b) ++top1;
      extra = " top-1 ref '" + labels[a] + "' xnnpack '" + labels[b] + "' npu '" + labels[c] + "'";
    }
    log.printf("  %-28s XNNPACK vs ref: differ %6llu of %llu, max|d| %d%s\n", tag.c_str(), (unsigned long long)one.differ, (unsigned long long)one.bytes, one.maxd, extra.c_str());
  };
  for (int s = 1; s <= seeds; ++s) run(random_inputs(*ref->interp, 1000 + s), rnd_xr, rnd_nr, top1_rnd, "random seed " + std::to_string(1000 + s));
  int nimg = 0;
  for (const auto &path : images) {
    int w = 0, h = 0, c = 0;
    uint8_t *px = stbi_load(path.c_str(), &w, &h, &c, ic == 1 ? 1 : 3);
    if (!px) {
      log.printf("  image %s: cannot decode (%s), skipped\n", path.c_str(), stbi_failure_reason());
      continue;
    }
    const auto rs = crop_resize(px, w, h, ic == 1 ? 1 : 3, iw, ih);
    stbi_image_free(px);
    std::vector<std::vector<char>> in(1, std::vector<char>(it->bytes));
    for (size_t i = 0; i < rs.size() && i < it->bytes; ++i) in[0][i] = (char)((int)rs[i] - 128);
    std::string tag = path.substr(path.find_last_of('/') + 1);
    run(in, img_xr, img_nr, top1_img, tag.substr(0, 28));
    ++nimg;
  }
  log.printf("summary %s, XNNPACK (2 threads) vs TFLite reference kernels:\n", model.name.c_str());
  print_diff(log, ("random inputs x" + std::to_string(seeds)).c_str(), rnd_xr);
  if (nimg) print_diff(log, ("real images x" + std::to_string(nimg)).c_str(), img_xr);
  log.printf("summary %s, NPU vs TFLite reference kernels:\n", model.name.c_str());
  print_diff(log, ("random inputs x" + std::to_string(seeds)).c_str(), rnd_nr);
  if (nimg) print_diff(log, ("real images x" + std::to_string(nimg)).c_str(), img_nr);
  if (classifier) log.printf("top-1 XNNPACK != reference: %d of %d random inputs, %d of %d real images\n", top1_rnd, seeds, top1_img, nimg);
  np.reset();
  delete_npu_delegate(d);
  const bool ok = rnd_nr.differ == 0 && img_nr.differ == 0;
  log.printf("xnn_diff %s %s\n", model.name.c_str(), ok ? "PASS (NPU == reference)" : "NPU DIFFERS FROM REFERENCE");
  return ok ? 0 : 1;
}
