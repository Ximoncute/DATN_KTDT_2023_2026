#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP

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

static std::vector<int> topk(const std::vector<char> &v, int k) {
  std::vector<int> idx(v.size());
  for (size_t i = 0; i < v.size(); ++i) idx[i] = (int)i;
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return (int8_t)v[a] > (int8_t)v[b]; });
  idx.resize(std::min<size_t>(k, idx.size()));
  return idx;
}

struct Acc {
  int top1 = 0, top5 = 0;
  void add(const std::vector<int> &t, int truth) {
    if (truth < 0 || t.empty()) return;
    top1 += t[0] == truth;
    for (int x : t) top5 += x == truth;
  }
};

struct Path {
  TDiff all;
  int images_differ = 0, top1_vs_ref = 0;
  double cos_sum = 0, cos_min = 1;
  Acc acc;
};

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: img_eval <log> <model.tflite> <labels.txt or -> <list.txt: path truth_index>\n");
    return 2;
  }
  TeeLog log(argv[1]);
  const std::string mpath = argv[2], lpath = argv[3], list = argv[4];
  std::vector<std::string> labels;
  if (lpath != "-") {
    std::ifstream lf(lpath);
    std::string s;
    while (std::getline(lf, s)) {
      while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
      labels.push_back(s);
    }
  }
  std::vector<std::pair<std::string, int>> items;
  {
    std::ifstream lf(list);
    std::string s;
    while (std::getline(lf, s)) {
      std::istringstream ss(s);
      std::string p;
      int t = -1;
      if (ss >> p) {
        ss >> t;
        items.push_back({p, t});
      }
    }
  }
  FlatModel fm;
  if (!fm.load(mpath)) {
    log.printf("img_eval FAIL: cannot load %s\n", mpath.c_str());
    return 1;
  }
  const tflite::Model *raw = tflite::GetModel(fm.buf.data());
  const int nops = (int)raw->subgraphs()->Get(0)->operators()->size();
  const bool has_softmax = op_name(raw, nops - 1) == "SOFTMAX";
  const int pre_t = has_softmax ? raw->subgraphs()->Get(0)->operators()->Get(nops - 1)->inputs()->Get(0) : -1;

  std::string err;
  BoardNpu npu;
  if (!npu.open(err)) {
    log.printf("img_eval FAIL: %s\n", err.c_str());
    return 1;
  }
  BoardBackend hw(npu);
  const Model model = load_model(mpath);
  const Compiled comp = compile_model(model);
  DelegateContext dc;
  prepare_delegate_context(dc, model, comp, hw, npu.ddr());
  TfLiteDelegate *d = create_npu_delegate(&dc);

  auto ref = build_interp(*fm.fb, {CpuKind::Reference, 1, true, true, nullptr});
  auto xnn = build_interp(*fm.fb, {CpuKind::Xnnpack, 2, true, false, nullptr});
  auto bi = build_interp(*fm.fb, {CpuKind::Builtin, 2, true, false, nullptr});
  auto np = build_interp(*fm.fb, {CpuKind::Builtin, 2, true, true, d});
  if (!ref || !xnn || !bi || !np) {
    log.printf("img_eval FAIL: interpreter setup (%s)\n", dc.error.c_str());
    return 1;
  }
  std::unique_ptr<SingleOp> sm;
  std::unique_ptr<CpuInterp> sm_ref, sm_bi;
  if (has_softmax) {
    sm = single_op_model(fm.buf, nops - 1);
    sm_ref = build_interp(*sm->fb, {CpuKind::Reference, 1, true, false, nullptr});
    sm_bi = build_interp(*sm->fb, {CpuKind::Builtin, 2, true, false, nullptr});
  }
  const bool classifier = !labels.empty() && ref->interp->outputs().size() == 1 && ref->interp->tensor(ref->interp->outputs()[0])->bytes == labels.size();
  log.printf("img_eval %s: %zu images, classifier %s, last op %s\n", model.name.c_str(), items.size(), classifier ? "yes" : "no", op_name(raw, nops - 1).c_str());
  log.printf("columns: image truth | top-1 ref xnn npu | NPU final vs ref differ/max | pre-softmax NPU vs ref | softmax alone builtin vs ref | XNNPACK vs ref differ/max | builtin vs ref\n");

  Path P[3];
  const char *pname[3] = {"NPU path", "XNNPACK 2 threads", "builtin 2 threads"};
  Acc acc_ref;
  int n = 0, nt = 0, pre_diff = 0, sm_diff = 0, npu_eq_sm = 0, top1_x_vs_n = 0;
  for (const auto &it : items) {
    const auto in = make_input(*ref->interp, it.first, err);
    if (in.empty()) {
      log.printf("%s: %s, skipped\n", it.first.c_str(), err.c_str());
      continue;
    }
    ++n;
    nt += it.second >= 0;
    CpuInterp *ip[4] = {ref.get(), np.get(), xnn.get(), bi.get()};
    for (auto *c : ip) {
      put_inputs(*c->interp, in);
      c->interp->Invoke();
    }
    const auto r = get_outputs(*ref->interp);
    std::vector<std::vector<char>> o[3] = {get_outputs(*np->interp), get_outputs(*xnn->interp), get_outputs(*bi->interp)};
    TDiff dd[3];
    for (int p = 0; p < 3; ++p) {
      for (size_t k = 0; k < r.size(); ++k) {
        dd[p].add(reinterpret_cast<const int8_t *>(o[p][k].data()), reinterpret_cast<const int8_t *>(r[k].data()), r[k].size());
        const double c = cosine(o[p][k], r[k], ref->interp->tensor(ref->interp->outputs()[k])->params.zero_point);
        P[p].cos_sum += c / r.size();
        if (c < P[p].cos_min) P[p].cos_min = c;
      }
      P[p].all.merge(dd[p]);
      P[p].images_differ += dd[p].differ > 0;
    }
    TDiff pre, smd;
    bool npu_matches_sm = false;
    if (has_softmax) {
      pre = tensor_diff(np->interp->tensor(pre_t), ref->interp->tensor(pre_t));
      pre_diff += pre.differ > 0;
      for (auto *c : {sm_ref.get(), sm_bi.get()}) {
        TfLiteTensor *dst = c->interp->tensor(sm->inputs[0]);
        const TfLiteTensor *src = ref->interp->tensor(pre_t);
        std::copy(src->data.raw, src->data.raw + src->bytes, dst->data.raw);
        c->interp->Invoke();
      }
      smd = tensor_diff(sm_bi->interp->tensor(sm->outputs[0]), sm_ref->interp->tensor(sm->outputs[0]));
      sm_diff += smd.differ > 0;
      const TDiff a = tensor_diff(np->interp->tensor(np->interp->outputs()[0]), sm_bi->interp->tensor(sm->outputs[0]));
      npu_matches_sm = a.differ == 0;
      npu_eq_sm += npu_matches_sm;
    }
    std::string tops;
    if (classifier) {
      const auto tr = topk(r[0], 5);
      acc_ref.add(tr, it.second);
      int t1[3];
      for (int p = 0; p < 3; ++p) {
        const auto t = topk(o[p][0], 5);
        P[p].acc.add(t, it.second);
        P[p].top1_vs_ref += t[0] != tr[0];
        t1[p] = t[0];
      }
      top1_x_vs_n += t1[0] != t1[1];
      tops = " | " + labels[tr[0]] + " / " + labels[t1[1]] + " / " + labels[t1[0]];
    }
    const std::string nm = it.first.substr(it.first.find_last_of('/') + 1);
    log.printf("%-36.36s %4d%s | %zu/%d | %zu | %zu%s | %zu/%d | %zu/%d\n", nm.c_str(), it.second, tops.c_str(), dd[0].differ, dd[0].maxd, pre.differ, smd.differ,
               has_softmax ? (npu_matches_sm ? " (NPU = builtin softmax)" : " (NPU != builtin softmax)") : "", dd[1].differ, dd[1].maxd, dd[2].differ, dd[2].maxd);
  }

  log.printf("\nsummary %s over %d inputs:\n", model.name.c_str(), n);
  for (int p = 0; p < 3; ++p)
    log.printf("  %-18s final output vs reference: images differing %d, bytes differing %zu of %zu, max|d| %d LSB, mean|d| over differing %.3f, cosine mean %.6f min %.6f%s\n",
               pname[p], P[p].images_differ, P[p].all.differ, P[p].all.bytes, P[p].all.maxd, P[p].all.differ ? P[p].all.sum / P[p].all.differ : 0.0, n ? P[p].cos_sum / n : 0.0,
               P[p].cos_min, classifier ? (", top-1 differs from reference on " + std::to_string(P[p].top1_vs_ref) + " images").c_str() : "");
  if (has_softmax)
    log.printf("  softmax input (tensor %d, output of the NPU partition) NPU vs reference: differs on %d images\n  softmax alone, builtin vs reference kernel on the same input: differs on %d images\n  NPU path final output equals builtin softmax of the reference input on %d of %d images\n",
               pre_t, pre_diff, sm_diff, npu_eq_sm, n);
  if (classifier) {
    log.printf("  top-1 XNNPACK differs from NPU path on %d images\n", top1_x_vs_n);
    if (nt) {
      log.printf("  accuracy against truth labels (%d labelled inputs):\n", nt);
      log.printf("    %-18s top-1 %d (%.1f%%), top-5 %d (%.1f%%)\n", "reference", acc_ref.top1, 100.0 * acc_ref.top1 / nt, acc_ref.top5, 100.0 * acc_ref.top5 / nt);
      for (int p = 0; p < 3; ++p)
        log.printf("    %-18s top-1 %d (%.1f%%), top-5 %d (%.1f%%)\n", pname[p], P[p].acc.top1, 100.0 * P[p].acc.top1 / nt, P[p].acc.top5, 100.0 * P[p].acc.top5 / nt);
    }
  }
  np.reset();
  delete_npu_delegate(d);
  log.printf("img_eval done\n");
  return 0;
}
