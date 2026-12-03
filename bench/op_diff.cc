#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP

#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "compiler.h"
#include "eval_util.h"
#include "npu_delegate.h"
#include "tee_log.h"

using namespace npu;

struct Variant {
  const char *name;
  BuildOpt opt;
};

struct TypeStat {
  int ops = 0;
  int diff[4] = {0, 0, 0, 0};
  int maxd[4] = {0, 0, 0, 0};
  int delegated[4] = {0, 0, 0, 0};
};

static void put_tensor(tflite::Interpreter &dst, int t, const tflite::Interpreter &src) {
  const TfLiteTensor *s = src.tensor(t);
  TfLiteTensor *d = dst.tensor(t);
  if (s && d && s->bytes == d->bytes) std::copy(s->data.raw, s->data.raw + s->bytes, d->data.raw);
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: op_diff <log> <model.tflite> <input: rand:SEED or image path>... [--no-npu]\n");
    return 2;
  }
  TeeLog log(argv[1]);
  const std::string mpath = argv[2];
  std::vector<std::string> specs;
  bool use_npu = true;
  for (int i = 3; i < argc; ++i) {
    if (std::string(argv[i]) == "--no-npu")
      use_npu = false;
    else
      specs.push_back(argv[i]);
  }
  FlatModel fm;
  if (!fm.load(mpath)) {
    log.printf("op_diff FAIL: cannot load %s\n", mpath.c_str());
    return 1;
  }
  const tflite::Model *raw = tflite::GetModel(fm.buf.data());
  const int nops = (int)raw->subgraphs()->Get(0)->operators()->size();

  std::unique_ptr<BoardNpu> npu;
  std::unique_ptr<BoardBackend> hw;
  DelegateContext dc;
  TfLiteDelegate *d = nullptr;
  const Model model = load_model(mpath);
  Compiled comp;
  if (use_npu) {
    std::string err;
    npu = std::make_unique<BoardNpu>();
    if (!npu->open(err)) {
      log.printf("op_diff FAIL: %s\n", err.c_str());
      return 1;
    }
    hw = std::make_unique<BoardBackend>(*npu);
    comp = compile_model(model);
    prepare_delegate_context(dc, model, comp, *hw, npu->ddr());
    d = create_npu_delegate(&dc);
  }
  log.printf("op_diff %s: %d ops\n", model.name.c_str(), nops);

  const Variant iso[4] = {{"ref", {CpuKind::Reference, 1, true, false, nullptr}},
                          {"builtin2", {CpuKind::Builtin, 2, true, false, nullptr}},
                          {"xnn1", {CpuKind::Xnnpack, 1, true, false, nullptr}},
                          {"xnn2", {CpuKind::Xnnpack, 2, true, false, nullptr}}};
  const Variant pipe[6] = {{"builtin 1 thread", {CpuKind::Builtin, 1, true, false, nullptr}},
                           {"builtin 2 threads", {CpuKind::Builtin, 2, true, false, nullptr}},
                           {"XNNPACK QS8 1 thread", {CpuKind::Xnnpack, 1, true, false, nullptr}},
                           {"XNNPACK QS8 2 threads", {CpuKind::Xnnpack, 2, true, false, nullptr}},
                           {"XNNPACK no QS8 flag 2 thr", {CpuKind::Xnnpack, 2, false, false, nullptr}},
                           {"reference 2 threads", {CpuKind::Reference, 2, true, false, nullptr}}};
  std::map<std::string, TypeStat> types;
  std::vector<std::string> type_order;
  int first_xnn_op = -1;

  for (const auto &spec : specs) {
    auto ref = build_interp(*fm.fb, {CpuKind::Reference, 1, true, true, nullptr});
    std::string err;
    const auto in = make_input(*ref->interp, spec, err);
    if (in.empty()) {
      log.printf("input %s: %s, skipped\n", spec.c_str(), err.c_str());
      continue;
    }
    put_inputs(*ref->interp, in);
    ref->interp->Invoke();
    const auto want = get_outputs(*ref->interp);
    log.printf("\n=== input %s\n", spec.c_str());

    log.printf("-- whole pipeline, final output vs reference (1 thread):\n");
    for (const auto &v : pipe) {
      auto p = build_interp(*fm.fb, v.opt);
      if (!p) {
        log.printf("  %-28s setup failed\n", v.name);
        continue;
      }
      put_inputs(*p->interp, in);
      p->interp->Invoke();
      TDiff t;
      for (size_t k = 0; k < p->interp->outputs().size(); ++k) t.merge(tensor_diff(p->interp->tensor(p->interp->outputs()[k]), ref->interp->tensor(ref->interp->outputs()[k])));
      log.printf("  %-28s delegated nodes %2d, nodes run %3zu, differ %8zu of %8zu bytes, max|d| %2d\n", v.name, delegated_nodes(*p->interp), p->interp->execution_plan().size(),
                 t.differ, t.bytes, t.maxd);
    }

    {
      auto b = build_interp(*fm.fb, {CpuKind::Builtin, 2, true, true, nullptr});
      put_inputs(*b->interp, in);
      b->interp->Invoke();
      int first = -1, ndiff = 0;
      for (int idx : b->interp->execution_plan()) {
        const TfLiteNode &node = b->interp->node_and_registration(idx)->first;
        TDiff t;
        for (int k = 0; k < node.outputs->size; ++k) t.merge(tensor_diff(b->interp->tensor(node.outputs->data[k]), ref->interp->tensor(node.outputs->data[k])));
        if (t.differ) {
          ++ndiff;
          if (first < 0) {
            first = idx;
            log.printf("-- builtin 2 threads, full graph: first op whose output differs from reference: op %d %s (differ %zu of %zu, max|d| %d)\n", idx, op_name(raw, idx).c_str(),
                       t.differ, t.bytes, t.maxd);
          }
        }
      }
      if (first < 0) log.printf("-- builtin 2 threads, full graph: every intermediate tensor equals reference\n");
      else log.printf("   builtin: %d of %zu ops have an output differing from reference\n", ndiff, b->interp->execution_plan().size());
    }

    if (d) {
      auto np = build_interp(*fm.fb, {CpuKind::Builtin, 2, true, true, d});
      if (!np) {
        log.printf("-- NPU path setup failed: %s\n", dc.error.c_str());
      } else {
        put_inputs(*np->interp, in);
        np->interp->Invoke();
        log.printf("-- NPU path (NPU delegate + builtin kernels for the rest), every node output vs reference:\n");
        for (int idx : np->interp->execution_plan()) {
          const auto *nr = np->interp->node_and_registration(idx);
          const TfLiteNode &node = nr->first;
          const bool del = nr->second.builtin_code == kTfLiteBuiltinDelegate;
          for (int k = 0; k < node.outputs->size; ++k) {
            const int t = node.outputs->data[k];
            const TDiff td = tensor_diff(np->interp->tensor(t), ref->interp->tensor(t));
            log.printf("  node %3d %-22s tensor %4d %-40.40s differ %7zu of %7zu, max|d| %d\n", idx, del ? "NPU partition" : (idx < nops ? op_name(raw, idx).c_str() : "?"), t,
                       np->interp->tensor(t)->name ? np->interp->tensor(t)->name : "", td.differ, td.bytes, td.maxd);
          }
        }
      }
    }

    log.printf("-- each op alone, same input taken from the reference run (ref / builtin2 / xnn1 / xnn2):\n");
    for (int i = 0; i < nops; ++i) {
      auto so = single_op_model(fm.buf, i);
      const std::string nm = op_name(raw, i);
      if (!types.count(nm)) type_order.push_back(nm);
      TypeStat &ts = types[nm];
      ++ts.ops;
      if (!so) {
        log.printf("  op %3d %-20s cannot build single-op model\n", i, nm.c_str());
        continue;
      }
      std::string line;
      for (int v = 0; v < 4; ++v) {
        auto p = build_interp(*so->fb, iso[v].opt);
        if (!p) {
          line += std::string("  ") + iso[v].name + " setup failed";
          continue;
        }
        for (int t : so->inputs) put_tensor(*p->interp, t, *ref->interp);
        p->interp->Invoke();
        TDiff t;
        for (int o : so->outputs) t.merge(tensor_diff(p->interp->tensor(o), ref->interp->tensor(o)));
        const int dl = delegated_nodes(*p->interp);
        ts.delegated[v] += dl > 0;
        if (t.differ) {
          ++ts.diff[v];
          if (v >= 2 && first_xnn_op < 0) first_xnn_op = i;
        }
        if (t.maxd > ts.maxd[v]) ts.maxd[v] = t.maxd;
        char b[128];
        std::snprintf(b, sizeof b, "  %s%s %zu/%zu max %d", iso[v].name, dl ? "*" : "", t.differ, t.bytes, t.maxd);
        line += b;
      }
      log.printf("  op %3d %-20s%s\n", i, nm.c_str(), line.c_str());
    }
  }

  log.printf("\nsummary %s, each op run alone on identical inputs (* = op taken by XNNPACK):\n", model.name.c_str());
  log.printf("  %-22s %5s  %-18s %-18s %-18s %-18s\n", "op type", "runs", "ref differ/max", "builtin2", "xnn1 (deleg)", "xnn2 (deleg)");
  for (const auto &nm : type_order) {
    const TypeStat &t = types[nm];
    char c[4][40];
    for (int v = 0; v < 4; ++v) std::snprintf(c[v], sizeof c[v], "%d/%d (%d)", t.diff[v], t.maxd[v], t.delegated[v]);
    log.printf("  %-22s %5d  %-18s %-18s %-18s %-18s\n", nm.c_str(), t.ops, c[0], c[1], c[2], c[3]);
  }
  if (first_xnn_op >= 0) log.printf("first op (in graph order) where XNNPACK alone differs from reference: op %d %s\n", first_xnn_op, op_name(raw, first_xnn_op).c_str());
  if (d) delete_npu_delegate(d);
  log.printf("op_diff done\n");
  return 0;
}
