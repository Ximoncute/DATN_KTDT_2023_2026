#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <mutex>
#include <thread>
#include <vector>

#include "compiler.h"
#include "npu_board.h"
#include "npu_delegate.h"
#include "runner.h"
#include "tee_log.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/interpreter_builder.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/kernels/register_ref.h"
#include "tensorflow/lite/model_builder.h"
#include "tflite_fixups.h"

using namespace npu;

static std::unique_ptr<tflite::Interpreter> build(const tflite::FlatBufferModel &fb, bool reference, int threads) {
  std::unique_ptr<tflite::Interpreter> interp;
  if (reference) {
    tflite::ops::builtin::BuiltinRefOpResolver r;
    tflite::InterpreterBuilder(fb, r)(&interp);
  } else {
    tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates r;
    tflite::InterpreterBuilder(fb, r)(&interp);
  }
  if (interp) interp->SetNumThreads(threads);
  return interp;
}

static void set_inputs(tflite::Interpreter &in, int seed) {
  std::mt19937 rng(seed);
  for (int id : in.inputs()) {
    TfLiteTensor *t = in.tensor(id);
    for (size_t i = 0; i < t->bytes; ++i) t->data.raw[i] = (char)(rng() & 0xff);
  }
}

static std::vector<std::vector<char>> get_outputs(tflite::Interpreter &in) {
  std::vector<std::vector<char>> o;
  for (int id : in.outputs()) {
    const TfLiteTensor *t = in.tensor(id);
    o.emplace_back(t->data.raw, t->data.raw + t->bytes);
  }
  return o;
}

class LockedBackend : public Backend {
 public:
  LockedBackend(Backend &b, std::mutex &m) : b_(b), m_(m) {}
  bool run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) override {
    std::lock_guard<std::mutex> g(m_);
    return b_.run_program(ddr, prog_addr, count, err);
  }

 private:
  Backend &b_;
  std::mutex &m_;
};

static Ddr make_view(const Ddr &win, uint32_t base, size_t size) {
  Ddr d;
  d.base = base;
  d.ext = win.ext + (base - win.base);
  d.ext_size = size;
  return d;
}

static double pct(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(v.size() * q))];
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: npu_tflite <model.tflite> <log> <sim|board> [runs] [batch] [threads] [seeds]\n");
    return 2;
  }
  const std::string path = argv[1];
  TeeLog log(argv[2]);
  const bool board = std::string(argv[3]) == "board";
  const int runs = argc > 4 ? std::atoi(argv[4]) : 100;
  const int batch = argc > 5 ? std::atoi(argv[5]) : 16;
  const int threads = argc > 6 ? std::atoi(argv[6]) : 2;
  const int seeds = argc > 7 ? std::atoi(argv[7]) : 2;

  std::ifstream fin(path, std::ios::binary);
  std::vector<char> buf((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());
  fix_quantized_dimension(buf);
  auto fb = tflite::FlatBufferModel::BuildFromBuffer(buf.data(), buf.size());
  if (!fb) {
    log.printf("npu_tflite FAIL: cannot load %s\n", path.c_str());
    return 1;
  }
  double t0 = now_ms();
  const Model model = load_model(path);
  const Compiled comp = compile_model(model);
  log.printf("model %s: compile %.1f ms, %zu NPU layers, image %zu B\n", model.name.c_str(), now_ms() - t0, comp.layers.size(), comp.image.size());

  std::unique_ptr<BoardNpu> npu;
  std::unique_ptr<BoardBackend> hw;
  SimBackend sim;
  Backend *backend = &sim;
  Ddr host_ddr;
  std::vector<uint8_t> host_mem;
  Ddr *ddr = &host_ddr;
  if (board) {
    std::string err;
    npu = std::make_unique<BoardNpu>();
    if (!npu->open(err)) {
      log.printf("npu_tflite FAIL: %s\n", err.c_str());
      return 1;
    }
    hw = std::make_unique<BoardBackend>(*npu);
    backend = hw.get();
    ddr = &npu->ddr();
  } else {
    host_mem.assign(2 * (((comp.image.size() + 4096) | 0xFFFFF) + 1), 0);
    host_ddr.ext = host_mem.data();
    host_ddr.ext_size = host_mem.size();
  }

  DelegateContext dc;
  t0 = now_ms();
  prepare_delegate_context(dc, model, comp, *backend, *ddr);
  log.printf("image load %.1f ms\n", now_ms() - t0);

  int fails = 0;
  for (int seed = 1; seed <= seeds; ++seed) {
    auto ref = build(*fb, true, 1);
    ref->AllocateTensors();
    set_inputs(*ref, seed);
    t0 = now_ms();
    ref->Invoke();
    const double ref_ms = now_ms() - t0;
    const auto want = get_outputs(*ref);

    auto del = build(*fb, true, 1);
    TfLiteDelegate *d = create_npu_delegate(&dc);
    dc.partitions = 0;
    dc.delegated_ops = 0;
    if (del->ModifyGraphWithDelegate(d) != kTfLiteOk || del->AllocateTensors() != kTfLiteOk) {
      log.printf("verify seed %d FAIL: delegate rejected (%s)\n", seed, dc.error.c_str());
      delete_npu_delegate(d);
      return 1;
    }
    set_inputs(*del, seed);
    if (del->Invoke() != kTfLiteOk) {
      log.printf("verify seed %d FAIL: invoke (%s)\n", seed, dc.error.c_str());
      return 1;
    }
    const auto got = get_outputs(*del);
    int bad = 0;
    for (size_t i = 0; i < want.size(); ++i) bad += got[i] != want[i];
    log.printf("verify %s seed %d: %d partitions, %d of %zu ops on NPU, outputs vs TFLite reference: %d of %zu differ (reference CPU %.1f ms)\n", model.name.c_str(), seed,
               dc.partitions, dc.delegated_ops, model.ops.size(), bad, want.size(), ref_ms);
    fails += bad;
    del.reset();
    delete_npu_delegate(d);
  }
  if (fails) {
    log.printf("npu_tflite %s FAIL\n", model.name.c_str());
    return 1;
  }

  auto ref = build(*fb, true, 1);
  ref->AllocateTensors();
  set_inputs(*ref, 1);
  ref->Invoke();
  const auto want = get_outputs(*ref);
  auto fast = build(*fb, false, threads);
  TfLiteDelegate *d = create_npu_delegate(&dc);
  if (fast->ModifyGraphWithDelegate(d) != kTfLiteOk || fast->AllocateTensors() != kTfLiteOk) {
    log.printf("timing FAIL: delegate rejected (%s)\n", dc.error.c_str());
    return 1;
  }
  set_inputs(*fast, 1);
  for (int i = 0; i < 5; ++i) fast->Invoke();
  dc.stats = DelegateStats();
  const uint64_t cyc0 = hw ? hw->stats.cycles : 0;
  const double npu_wall0 = hw ? hw->stats.wall_ms : 0;
  std::vector<double> times;
  int out_bad = 0;
  for (int i = 0; i < runs; ++i) {
    t0 = now_ms();
    if (fast->Invoke() != kTfLiteOk) {
      log.printf("timing FAIL: invoke (%s)\n", dc.error.c_str());
      return 1;
    }
    times.push_back(now_ms() - t0);
    out_bad += get_outputs(*fast) != want;
  }
  const double n = runs > 0 ? runs : 1;
  log.printf("latency %s (TFLite builtin %d threads + NPU delegate): median %.3f ms p95 %.3f ms min %.3f ms; outputs vs reference differ in %d of %d runs\n", model.name.c_str(),
             threads, pct(times, 0.5), pct(times, 0.95), pct(times, 0.0), out_bad, runs);
  log.printf("   per inference: write inputs %.3f ms, NPU programs %.3f ms, read outputs %.3f ms, CPU ops and overhead %.3f ms\n", dc.stats.write_ms / n,
             dc.stats.run_ms / n, dc.stats.read_ms / n, pct(times, 0.5) - (dc.stats.write_ms + dc.stats.run_ms + dc.stats.read_ms) / n);
  if (hw) {
    const double cyc = (double)(hw->stats.cycles - cyc0) / n;
    const double wall = (hw->stats.wall_ms - npu_wall0) / n;
    log.printf("   NPU cycles/inference %.0f, NPU busy wall %.3f ms -> clock %.1f MHz, MAC busy total %.1f%%\n", cyc, wall, cyc / (wall * 1e3),
               100.0 * hw->stats.mac_busy / (double)(hw->stats.cycles ? hw->stats.cycles : 1));
  }
  {
    auto ref2 = build(*fb, true, 1);
    ref2->AllocateTensors();
    set_inputs(*ref2, 7);
    ref2->Invoke();
    set_inputs(*fast, 7);
    fast->Invoke();
    const int bad7 = get_outputs(*fast) != get_outputs(*ref2);
    log.printf("input change after %d runs (seed 7) vs reference: %s\n", runs, bad7 ? "DIFFER" : "match");
    out_bad += bad7;
    set_inputs(*fast, 1);
  }
  t0 = now_ms();
  for (int i = 0; i < batch; ++i) fast->Invoke();
  const double tb = now_ms() - t0;
  log.printf("throughput %s batch %d: %.3f ms total, %.3f ms/image, %.2f images/s\n", model.name.c_str(), batch, tb, tb / batch, 1000.0 * batch / tb);
  fast.reset();
  delete_npu_delegate(d);
  {
    const uint32_t span = (uint32_t)(((comp.image.size() + 4096) | 0xFFFFF) + 1);
    CompileOptions o2;
    o2.ddr_base = comp.ddr_base + span;
    const Compiled comp2 = compile_model(model, o2);
    Ddr v1 = make_view(*ddr, comp.ddr_base, span);
    Ddr v2 = make_view(*ddr, o2.ddr_base, span);
    std::mutex mu;
    LockedBackend lb(*backend, mu);
    DelegateContext dc1, dc2;
    prepare_delegate_context(dc1, model, comp, lb, v1);
    prepare_delegate_context(dc2, model, comp2, lb, v2);
    auto f1 = build(*fb, false, 1);
    auto f2 = build(*fb, false, 1);
    TfLiteDelegate *d1 = create_npu_delegate(&dc1);
    TfLiteDelegate *d2 = create_npu_delegate(&dc2);
    if (f1->ModifyGraphWithDelegate(d1) != kTfLiteOk || f2->ModifyGraphWithDelegate(d2) != kTfLiteOk || f1->AllocateTensors() != kTfLiteOk ||
        f2->AllocateTensors() != kTfLiteOk) {
      log.printf("pipelined FAIL: delegate rejected (%s%s)\n", dc1.error.c_str(), dc2.error.c_str());
      return 1;
    }
    set_inputs(*f1, 1);
    set_inputs(*f2, 1);
    f1->Invoke();
    f2->Invoke();
    int bad1 = 0, bad2 = 0;
    t0 = now_ms();
    std::thread th1([&] {
      for (int i = 0; i < batch / 2; ++i) {
        f1->Invoke();
        bad1 += get_outputs(*f1) != want;
      }
    });
    std::thread th2([&] {
      for (int i = 0; i < batch - batch / 2; ++i) {
        f2->Invoke();
        bad2 += get_outputs(*f2) != want;
      }
    });
    th1.join();
    th2.join();
    const double tp = now_ms() - t0;
    log.printf("throughput %s batch %d pipelined (2 DDR images, 2 threads, NPU shared): %.3f ms total, %.3f ms/image, %.2f images/s, outputs differ %d\n",
               model.name.c_str(), batch, tp, tp / batch, 1000.0 * batch / tp, bad1 + bad2);
    out_bad += bad1 + bad2;
    f1.reset();
    f2.reset();
    delete_npu_delegate(d1);
    delete_npu_delegate(d2);
  }
  log.printf("npu_tflite %s %s\n", model.name.c_str(), out_bad ? "FAIL" : "PASS");
  return out_bad ? 1 : 0;
}
