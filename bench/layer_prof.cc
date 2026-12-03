#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "compiler.h"
#include "golden.h"
#include "npu_board.h"
#include "runner.h"
#include "tee_log.h"
#include "tensorflow/lite/core/api/profiler.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/interpreter_builder.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model_builder.h"
#include "tflite_fixups.h"

using namespace npu;

class RecBackend : public Backend {
 public:
  RecBackend(Backend &b, BoardBackend *hw) : b_(b), hw_(hw) {}
  bool run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) override {
    const uint64_t c0 = hw_ ? hw_->stats.cycles : 0;
    const uint64_t m0 = hw_ ? hw_->stats.mac_busy : 0;
    const bool ok = b_.run_program(ddr, prog_addr, count, err);
    cycles.push_back(hw_ ? hw_->stats.cycles - c0 : 0);
    mac.push_back(hw_ ? hw_->stats.mac_busy - m0 : 0);
    return ok;
  }
  std::vector<uint64_t> cycles;
  std::vector<uint64_t> mac;

 private:
  Backend &b_;
  BoardBackend *hw_;
};

class OpProfiler : public tflite::Profiler {
 public:
  struct Op {
    std::string name;
    std::vector<double> us;
  };
  uint32_t BeginEvent(const char *tag, EventType type, int64_t m1, int64_t m2) override {
    open_.push_back({tag ? tag : "", type, m1, now()});
    return (uint32_t)open_.size() - 1;
  }
  void EndEvent(uint32_t h) override {
    if (h >= open_.size()) return;
    const Open &o = open_[h];
    if (o.type == EventType::OPERATOR_INVOKE_EVENT && o.tag.find("XNNPACK") == std::string::npos && o.tag.find("Delegate") == std::string::npos)
      add("tflite:" + o.tag, now() - o.t0, 100000 + o.m1);
  }
  void AddEvent(const char *tag, EventType type, uint64_t us, int64_t m1, int64_t) override {
    if (type == EventType::DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT) add(tag ? tag : "", (double)us, seq_++);
  }
  void reset_open() {
    open_.clear();
    seq_ = 0;
  }
  std::map<int64_t, Op> ops;

 private:
  struct Open {
    std::string tag;
    EventType type;
    int64_t m1;
    double t0;
  };
  static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  void add(const std::string &name, double us, int64_t key) {
    Op &o = ops[key];
    o.name = name;
    o.us.push_back(us);
  }
  std::vector<Open> open_;
  int64_t seq_ = 0;
};

static double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: layer_prof <model.tflite> <log> <sim|board> [runs] [threads]\n");
    return 2;
  }
  const std::string path = argv[1];
  TeeLog log(argv[2]);
  const bool board = std::string(argv[3]) == "board";
  const int runs = argc > 4 ? std::atoi(argv[4]) : 20;
  const int threads = argc > 5 ? std::atoi(argv[5]) : 2;

  const Model model = load_model(path);
  CompileOptions opt;
  opt.layer_per_step = true;
  const Compiled comp = compile_model(model, opt);
  log.printf("model %s: %zu NPU layers compiled one program per layer, image %zu B\n", model.name.c_str(), comp.layers.size(), comp.image.size());

  std::unique_ptr<BoardNpu> npu;
  std::unique_ptr<BoardBackend> hw;
  SimBackend sim;
  Backend *backend = &sim;
  Ddr host;
  std::vector<uint8_t> mem;
  Ddr *ddr = &host;
  if (board) {
    std::string err;
    npu = std::make_unique<BoardNpu>();
    if (!npu->open(err)) {
      log.printf("layer_prof FAIL: %s\n", err.c_str());
      return 1;
    }
    hw = std::make_unique<BoardBackend>(*npu);
    backend = hw.get();
    ddr = &npu->ddr();
  } else {
    mem.assign(comp.image.size() + (1u << 20), 0);
    host.ext = mem.data();
    host.ext_size = mem.size();
  }

  std::vector<std::vector<int8_t>> inputs;
  for (int t : model.inputs) inputs.push_back(make_test_input(model.tensors[t].elements(), 0));
  const auto gold = golden::run_model(model, inputs);
  RecBackend rec(*backend, hw.get());
  RunResult rr = run_compiled(model, comp, rec, inputs, *ddr);
  if (!rr.ok) {
    log.printf("layer_prof FAIL: %s\n", rr.error.c_str());
    return 1;
  }
  int bad = 0;
  for (const auto &L : comp.layers) bad += rr.values[L.out_tensor] != gold[L.out_tensor];
  log.printf("per-layer programs vs golden: %d of %zu layer outputs differ\n", bad, comp.layers.size());
  if (bad) return 1;

  std::vector<int> layer_of_prog;
  for (const auto &s : comp.steps)
    if (s.npu) layer_of_prog.push_back(s.layers.empty() ? -1 : s.layers.front());
  std::vector<std::vector<double>> cyc(layer_of_prog.size()), macb(layer_of_prog.size());
  RunOptions ro;
  ro.load_image = false;
  ro.read_all = false;
  for (int r = 0; r < runs; ++r) {
    rec.cycles.clear();
    rec.mac.clear();
    rr = run_compiled(model, comp, rec, inputs, *ddr, ro);
    if (!rr.ok || rec.cycles.size() != layer_of_prog.size()) {
      log.printf("layer_prof FAIL: timing run %d (%s)\n", r, rr.error.c_str());
      return 1;
    }
    for (size_t i = 0; i < rec.cycles.size(); ++i) {
      cyc[i].push_back((double)rec.cycles[i]);
      macb[i].push_back((double)rec.mac[i]);
    }
  }

  std::ifstream fin(path, std::ios::binary);
  std::vector<char> buf((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());
  fix_quantized_dimension(buf);
  auto fb = tflite::FlatBufferModel::BuildFromBuffer(buf.data(), buf.size());
  std::unique_ptr<tflite::Interpreter> in;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  tflite::InterpreterBuilder(*fb, resolver)(&in);
  OpProfiler prof;
  in->SetProfiler(&prof);
  in->SetNumThreads(threads);
  TfLiteXNNPackDelegateOptions xo = TfLiteXNNPackDelegateOptionsDefault();
  xo.num_threads = threads;
  xo.flags |= TFLITE_XNNPACK_DELEGATE_FLAG_QS8 | TFLITE_XNNPACK_DELEGATE_FLAG_QU8;
  TfLiteDelegate *xd = TfLiteXNNPackDelegateCreate(&xo);
  if (in->ModifyGraphWithDelegate(xd) != kTfLiteOk || in->AllocateTensors() != kTfLiteOk) {
    log.printf("layer_prof FAIL: XNNPACK setup\n");
    return 1;
  }
  std::mt19937 rng(1);
  for (int id : in->inputs()) {
    TfLiteTensor *t = in->tensor(id);
    for (size_t i = 0; i < t->bytes; ++i) t->data.raw[i] = (char)(rng() & 0xff);
  }
  for (int i = 0; i < 5; ++i) in->Invoke();
  prof.ops.clear();
  std::vector<double> whole;
  for (int r = 0; r < runs; ++r) {
    prof.reset_open();
    const auto t0 = std::chrono::steady_clock::now();
    in->Invoke();
    whole.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::vector<std::pair<std::string, double>> cpu_ops;
  for (const auto &kv : prof.ops) cpu_ops.push_back({kv.second.name, median(kv.second.us)});
  std::vector<std::pair<std::string, double>> cpu_compute;
  for (const auto &o : cpu_ops)
    if (o.first.rfind("Convolution", 0) == 0 || o.first.rfind("Add", 0) == 0 || o.first.rfind("Fully", 0) == 0) cpu_compute.push_back(o);
  const bool paired = cpu_compute.size() == comp.layers.size();
  log.printf("CPU: TFLite XNNPACK QS8 %d threads with per-operator profiling, median of %d runs: %zu operators (%zu conv/add), whole model %.3f ms\n", threads, runs, cpu_ops.size(),
             cpu_compute.size(), median(whole));
  log.printf("NPU: each layer run as its own program (no overlap between layers), median of %d runs, time = cycles / 100 MHz\n", runs);
  log.printf("%-3s %-34s %11s %10s %9s %7s %8s %10s %8s\n", "#", "layer", "MAC", "NPU_cyc", "NPU_us", "util%", "MACbusy%", "CPU_us", "CPU/NPU");
  double sum_cyc = 0, sum_cpu = 0;
  uint64_t sum_mac = 0;
  for (size_t i = 0; i < layer_of_prog.size(); ++i) {
    const int li = layer_of_prog[i];
    const LayerInfo &L = comp.layers[li];
    const double c = median(cyc[i]);
    const double us = c / 100.0;
    const double cpu_us = paired ? cpu_compute[li].second : 0;
    sum_cyc += c;
    sum_cpu += cpu_us;
    sum_mac += L.macs;
    log.printf("%-3zu %-34s %11llu %10.0f %9.1f %7.1f %8.1f %10.1f %8.2f\n", i, L.name.substr(0, 34).c_str(), (unsigned long long)L.macs, c, us,
               c > 0 ? 100.0 * L.macs / (c * 256.0) : 0.0, c > 0 ? 100.0 * median(macb[i]) / c : 0.0, cpu_us, paired && us > 0 ? cpu_us / us : 0.0);
  }
  log.printf("sum NPU layers: %.0f cycles = %.3f ms, MAC %llu, util %.1f%% of 256 MAC/cycle; sum CPU conv/add operators %.3f ms%s\n", sum_cyc, sum_cyc / 1e5,
             (unsigned long long)sum_mac, 100.0 * sum_mac / (sum_cyc * 256.0), sum_cpu / 1e3, paired ? "" : " (CPU operators could not be paired 1:1 with NPU layers)");
  log.printf("CPU operators not paired with NPU layers:\n");
  for (const auto &o : cpu_ops)
    if (!(o.first.rfind("Convolution", 0) == 0 || o.first.rfind("Add", 0) == 0 || o.first.rfind("Fully", 0) == 0) || !paired)
      log.printf("   %-50s %10.1f us\n", o.first.substr(0, 50).c_str(), o.second);
  in.reset();
  TfLiteXNNPackDelegateDelete(xd);
  log.printf("layer_prof %s PASS\n", model.name.c_str());
  return 0;
}
