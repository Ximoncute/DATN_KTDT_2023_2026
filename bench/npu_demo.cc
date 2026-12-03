#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "bench_util.h"
#include "compiler.h"
#include "npu_delegate.h"
#include "tee_log.h"

using namespace npu;

struct Row {
  std::string name;
  double cpu_ms = 0, npu_ms = 0, npu_core_ms = 0;
  double cpu_ips = 0, npu_ips = 0;
  double gmac = 0;
  size_t diff_ref = 0, diff_xnn = 0, xnn_vs_ref = 0;
  int unstable = 0;
  bool ok = false;
};

static std::string short_name(const std::string &n) {
  if (n.find("mobilenet") != std::string::npos) return "MobileNetV2";
  if (n.find("yolo") != std::string::npos) return "YOLOv3-tiny";
  if (n.find("person") != std::string::npos) return "person_detect";
  return n.substr(0, 14);
}

static double time_runs(tflite::Interpreter &in, int warmup, int runs, std::vector<double> *all = nullptr) {
  std::vector<double> t;
  for (int i = 0; i < warmup + runs; ++i) {
    const double t0 = now_ms();
    in.Invoke();
    if (i >= warmup) t.push_back(now_ms() - t0);
  }
  if (all) *all = t;
  return median_of(t);
}

static Row run_one(const std::string &path, TeeLog &log, BoardNpu &npu, BoardBackend &hw, int runs, int warmup, int batch) {
  Row r;
  FlatModel fm;
  if (!fm.load(path)) {
    log.printf("cannot load %s\n", path.c_str());
    return r;
  }
  const Model model = load_model(path);
  r.name = short_name(model.name);
  const Compiled comp = compile_model(model);
  for (const auto &L : comp.layers) r.gmac += (double)L.macs;
  r.gmac /= 1e9;
  log.printf("\n=== %s: %.3f GMAC per image, %zu NPU layers, NPU image %.1f MB\n", r.name.c_str(), r.gmac, comp.layers.size(), comp.image.size() / 1048576.0);

  auto ref = make_interp(*fm.fb, CpuKind::Reference, 1);
  const auto inputs = random_inputs(*ref->interp, 1);
  put_inputs(*ref->interp, inputs);
  ref->interp->Invoke();
  const auto want = get_outputs(*ref->interp);
  ref.reset();

  auto cpu = make_interp(*fm.fb, CpuKind::Xnnpack, 2);
  if (!cpu) {
    log.printf("XNNPACK setup failed\n");
    return r;
  }
  put_inputs(*cpu->interp, inputs);
  r.cpu_ms = time_runs(*cpu->interp, warmup, runs);
  const auto out_x = get_outputs(*cpu->interp);
  r.xnn_vs_ref = count_diff(out_x, want);
  cpu.reset();
  log.printf("CPU  XNNPACK 2 threads : median %.3f ms of %d runs (first %d dropped)\n", r.cpu_ms, runs, warmup);

  DelegateContext dc;
  prepare_delegate_context(dc, model, comp, hw, npu.ddr());
  TfLiteDelegate *d = create_npu_delegate(&dc);
  auto np = make_interp(*fm.fb, CpuKind::Builtin, 2, d);
  if (!np) {
    log.printf("NPU delegate setup failed: %s\n", dc.error.c_str());
    delete_npu_delegate(d);
    return r;
  }
  put_inputs(*np->interp, inputs);
  const uint64_t c0 = hw.stats.cycles;
  dc.stats = DelegateStats();
  std::vector<double> t;
  for (int i = 0; i < warmup + runs; ++i) {
    const double t0 = now_ms();
    np->interp->Invoke();
    if (i >= warmup) t.push_back(now_ms() - t0);
    r.unstable += count_diff(get_outputs(*np->interp), want) != 0;
  }
  r.npu_ms = median_of(t);
  r.npu_core_ms = (double)(hw.stats.cycles - c0) / (warmup + runs) / 1e5;
  const auto out_n = get_outputs(*np->interp);
  r.diff_ref = count_diff(out_n, want);
  r.diff_xnn = count_diff(out_n, out_x);
  const double n = warmup + runs;
  log.printf("NPU  delegate          : median %.3f ms (write in %.2f, NPU %.2f, read out %.2f ms), NPU core %.3f ms\n", r.npu_ms, dc.stats.write_ms / n, dc.stats.run_ms / n,
             dc.stats.read_ms / n, r.npu_core_ms);
  log.printf("bytes: NPU vs CPU reference differ %zu, NPU vs XNNPACK differ %zu, XNNPACK vs reference differ %zu, NPU runs not matching reference %d of %d\n", r.diff_ref,
             r.diff_xnn, r.xnn_vs_ref, r.unstable, warmup + runs);
  np.reset();
  delete_npu_delegate(d);

  {
    std::vector<std::unique_ptr<CpuInterp>> pool;
    for (int w = 0; w < 2; ++w) {
      pool.push_back(make_interp(*fm.fb, CpuKind::Xnnpack, 1));
      put_inputs(*pool.back()->interp, inputs);
      pool.back()->interp->Invoke();
    }
    const double t0 = now_ms();
    std::vector<std::thread> th;
    for (int w = 0; w < 2; ++w)
      th.emplace_back([&, w] {
        for (int i = w; i < batch; i += 2) pool[w]->interp->Invoke();
      });
    for (auto &x : th) x.join();
    r.cpu_ips = 1000.0 * batch / (now_ms() - t0);
  }
  {
    const uint32_t span = (uint32_t)(((comp.image.size() + 4096) | 0xFFFFF) + 1);
    CompileOptions o2;
    o2.ddr_base = comp.ddr_base + span;
    const Compiled comp2 = compile_model(model, o2);
    Ddr v1 = make_view(npu.ddr(), comp.ddr_base, span);
    Ddr v2 = make_view(npu.ddr(), o2.ddr_base, span);
    std::mutex mu;
    LockedBackend lb(hw, mu);
    DelegateContext dc1, dc2;
    prepare_delegate_context(dc1, model, comp, lb, v1);
    prepare_delegate_context(dc2, model, comp2, lb, v2);
    TfLiteDelegate *d1 = create_npu_delegate(&dc1);
    TfLiteDelegate *d2 = create_npu_delegate(&dc2);
    {
      auto f1 = make_interp(*fm.fb, CpuKind::Builtin, 1, d1);
      auto f2 = make_interp(*fm.fb, CpuKind::Builtin, 1, d2);
      put_inputs(*f1->interp, inputs);
      put_inputs(*f2->interp, inputs);
      f1->interp->Invoke();
      f2->interp->Invoke();
      int bad = 0;
      const double t0 = now_ms();
      std::thread a([&] {
        for (int i = 0; i < batch / 2; ++i) f1->interp->Invoke();
      });
      std::thread b([&] {
        for (int i = 0; i < batch - batch / 2; ++i) f2->interp->Invoke();
      });
      a.join();
      b.join();
      r.npu_ips = 1000.0 * batch / (now_ms() - t0);
      bad += count_diff(get_outputs(*f1->interp), want) != 0;
      bad += count_diff(get_outputs(*f2->interp), want) != 0;
      r.unstable += bad;
    }
    delete_npu_delegate(d1);
    delete_npu_delegate(d2);
  }
  log.printf("throughput batch %d: CPU (2 XNNPACK workers) %.2f img/s, NPU (2 pipelined contexts) %.2f img/s\n", batch, r.cpu_ips, r.npu_ips);
  r.ok = r.diff_ref == 0 && r.unstable == 0;
  return r;
}

int main(int argc, char **argv) {
  if (argc < 6) {
    std::fprintf(stderr, "usage: npu_demo <log> <runs> <warmup> <batch> <model.tflite>...\n");
    return 2;
  }
  TeeLog log(argv[1]);
  const int runs = std::atoi(argv[2]);
  const int warmup = std::atoi(argv[3]);
  const int batch = std::atoi(argv[4]);
  std::string err;
  BoardNpu npu;
  if (!npu.open(err)) {
    log.printf("npu_demo FAIL: %s\n", err.c_str());
    return 1;
  }
  BoardBackend hw(npu);
  log.printf("NPU INT8 256 MAC @ 100 MHz (FPGA) vs CPU Cortex-A9 x2 (TFLite 2.18.1 XNNPACK QS8). Same random input for CPU and NPU.\n");
  std::vector<Row> rows;
  std::vector<double> wall;
  for (int i = 5; i < argc; ++i) {
    const double t0 = now_ms();
    rows.push_back(run_one(argv[i], log, npu, hw, runs, warmup, batch));
    wall.push_back((now_ms() - t0) / 1e3);
    log.printf("wall time for %s on board: %.1f s\n", rows.back().name.c_str(), wall.back());
  }
  log.printf("\n%-14s %10s %10s %8s %9s %10s %10s %8s %9s %9s\n", "model", "CPU ms", "NPU ms", "speedup", "match", "CPU img/s", "NPU img/s", "thr x", "CPU GMAC/s", "NPU GMAC/s");
  log.printf("%-14s %10s %10s %8s %9s %10s %10s %8s %9s %9s\n", "", "(median)", "(median)", "", "(bytes)", "(b=16)", "(b=16)", "", "", "");
  bool all = true;
  for (const auto &r : rows) {
    log.printf("%-14s %10.2f %10.2f %7.2fx %9s %10.2f %10.2f %7.2fx %9.2f %9.2f\n", r.name.c_str(), r.cpu_ms, r.npu_ms, r.npu_ms > 0 ? r.cpu_ms / r.npu_ms : 0, r.ok ? "yes" : "NO",
               r.cpu_ips, r.npu_ips, r.cpu_ips > 0 ? r.npu_ips / r.cpu_ips : 0, r.cpu_ms > 0 ? r.gmac / (r.cpu_ms / 1e3) : 0, r.npu_ms > 0 ? r.gmac / (r.npu_ms / 1e3) : 0);
    all = all && r.ok;
  }
  log.printf("match = final output of the whole NPU pipeline (layers on NPU + pooling/softmax/reshape on CPU builtin kernels) identical byte for byte to TFLite CPU reference kernels on every run, for this input.\n");
  for (const auto &r : rows)
    if (r.xnn_vs_ref)
      log.printf("note %s: XNNPACK output itself differs from the CPU reference in %zu bytes (XNNPACK requantizes in float32; each op alone is within 1 LSB, differences add up over layers); NPU vs XNNPACK differ %zu bytes.\n",
                 r.name.c_str(), r.xnn_vs_ref, r.diff_xnn);
  if (!rows.empty()) {
    double lo = 1e9, hi = 0, tlo = 1e9, thi = 0;
    std::string nlo, nhi;
    for (const auto &r : rows) {
      const double s = r.npu_ms > 0 ? r.cpu_ms / r.npu_ms : 0, t = r.cpu_ips > 0 ? r.npu_ips / r.cpu_ips : 0;
      if (s < lo) {
        lo = s;
        nlo = r.name;
      }
      if (s > hi) {
        hi = s;
        nhi = r.name;
      }
      tlo = std::min(tlo, t);
      thi = std::max(thi, t);
    }
    if (rows.size() == 1)
      log.printf("KET LUAN: %s: NPU nhanh hon CPU %.2f lan ve do tre, %.2f lan ve thong luong; dau ra %s CPU reference tung byte.\n", nhi.c_str(), hi, thi,
                 all ? "khop" : "KHONG khop");
    else
      log.printf("KET LUAN: NPU nhanh hon CPU %.2f lan (%s) den %.2f lan (%s) ve do tre, %.2f-%.2f lan ve thong luong; dau ra %s CPU reference tung byte o ca %zu model.\n", lo,
                 nlo.c_str(), hi, nhi.c_str(), tlo, thi, all ? "khop" : "KHONG khop", rows.size());
  }
  log.printf("npu_demo %s\n", all ? "PASS" : "FAIL");
  return all ? 0 : 1;
}
