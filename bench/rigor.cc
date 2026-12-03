#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "bench_util.h"
#include "compiler.h"
#include "npu_board.h"
#include "npu_delegate.h"
#include "tee_log.h"

using namespace npu;

struct Stat {
  double med, mn, mx, mean, sd, p95;
  size_t n;
};

static Stat stat_of(std::vector<double> v) {
  Stat s{};
  s.n = v.size();
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.med = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
  s.mn = v.front();
  s.mx = v.back();
  s.p95 = v[std::min(v.size() - 1, (size_t)std::ceil(v.size() * 0.95) - 1)];
  double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / v.size();
  double q = 0;
  for (double x : v) q += (x - s.mean) * (x - s.mean);
  s.sd = v.size() > 1 ? std::sqrt(q / (v.size() - 1)) : 0;
  return s;
}

static void put_stat(TeeLog &log, const char *what, const std::vector<double> &v) {
  const Stat s = stat_of(v);
  log.printf("  %-44s n %3zu  median %9.3f  min %9.3f  max %9.3f  mean %9.3f  std %7.3f  p95 %9.3f ms\n", what, s.n, s.med, s.mn, s.mx, s.mean, s.sd, s.p95);
}

static std::string loadavg() {
  std::ifstream f("/proc/loadavg");
  std::string l;
  std::getline(f, l);
  return l;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: rigor <model.tflite> <log> [runs] [threads]\n");
    return 2;
  }
  const std::string path = argv[1];
  TeeLog log(argv[2]);
  const int runs = argc > 3 ? std::atoi(argv[3]) : 100;
  const int threads = argc > 4 ? std::atoi(argv[4]) : 2;
  log.printf("rigor %s: clock std::chrono::steady_clock (libstdc++ on Linux: clock_gettime CLOCK_MONOTONIC), one process, %d timed runs per block, %d threads\n", path.c_str(),
             runs, threads);
  log.printf("loadavg at start: %s\n", loadavg().c_str());

  double t0 = now_ms();
  FlatModel fm;
  if (!fm.load(path)) {
    log.printf("rigor FAIL: cannot load %s\n", path.c_str());
    return 1;
  }
  const double t_load = now_ms() - t0;

  t0 = now_ms();
  auto cpu = make_interp(*fm.fb, CpuKind::Xnnpack, threads);
  const double t_cpu_build = now_ms() - t0;
  if (!cpu) {
    log.printf("rigor FAIL: XNNPACK interpreter\n");
    return 1;
  }
  put_inputs(*cpu->interp, random_inputs(*cpu->interp, 1));
  t0 = now_ms();
  cpu->interp->Invoke();
  const double t_cpu_first = now_ms() - t0;

  t0 = now_ms();
  const Model model = load_model(path);
  const Compiled comp = compile_model(model);
  const double t_compile = now_ms() - t0;
  std::string err;
  BoardNpu npu;
  t0 = now_ms();
  if (!npu.open(err)) {
    log.printf("rigor FAIL: %s\n", err.c_str());
    return 1;
  }
  const double t_open = now_ms() - t0;
  BoardBackend hw(npu);
  DelegateContext dc;
  t0 = now_ms();
  prepare_delegate_context(dc, model, comp, hw, npu.ddr());
  const double t_image = now_ms() - t0;
  TfLiteDelegate *d = create_npu_delegate(&dc);
  t0 = now_ms();
  auto nin = make_interp(*fm.fb, CpuKind::Builtin, threads, d);
  const double t_npu_build = now_ms() - t0;
  if (!nin) {
    log.printf("rigor FAIL: NPU delegate rejected (%s)\n", dc.error.c_str());
    return 1;
  }
  put_inputs(*nin->interp, random_inputs(*nin->interp, 1));
  t0 = now_ms();
  nin->interp->Invoke();
  const double t_npu_first = now_ms() - t0;

  auto ref = make_interp(*fm.fb, CpuKind::Reference, 1);
  put_inputs(*ref->interp, random_inputs(*ref->interp, 1));
  ref->interp->Invoke();
  const auto want = get_outputs(*ref->interp);

  log.printf("one-time cost (ms): read .tflite %.1f | CPU: build interpreter + XNNPACK delegate + allocate %.1f, first invoke %.1f | NPU: compile %.1f, open /dev/mem + check %.1f, "
             "write program/weights image to DDR %.1f, build interpreter + NPU delegate + allocate %.1f, first invoke %.1f\n",
             t_load, t_cpu_build, t_cpu_first, t_compile, t_open, t_image, t_npu_build, t_npu_first);
  log.printf("NPU: %d partitions, %d of %zu ops on NPU\n", dc.partitions, dc.delegated_ops, model.ops.size());

  for (int i = 0; i < 5; ++i) {
    cpu->interp->Invoke();
    nin->interp->Invoke();
  }
  std::vector<double> cpu_a, cpu_b, npu_full, npu_core, npu_sw, npu_wr, npu_rd, npu_rest;
  int bad_npu = 0, bad_cpu = 0;
  for (int i = 0; i < runs; ++i) {
    t0 = now_ms();
    cpu->interp->Invoke();
    cpu_a.push_back(now_ms() - t0);
    bad_cpu += get_outputs(*cpu->interp) != want;
  }
  log.printf("loadavg after CPU block 1: %s\n", loadavg().c_str());
  for (int i = 0; i < runs; ++i) {
    const uint64_t c0 = hw.stats.cycles;
    const double w0 = hw.stats.wall_ms;
    const DelegateStats s0 = dc.stats;
    t0 = now_ms();
    nin->interp->Invoke();
    const double full = now_ms() - t0;
    npu_full.push_back(full);
    npu_core.push_back((double)(hw.stats.cycles - c0) / 1e5);
    npu_sw.push_back(hw.stats.wall_ms - w0);
    npu_wr.push_back(dc.stats.write_ms - s0.write_ms);
    npu_rd.push_back(dc.stats.read_ms - s0.read_ms);
    npu_rest.push_back(full - (dc.stats.write_ms - s0.write_ms) - (dc.stats.run_ms - s0.run_ms) - (dc.stats.read_ms - s0.read_ms));
    bad_npu += get_outputs(*nin->interp) != want;
  }
  log.printf("loadavg after NPU block: %s\n", loadavg().c_str());
  for (int i = 0; i < runs; ++i) {
    t0 = now_ms();
    cpu->interp->Invoke();
    cpu_b.push_back(now_ms() - t0);
  }
  log.printf("loadavg after CPU block 2: %s\n", loadavg().c_str());

  log.printf("latency per inference, software clock unless stated:\n");
  put_stat(log, "(c) CPU XNNPACK QS8, block 1", cpu_a);
  put_stat(log, "(c) CPU XNNPACK QS8, block 2 (after NPU)", cpu_b);
  put_stat(log, "(b) NPU full: Invoke incl. ARM copies + CPU ops", npu_full);
  put_stat(log, "(a) NPU core: CYCLES counter / 100 MHz", npu_core);
  put_stat(log, "    NPU programs, software clock around run", npu_sw);
  put_stat(log, "    ARM writes inputs to uncached DDR", npu_wr);
  put_stat(log, "    ARM reads outputs from uncached DDR", npu_rd);
  put_stat(log, "    CPU ops (non-NPU) and framework overhead", npu_rest);
  const Stat sc = stat_of(npu_core), ss = stat_of(npu_sw), sf = stat_of(npu_full), sa = stat_of(cpu_a);
  log.printf("software clock vs NPU cycle counter (median): counter %.3f ms, software %.3f ms, difference %.3f ms (%.1f%%) = CSR start/poll overhead\n", sc.med, ss.med, ss.med - sc.med,
             sc.med > 0 ? 100.0 * (ss.med - sc.med) / sc.med : 0.0);
  log.printf("speed-up (median): CPU / NPU full %.2fx, CPU / NPU core %.2fx; throughput if run back to back: CPU %.2f img/s, NPU full %.2f img/s\n", sa.med / sf.med, sa.med / sc.med,
             1000.0 / sa.med, 1000.0 / sf.med);
  log.printf("outputs vs TFLite reference (1 thread): NPU path differs in %d of %d runs, XNNPACK differs in %d of %d runs\n", bad_npu, runs, bad_cpu, runs);
  nin.reset();
  delete_npu_delegate(d);
  log.printf("rigor %s PASS\n", path.c_str());
  return 0;
}
