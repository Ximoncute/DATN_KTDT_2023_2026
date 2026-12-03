#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "compiler.h"
#include "golden.h"
#include "npu_board.h"
#include "runner.h"
#include "tee_log.h"

using namespace npu;

static double pct(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(v.size() * q))];
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: run_model <model.tflite> <log> [verify_seeds] [time_runs] [warmup] [mhz]\n");
    return 2;
  }
  const std::string path = argv[1];
  TeeLog log(argv[2]);
  const int seeds = argc > 3 ? std::atoi(argv[3]) : 2;
  const int runs = argc > 4 ? std::atoi(argv[4]) : 50;
  const int warmup = argc > 5 ? std::atoi(argv[5]) : 3;
  const double mhz = argc > 6 ? std::atof(argv[6]) : 100.0;

  double t0 = now_ms();
  const Model model = load_model(path);
  const Compiled comp = compile_model(model);
  int npu_steps = 0, cpu_steps = 0;
  for (const auto &s : comp.steps) (s.npu ? npu_steps : cpu_steps)++;
  log.printf("model %s: compile %.1f ms on board, %zu NPU layers, %d NPU segments, %d CPU ops, image %zu B (consts %u, arena %u, program %u)\n", model.name.c_str(),
             now_ms() - t0, comp.layers.size(), npu_steps, cpu_steps, comp.image.size(), comp.const_bytes, comp.arena_bytes, comp.program_bytes);
  if (comp.ddr_base != kNpuDdrBase || comp.image.size() > kNpuDdrBytes) {
    log.printf("run_model FAIL: image does not fit the reserved DDR window\n");
    return 1;
  }
  std::string err;
  BoardNpu npu;
  if (!npu.open(err)) {
    log.printf("run_model FAIL: %s\n", err.c_str());
    return 1;
  }

  std::vector<std::vector<int8_t>> in0;
  std::vector<std::vector<int8_t>> gold0;
  int fails = 0;
  for (int seed = 0; seed < std::max(1, seeds); ++seed) {
    std::vector<std::vector<int8_t>> inputs;
    for (int t : model.inputs) inputs.push_back(make_test_input(model.tensors[t].elements(), seed));
    t0 = now_ms();
    const auto gold = golden::run_model(model, inputs);
    const double gold_ms = now_ms() - t0;
    if (seed == 0) {
      in0 = inputs;
      gold0 = gold;
    }
    if (seeds <= 0) break;
    BoardBackend hw(npu);
    BoardCheckedBackend chk(hw);
    chk.image_bytes = (uint32_t)comp.image.size();
    t0 = now_ms();
    const RunResult rr = run_compiled(model, comp, chk, inputs, npu.ddr());
    const double run_ms = now_ms() - t0;
    if (!rr.ok) {
      log.printf("verify %s seed %d FAIL: %s (after %d programs)\n", model.name.c_str(), seed, rr.error.c_str(), chk.programs);
      ++fails;
      continue;
    }
    int bad_layers = 0, bad_outputs = 0;
    for (const auto &L : comp.layers)
      if (rr.values[L.out_tensor] != gold[L.out_tensor]) {
        if (bad_layers < 5) log.printf("  layer %s mismatch vs golden\n", L.name.c_str());
        ++bad_layers;
      }
    for (int t : model.outputs) bad_outputs += rr.values[t] != gold[t];
    const BoardStats &s = hw.stats;
    log.printf("verify %s seed %d: board==npusim on %d programs (full DDR image), %d layer / %d output mismatches vs golden; golden on CPU %.1f ms, checked run %.1f ms\n",
               model.name.c_str(), seed, chk.programs, bad_layers, bad_outputs, gold_ms, run_ms);
    log.printf("   cycles %llu, NPU wall %.3f ms (clock estimate %.1f MHz), MAC busy %.1f%%, stall DMA %llu, stall PPU %llu, DMA rd %.2f MB wr %.2f MB\n",
               (unsigned long long)s.cycles, s.wall_ms, s.cycles / (s.wall_ms * 1e3), 100.0 * s.mac_busy / (double)(s.cycles ? s.cycles : 1),
               (unsigned long long)s.stall_dma, (unsigned long long)s.stall_ppu, s.rd_bytes / 1e6, s.wr_bytes / 1e6);
    fails += bad_layers + bad_outputs;
  }
  if (fails) {
    log.printf("run_model %s FAIL (timing skipped)\n", model.name.c_str());
    return 1;
  }

  BoardBackend hw(npu);
  RunOptions first;
  first.read_all = false;
  RunResult rr = run_compiled(model, comp, hw, in0, npu.ddr(), first);
  if (!rr.ok) {
    log.printf("timing load FAIL: %s\n", rr.error.c_str());
    return 1;
  }
  RunOptions opt;
  opt.load_image = false;
  opt.read_all = false;
  for (int i = 0; i < warmup; ++i) run_compiled(model, comp, hw, in0, npu.ddr(), opt);
  std::vector<double> e2e, core, npu_wall;
  int out_bad = 0;
  for (int i = 0; i < runs; ++i) {
    const BoardStats before = hw.stats;
    t0 = now_ms();
    rr = run_compiled(model, comp, hw, in0, npu.ddr(), opt);
    const double t = now_ms() - t0;
    if (!rr.ok) {
      log.printf("timing run %d FAIL: %s\n", i, rr.error.c_str());
      return 1;
    }
    for (int tt : model.outputs) out_bad += rr.values[tt] != gold0[tt];
    e2e.push_back(t);
    core.push_back((hw.stats.cycles - before.cycles) / (mhz * 1e3));
    npu_wall.push_back(hw.stats.wall_ms - before.wall_ms);
  }
  if (runs > 0) {
    const double cyc = (double)hw.stats.cycles / (double)(1 + warmup + runs);
    log.printf("timing %s: %d runs (warmup %d), outputs vs golden: %d mismatches\n", model.name.c_str(), runs, warmup, out_bad);
    log.printf("   end-to-end ms: median %.3f p95 %.3f min %.3f  (%.2f images/s)\n", pct(e2e, 0.5), pct(e2e, 0.95), pct(e2e, 0.0), 1000.0 / pct(e2e, 0.5));
    log.printf("   NPU wall ms: median %.3f; core ms from cycles @%.1f MHz: median %.3f; cycles/inference %.0f; CPU side (e2e - NPU wall) median %.3f ms\n", pct(npu_wall, 0.5),
               mhz, pct(core, 0.5), cyc, pct(e2e, 0.5) - pct(npu_wall, 0.5));
  }
  log.printf("run_model %s %s\n", model.name.c_str(), out_bad ? "FAIL" : "PASS");
  return out_bad ? 1 : 0;
}
