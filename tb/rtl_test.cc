#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "compiler.h"
#include "golden.h"
#include "rtl_backend.h"
#include "runner.h"

using namespace npu;

static int run_model(const std::string &path, int seed, const DdrTiming &timing, const char *timing_name) {
  const Model model = load_model(path);
  const Compiled comp = compile_model(model);
  std::vector<std::vector<int8_t>> inputs;
  for (int t : model.inputs) inputs.push_back(make_test_input(model.tensors[t].elements(), seed));
  const auto gold = golden::run_model(model, inputs);
  RtlBackend rtl(timing);
  CheckedBackend checked(rtl);
  Ddr ddr;
  const auto t0 = std::chrono::steady_clock::now();
  const RunResult rr = run_compiled(model, comp, checked, inputs, ddr);
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!rr.ok) {
    std::printf("FAIL rtl %s seed %d timing %s: %s\n", model.name.c_str(), seed, timing_name, rr.error.c_str());
    if (checked.mismatched_programs) {
      for (const auto &L : comp.layers) {
        const Placement &p = comp.place[L.out_tensor];
        const uint8_t *a = checked.last_ref.at(p.addr, p.bytes());
        const uint8_t *b = checked.last_rtl.at(p.addr, p.bytes());
        size_t diff = 0;
        for (uint32_t i = 0; a && b && i < p.bytes(); ++i) diff += a[i] != b[i];
        if (diff) std::printf("  layer %s (op %d) %ux%ux%u: %zu bytes differ\n", L.name.c_str(), L.ops[0], p.h, p.w, p.c, diff);
        static int shown = 0;
        for (uint32_t i = 0; diff && a && b && i < p.bytes() && shown < 24; ++i)
          if (a[i] != b[i]) {
            ++shown;
            const uint32_t plane = p.h * p.w * 16, cb = i / plane, r = i % plane;
            std::printf("    cb %u y %u x %u c %u: npusim %d rtl %d\n", cb, r / 16 / p.w, r / 16 % p.w, r % 16, (int8_t)a[i], (int8_t)b[i]);
          }
      }
    }
    return 1;
  }
  int bad_layers = 0;
  for (const auto &L : comp.layers)
    if (rr.values[L.out_tensor] != gold[L.out_tensor]) {
      if (bad_layers < 5) std::printf("  layer %s mismatch vs golden\n", L.name.c_str());
      ++bad_layers;
    }
  int bad_outputs = 0;
  for (int t : model.outputs) bad_outputs += rr.values[t] != gold[t];
  const RtlStats &s = rtl.stats;
  const SimStats &n = checked.sim.stats;
  std::printf("rtl %s seed %d timing %s: %zu layers, RTL==npusim on %llu programs, %d layer / %d output mismatches vs golden\n", model.name.c_str(), seed, timing_name,
              comp.layers.size(), (unsigned long long)s.programs, bad_layers, bad_outputs);
  std::printf("   cycles %llu (%.2f ms @100MHz, %.2f ms @125MHz), MAC busy %llu (%.1f%%), npusim MAC-cycles %llu, PPU busy %llu, stall DMA %llu, stall PPU %llu, DMA rd %.2f MB wr %.2f MB, sim %.1f s\n",
              (unsigned long long)s.cycles, s.cycles / 1e5, s.cycles / 1.25e5, (unsigned long long)s.mac_busy, 100.0 * s.mac_busy / (double)(s.cycles ? s.cycles : 1),
              (unsigned long long)n.mac_cycles, (unsigned long long)s.ppu_busy, (unsigned long long)s.stall_dma, (unsigned long long)s.stall_ppu, s.rd_bytes / 1e6,
              s.wr_bytes / 1e6, wall);
  return bad_layers + bad_outputs;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: rtl_test <nominal|slow|stress> <model.tflite>...\n");
    return 2;
  }
  const std::string mode = argv[1];
  DdrTiming timing;
  if (mode == "slow") {
    timing.read_beat_period = 2;
    timing.write_beat_period = 2;
    timing.read_latency = 40;
  } else if (mode == "stress") {
    timing.stall_percent = 30;
    timing.read_latency = 7;
    timing.max_reads = 3;
    timing.read_beat_period = 3;
    timing.write_beat_period = 2;
    timing.seed = 12345;
  } else if (mode != "nominal") {
    std::fprintf(stderr, "unknown timing mode %s\n", mode.c_str());
    return 2;
  }
  int fails = 0;
  for (int i = 2; i < argc; ++i) fails += run_model(argv[i], 0, timing, mode.c_str());
  std::printf("rtl %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
