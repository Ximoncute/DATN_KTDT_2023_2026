#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "compiler.h"
#include "golden.h"
#include "npu_diag.h"
#include "rtl_backend.h"
#include "runner.h"

using namespace npu;

static int diag_test(bool store) {
  const uint32_t base = 0x30000000u, prog = base + 0x400000u, data = base;
  const uint32_t total = 1u << 20;
  DiagProgram d = store ? make_write_bw(data, total) : make_read_bw(data, total);
  Ddr ddr;
  ddr.base = base;
  ddr.bytes.assign(0x500000u, 0xA5);
  for (uint32_t i = 0; i < total; ++i) ddr.bytes[i] = (uint8_t)(i * 13 + (i >> 9));
  if (!place_program(ddr, prog, d.prog)) return 1;
  Ddr ref = ddr;
  SimBackend sim;
  std::string err;
  if (!sim.run_program(ref, prog, (uint32_t)d.prog.size(), err)) {
    std::printf("FAIL diag %s npusim: %s\n", store ? "write" : "read", err.c_str());
    return 1;
  }
  RtlBackend rtl(DdrTiming{});
  if (!rtl.run_program(ddr, prog, (uint32_t)d.prog.size(), err)) {
    std::printf("FAIL diag %s rtl: %s\n", store ? "write" : "read", err.c_str());
    return 1;
  }
  const uint64_t moved = store ? rtl.stats.wr_bytes : rtl.stats.rd_bytes;
  int fails = moved != d.bytes;
  if (store) {
    for (uint32_t k = 1; k < total / kDiagWriteChunk; ++k)
      if (std::memcmp(&ddr.bytes[0], &ddr.bytes[k * kDiagWriteChunk], kDiagWriteChunk) != 0 && (k & 1) == 0) ++fails;
  } else if (ref.bytes != ddr.bytes) {
    ++fails;
  }
  std::printf("diag %s: %zu instr, %llu bytes, rtl cycles %llu, %.2f B/cycle, %s\n", store ? "write" : "read", d.prog.size(), (unsigned long long)moved,
              (unsigned long long)rtl.stats.cycles, (double)moved / (double)rtl.stats.cycles, fails ? "FAIL" : "ok");
  return fails;
}

static int resident_test(const std::string &path) {
  const Model model = load_model(path);
  const Compiled comp = compile_model(model);
  std::vector<uint8_t> device(comp.image.size() + 4096, 0);
  Ddr ddr;
  ddr.ext = device.data();
  ddr.ext_size = device.size();
  SimBackend sim;
  int fails = 0;
  for (int seed = 0; seed < 3; ++seed) {
    std::vector<std::vector<int8_t>> inputs;
    for (int t : model.inputs) inputs.push_back(make_test_input(model.tensors[t].elements(), seed));
    const auto gold = golden::run_model(model, inputs);
    RunOptions opt;
    opt.load_image = seed == 0;
    opt.read_all = seed == 0;
    const RunResult rr = run_compiled(model, comp, sim, inputs, ddr, opt);
    if (!rr.ok) {
      std::printf("FAIL resident %s seed %d: %s\n", model.name.c_str(), seed, rr.error.c_str());
      return 1;
    }
    int bad = 0;
    for (int t : model.outputs) bad += rr.values[t] != gold[t];
    std::printf("resident %s seed %d load %d read_all %d: %d output mismatches\n", model.name.c_str(), seed, (int)opt.load_image, (int)opt.read_all, bad);
    fails += bad;
  }
  return fails;
}

int main(int argc, char **argv) {
  int fails = diag_test(false) + diag_test(true);
  for (int i = 1; i < argc; ++i) fails += resident_test(argv[i]);
  std::printf("board-prep %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
