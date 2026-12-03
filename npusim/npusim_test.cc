#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "compiler.h"
#include "golden.h"
#include "npusim.h"
#include "runner.h"

using namespace npu;
using namespace npu_isa;

static Instr dma(bool store, uint32_t ddr, int mem, int bank, int chan, uint32_t bytes) {
  Instr i;
  set_COMMON_OPC(i, store ? OPC_DMA_ST : OPC_DMA_LD);
  set_DMA_DDR_ADDR(i, ddr);
  set_DMA_SRAM_OFF(i, 0);
  set_DMA_LINE_BYTES(i, bytes);
  set_DMA_LINES(i, 1);
  set_DMA_PLANES(i, 1);
  set_DMA_MEM(i, mem);
  set_DMA_BANK(i, bank);
  set_DMA_CHAN(i, chan);
  return i;
}

static Instr pool(int a_bank, int o_bank, int acc_bank, bool fin) {
  Instr i;
  set_COMMON_OPC(i, OPC_POOLMAX);
  set_COMMON_FLAGS(i, FLAG_ACC_CLEAR | (fin ? FLAG_FINALIZE : 0));
  set_CONV_IN_W(i, 4);
  set_CONV_IN_H(i, 4);
  set_CONV_CIN_BLK(i, 1);
  set_CONV_KH(i, 1);
  set_CONV_KW(i, 1);
  set_CONV_STRIDE_Y(i, 1);
  set_CONV_STRIDE_X(i, 1);
  set_CONV_DIL_Y(i, 1);
  set_CONV_DIL_X(i, 1);
  set_CONV_OUT_W(i, 4);
  set_CONV_OUT_H(i, 4);
  set_CONV_ACT_MIN(i, -128);
  set_CONV_ACT_MAX(i, 127);
  set_CONV_A_BANK(i, a_bank);
  set_CONV_O_BANK(i, o_bank);
  set_CONV_ACC_BANK(i, acc_bank);
  set_CONV_A_CB_STRIDE(i, 256);
  return i;
}

static Instr wait_mask(uint32_t m) {
  Instr i;
  set_COMMON_OPC(i, OPC_WAIT);
  set_WAIT_MASK(i, m);
  return i;
}

static Instr halt() {
  Instr i;
  set_COMMON_OPC(i, OPC_HALT);
  return i;
}

static SimResult run_prog(const std::vector<Instr> &prog) {
  Ddr ddr;
  ddr.bytes.assign(1 << 20, 0);
  std::memcpy(ddr.bytes.data() + 0x80000, prog.data(), prog.size() * INSTR_BYTES);
  NpuSim sim(ddr);
  return sim.run(ddr.base + 0x80000, (uint32_t)prog.size());
}

static int hazard_tests() {
  const uint32_t b = 0x30000000u;
  struct Case {
    const char *name;
    std::vector<Instr> prog;
    uint32_t expect;
  };
  const std::vector<Case> cases = {
      {"legal load-wait-compute-store", {dma(false, b, MEM_A, 0, 0, 256), wait_mask(1), pool(0, 0, 0, true), wait_mask(WAIT_PPU), dma(true, b + 4096, MEM_O, 0, 5, 256), halt()}, ERR_NONE},
      {"compute reads A bank with pending load", {dma(false, b, MEM_A, 0, 0, 256), pool(0, 0, 0, true), halt()}, ERR_HAZARD},
      {"store O bank while PPU writes it", {dma(false, b, MEM_A, 0, 0, 256), wait_mask(1), pool(0, 0, 0, true), dma(true, b + 4096, MEM_O, 0, 5, 256), halt()}, ERR_HAZARD},
      {"compute overwrites ACC bank drained by PPU", {dma(false, b, MEM_A, 0, 0, 256), wait_mask(1), pool(0, 0, 0, true), pool(0, 1, 0, false), halt()}, ERR_HAZARD},
      {"finalize into O bank with pending store", {dma(false, b, MEM_A, 0, 0, 256), wait_mask(1), pool(0, 0, 0, true), wait_mask(WAIT_PPU), dma(true, b + 4096, MEM_O, 0, 5, 256), pool(0, 0, 1, true), halt()}, ERR_HAZARD},
      {"load DDR written by pending store", {dma(false, b, MEM_A, 0, 0, 256), wait_mask(1), pool(0, 0, 0, true), wait_mask(WAIT_PPU), dma(true, b + 4096, MEM_O, 0, 5, 256), dma(false, b + 4096, MEM_A, 1, 1, 256), halt()}, ERR_HAZARD},
      {"load LUT while PPU uses it", {dma(false, b, MEM_A, 0, 0, 256), wait_mask(1), [] { Instr i = pool(0, 0, 0, true); set_COMMON_FLAGS(i, FLAG_ACC_CLEAR | FLAG_FINALIZE | FLAG_USE_LUT); return i; }(), dma(false, b, MEM_LUT, 0, 4, 256), halt()}, ERR_HAZARD},
      {"next finalize completes previous PPU job", {dma(false, b, MEM_A, 0, 0, 256), wait_mask(1), pool(0, 0, 0, true), pool(0, 1, 1, true), dma(true, b + 4096, MEM_O, 0, 5, 256), halt()}, ERR_NONE},
      {"missing halt", {wait_mask(0)}, ERR_BAD_PARAM},
      {"bad opcode", {[] { Instr i; set_COMMON_OPC(i, 0x7f); return i; }()}, ERR_BAD_OPCODE},
  };
  int fails = 0;
  for (const auto &c : cases) {
    const SimResult r = run_prog(c.prog);
    const uint32_t got = r.ok ? ERR_NONE : r.err;
    const bool pass = got == c.expect;
    fails += !pass;
    std::printf("hazard-check %-45s expect %u got %u %s%s%s\n", c.name, c.expect, got, pass ? "PASS" : "FAIL", r.message.empty() ? "" : " : ", r.message.c_str());
  }
  return fails;
}

static int model_test(const std::string &path, int seeds) {
  const Model model = load_model(path);
  const auto t0 = std::chrono::steady_clock::now();
  const Compiled comp = compile_model(model);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  uint32_t instrs = 0;
  int npu_steps = 0, cpu_steps = 0;
  for (const auto &s : comp.steps) {
    instrs += s.instr_count;
    (s.npu ? npu_steps : cpu_steps)++;
  }
  std::printf("compile %s: %.1f ms, %zu NPU layers, %d NPU segments, %d CPU ops, %u instructions, consts %u B, arena %u B, program %u B\n", model.name.c_str(), ms, comp.layers.size(), npu_steps, cpu_steps,
              instrs, comp.const_bytes, comp.arena_bytes, comp.program_bytes);
  int fails = 0;
  for (int seed = 0; seed < seeds; ++seed) {
    std::vector<std::vector<int8_t>> inputs;
    for (int t : model.inputs) inputs.push_back(make_test_input(model.tensors[t].elements(), seed));
    const auto gold = golden::run_model(model, inputs);
    SimBackend sim;
    Ddr ddr;
    const RunResult rr = run_compiled(model, comp, sim, inputs, ddr);
    if (!rr.ok) {
      std::printf("FAIL %s seed %d: %s\n", model.name.c_str(), seed, rr.error.c_str());
      ++fails;
      continue;
    }
    int bad_layers = 0;
    for (const auto &L : comp.layers) {
      if (rr.values[L.out_tensor] != gold[L.out_tensor]) {
        size_t diff = 0;
        for (size_t i = 0; i < gold[L.out_tensor].size(); ++i) diff += rr.values[L.out_tensor][i] != gold[L.out_tensor][i];
        if (bad_layers < 5) std::printf("  layer %s (op %d) mismatch: %zu of %zu bytes\n", L.name.c_str(), L.ops[0], diff, gold[L.out_tensor].size());
        ++bad_layers;
      }
    }
    int bad_outputs = 0;
    for (int t : model.outputs) bad_outputs += rr.values[t] != gold[t];
    std::printf("npusim %s seed %d: %zu layers, %d layer mismatches, %d output mismatches; npusim %llu instr, %llu MAC-cycles, %.1f M useful MAC, %.2f MB read, %.2f MB written\n", model.name.c_str(), seed,
                comp.layers.size(), bad_layers, bad_outputs, (unsigned long long)sim.stats.instructions, (unsigned long long)sim.stats.mac_cycles, sim.stats.useful_macs / 1e6, sim.stats.dma_rd_bytes / 1e6,
                sim.stats.dma_wr_bytes / 1e6);
    fails += bad_layers + bad_outputs;
  }
  return fails;
}

int main(int argc, char **argv) {
  int fails = hazard_tests();
  const int seeds = argc > 1 ? std::atoi(argv[1]) : 2;
  for (int i = 2; i < argc; ++i) fails += model_test(argv[i], seeds);
  std::printf("npusim %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
