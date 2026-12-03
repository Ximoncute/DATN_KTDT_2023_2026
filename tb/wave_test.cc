#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "Vnpu_top.h"
#include "compiler.h"
#include "golden.h"
#include "rtl_backend.h"
#include "runner.h"
#include "verilated.h"
#include "verilated_fst_c.h"

using namespace npu;

static void write_hex(const std::string &path, const uint8_t *p, size_t bytes) {
  std::ofstream o(path);
  char line[40];
  for (size_t off = 0; off < bytes; off += 16) {
    char *q = line;
    for (int b = 15; b >= 0; --b) q += std::snprintf(q, 3, "%02x", off + b < bytes ? p[off + b] : 0);
    o << line << "\n";
  }
}

struct WaveBackend : Backend {
  RtlBackend &rtl;
  SimBackend sim;
  int call = 0, target = 0;
  bool *active = nullptr;
  std::string dump_dir;
  uint32_t out_addr = 0, out_bytes = 0;
  explicit WaveBackend(RtlBackend &r) : rtl(r) {}
  bool run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) override {
    if (call++ != target) return sim.run_program(ddr, prog_addr, count, err);
    write_hex(dump_dir + "/mem.hex", ddr.data(), ddr.size());
    Ddr ref = ddr;
    if (!sim.run_program(ref, prog_addr, count, err)) return false;
    *active = true;
    const bool ok = rtl.run_program(ddr, prog_addr, count, err);
    *active = false;
    if (!ok) return false;
    write_hex(dump_dir + "/expect.hex", ref.at(out_addr, out_bytes), out_bytes);
    std::ofstream pf(dump_dir + "/params.txt");
    pf << std::hex << "base " << ddr.base << "\nwords " << std::dec << (ddr.size() + 15) / 16 << std::hex << "\nprog " << prog_addr << "\ncount " << count << "\nout " << out_addr
       << "\nout_bytes " << out_bytes << "\n";
    std::ofstream vf(dump_dir + "/tb_params.svh");
    vf << std::hex << "localparam logic [31:0] P_BASE = 32'h" << ddr.base << ";\nlocalparam int P_WORDS = " << std::dec << (ddr.size() + 15) / 16 << ";\nlocalparam logic [31:0] P_PROG = 32'h"
       << std::hex << prog_addr << ";\nlocalparam logic [31:0] P_COUNT = 32'h" << count << ";\nlocalparam logic [31:0] P_OUT = 32'h" << out_addr << ";\nlocalparam int P_OUT_BYTES = "
       << std::dec << out_bytes << ";\n";
    size_t diff = 0;
    const uint8_t *a = ref.at(out_addr, out_bytes), *b = ddr.at(out_addr, out_bytes);
    for (uint32_t i = 0; a && b && i < out_bytes; ++i) diff += a[i] != b[i];
    std::printf("traced program %d: %u instructions at 0x%08x, RTL vs npusim output bytes differ %zu of %u\n", target, count, prog_addr, diff, out_bytes);
    return true;
  }
};

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: wave_test <model.tflite> <out.fst> <dump dir> [layer index]\n");
    return 2;
  }
  const Model model = load_model(argv[1]);
  CompileOptions co;
  co.layer_per_step = true;
  const Compiled comp = compile_model(model, co);
  const int li = argc > 4 ? std::atoi(argv[4]) : 0;
  if (li < 0 || li >= (int)comp.layers.size()) {
    std::fprintf(stderr, "layer %d out of range (%zu layers)\n", li, comp.layers.size());
    return 2;
  }
  const LayerInfo &L = comp.layers[li];
  int npu_index = 0;
  for (const auto &s : comp.steps) {
    if (!s.npu) continue;
    bool hit = false;
    for (int x : s.layers) hit = hit || x == li;
    if (hit) break;
    ++npu_index;
  }
  const Placement &P = comp.place[L.out_tensor];
  std::printf("layer %d %s: op %s, output %dx%dx%d, %llu MAC, %u instructions\n", li, L.name.c_str(), op_kind_name(model.ops[L.ops[0]].kind), P.h, P.w, P.c,
              (unsigned long long)L.macs, L.instr_count);
  std::vector<std::vector<int8_t>> inputs;
  for (int t : model.inputs) inputs.push_back(make_test_input(model.tensors[t].elements(), 0));
  const auto gold = golden::run_model(model, inputs);
  DdrTiming timing;
  timing.trace = true;
  RtlBackend rtl(timing);
  VerilatedFstC fst;
  rtl.model()->trace(&fst, 99);
  fst.open(argv[2]);
  bool active = false;
  rtl.on_eval = [&](uint64_t ts) {
    if (active) fst.dump(ts * 5000);
  };
  WaveBackend wb(rtl);
  wb.target = npu_index;
  wb.active = &active;
  wb.dump_dir = argv[3];
  wb.out_addr = P.addr;
  wb.out_bytes = P.bytes();
  Ddr ddr;
  const RunResult rr = run_compiled(model, comp, wb, inputs, ddr);
  fst.close();
  if (!rr.ok) {
    std::printf("wave_test FAIL: %s\n", rr.error.c_str());
    return 1;
  }
  const bool layer_ok = rr.values[L.out_tensor] == gold[L.out_tensor];
  int bad_out = 0;
  for (int t : model.outputs) bad_out += rr.values[t] != gold[t];
  std::printf("RTL cycles for traced layer %llu (%.3f ms at 100 MHz); traced layer output %s golden byte for byte; model outputs mismatching golden: %d\n",
              (unsigned long long)rtl.stats.cycles, rtl.stats.cycles / 1e5, layer_ok ? "equals" : "DIFFERS FROM", bad_out);
  std::printf("wave_test %s\n", layer_ok && !bad_out ? "PASS" : "FAIL");
  return layer_ok && !bad_out ? 0 : 1;
}
