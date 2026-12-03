#include "runner.h"

#include <cstring>
#include <random>

namespace npu {

bool SimBackend::run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) {
  NpuSim sim(ddr);
  const SimResult r = sim.run(prog_addr, count);
  const SimStats &s = sim.stats();
  stats.instructions += s.instructions;
  stats.mac_cycles += s.mac_cycles;
  stats.ppu_cycles += s.ppu_cycles;
  stats.dma_rd_bytes += s.dma_rd_bytes;
  stats.dma_wr_bytes += s.dma_wr_bytes;
  stats.useful_macs += s.useful_macs;
  if (!r.ok) {
    err = "npusim error " + std::to_string(r.err) + " at pc " + std::to_string(r.pc) + ": " + r.message;
    return false;
  }
  return true;
}

std::vector<int8_t> make_test_input(size_t n, int seed) {
  std::vector<int8_t> v(n);
  if (seed == 0) {
    for (size_t i = 0; i < n; ++i) v[i] = (int8_t)((int)(i * 7 % 256) - 128);
    return v;
  }
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> d(-128, 127);
  for (auto &x : v) x = (int8_t)d(rng);
  return v;
}

void write_tensor_dense(Ddr &ddr, const Placement &p, const int8_t *dense) {
  const size_t plane = (size_t)p.h * p.w;
  const size_t step = std::min<size_t>(plane, 4096);
  std::vector<uint8_t> blk(step * 16);
  for (int cb = 0; cb < p.cb; ++cb)
    for (size_t px = 0; px < plane; px += step) {
      const size_t n = std::min(step, plane - px);
      pack_lanes(p, dense, cb, px, n, blk.data());
      ddr.write(p.addr + (uint32_t)(((size_t)cb * plane + px) * 16), blk.data(), n * 16);
    }
}

bool write_tensor_narrow(Ddr &ddr, const Placement &p, const int8_t *dense) {
  if (p.cb != 1 || p.c > 4) return false;
  const size_t plane = (size_t)p.h * p.w;
  uint8_t *dst = ddr.at(p.addr, p.bytes());
  if (!dst) return false;
  const uint32_t fill = (uint32_t)(uint8_t)p.zero_point * 0x01010101u;
  volatile uint32_t *d = reinterpret_cast<volatile uint32_t *>(dst);
  for (size_t i = 0; i < plane; ++i) {
    uint32_t v = fill;
    std::memcpy(&v, dense + i * p.c, p.c);
    d[i * 4] = v;
  }
  return true;
}

void read_tensor_dense(const Ddr &ddr, const Placement &p, int8_t *dense) {
  const size_t plane = (size_t)p.h * p.w;
  const size_t step = std::min<size_t>(plane, 4096);
  std::vector<uint8_t> blk(step * 16);
  for (int cb = 0; cb < p.cb; ++cb)
    for (size_t px = 0; px < plane; px += step) {
      const size_t n = std::min(step, plane - px);
      ddr.read(p.addr + (uint32_t)(((size_t)cb * plane + px) * 16), blk.data(), n * 16);
      unpack_lanes(p, blk.data(), cb, px, n, dense);
    }
}

static void write_tensor(Ddr &ddr, const Placement &p, const std::vector<int8_t> &dense) { write_tensor_dense(ddr, p, dense.data()); }

static std::vector<int8_t> read_tensor(const Ddr &ddr, const Placement &p) {
  std::vector<int8_t> dense((size_t)p.h * p.w * p.c);
  read_tensor_dense(ddr, p, dense.data());
  return dense;
}

RunResult run_compiled(const Model &model, const Compiled &comp, Backend &backend, const std::vector<std::vector<int8_t>> &inputs, Ddr &ddr, const RunOptions &opt) {
  RunResult res;
  ddr.base = comp.ddr_base;
  if (opt.load_image) ddr.load(comp.image);
  res.values.assign(model.tensors.size(), {});
  for (size_t i = 0; i < model.inputs.size(); ++i) {
    const int t = model.inputs[i];
    res.values[t] = inputs.at(i);
    if (comp.npu_tensor[t]) write_tensor(ddr, comp.place[t], inputs[i]);
  }
  for (const auto &step : comp.steps) {
    if (step.npu) {
      std::string err;
      if (!backend.run_program(ddr, step.prog_addr, step.instr_count, err)) {
        res.error = err;
        return res;
      }
      for (int li : step.layers) {
        if (!opt.read_all) break;
        const int t = comp.layers[li].out_tensor;
        res.values[t] = read_tensor(ddr, comp.place[t]);
      }
      continue;
    }
    const auto &op = model.ops[step.op];
    for (int t : op.inputs)
      if (t >= 0 && comp.npu_tensor[t]) res.values[t] = read_tensor(ddr, comp.place[t]);
    const golden::OpPlan plan = golden::prepare_op(model, step.op);
    golden::run_op(model, plan, res.values);
    const int out = op.outputs[0];
    if (comp.npu_tensor[out]) write_tensor(ddr, comp.place[out], res.values[out]);
  }
  std::vector<bool> is_input(model.tensors.size(), false);
  for (int t : model.inputs) is_input[t] = true;
  std::vector<bool> is_output(model.tensors.size(), false);
  for (int t : model.outputs) is_output[t] = true;
  for (size_t t = 0; t < model.tensors.size(); ++t)
    if (comp.npu_tensor[t] && !is_input[t] && (opt.read_all || is_output[t])) res.values[t] = read_tensor(ddr, comp.place[t]);
  res.ok = true;
  return res;
}

}
