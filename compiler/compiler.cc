#include "compiler.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>

namespace npu {

using namespace npu_isa;

static void require(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error("compiler: " + what);
}

static uint32_t align_up(uint32_t v, uint32_t a) { return (v + a - 1) / a * a; }

static int div_up(int a, int b) { return (a + b - 1) / b; }

void pack_lanes(const Placement &p, const int8_t *dense, int cb, size_t px0, size_t n, uint8_t *out) {
  const int c0 = cb * 16;
  const int lanes = std::max(0, std::min(16, p.c - c0));
  const int8_t *src = dense + px0 * p.c + c0;
  if (lanes == 16) {
    for (size_t i = 0; i < n; ++i) std::memcpy(out + i * 16, src + i * p.c, 16);
    return;
  }
  std::memset(out, (uint8_t)p.zero_point, n * 16);
  for (size_t i = 0; i < n; ++i) std::memcpy(out + i * 16, src + i * p.c, lanes);
}

void unpack_lanes(const Placement &p, const uint8_t *in, int cb, size_t px0, size_t n, int8_t *dense) {
  const int c0 = cb * 16;
  const int lanes = std::max(0, std::min(16, p.c - c0));
  int8_t *dst = dense + px0 * p.c + c0;
  for (size_t i = 0; i < n; ++i) std::memcpy(dst + i * p.c, in + i * 16, lanes);
}

void dense_to_blocked(const Placement &p, const int8_t *dense, uint8_t *blocked) {
  const size_t plane = (size_t)p.h * p.w;
  for (int cb = 0; cb < p.cb; ++cb) pack_lanes(p, dense, cb, 0, plane, blocked + (size_t)cb * plane * 16);
}

void blocked_to_dense(const Placement &p, const uint8_t *blocked, int8_t *dense) {
  const size_t plane = (size_t)p.h * p.w;
  for (int cb = 0; cb < p.cb; ++cb) unpack_lanes(p, blocked + (size_t)cb * plane * 16, cb, 0, plane, dense);
}

namespace {

struct DmaDesc {
  uint32_t ddr = 0;
  uint32_t sram = 0;
  uint32_t line = 0;
  uint32_t lines = 1;
  uint32_t ddr_stride = 0;
  uint32_t sram_stride = 0;
  uint32_t planes = 1;
  uint32_t ddr_pstride = 0;
  uint32_t sram_pstride = 0;
  int mem = 0;
};

struct ComputeStep {
  int a_job = -1;
  int w_job = -1;
  bool eltwise = false;
  bool finalize = false;
  Instr ins;
  DmaDesc store;
};

struct Layer {
  golden::OpPlan plan;
  int main_op = -1;
  int fused_op = -1;
  int in = -1;
  int in2 = -1;
  int out = -1;
  bool use_lut = false;
  std::array<int8_t, 256> lut{};
  uint32_t lut_addr = 0;
  uint32_t param_addr = 0;
  std::vector<uint32_t> w_addr;
  std::vector<uint32_t> w_bytes;
  std::vector<int> chunk_cb0;
  std::vector<int> chunk_cbn;
  uint32_t ident_param_addr = 0;
};

class Emitter {
 public:
  std::vector<Instr> prog;

  static int ld_chan(int mem, int bank) {
    if (mem == (int)MEM_A) return bank;
    if (mem == (int)MEM_W || mem == (int)MEM_P) return 2 + bank;
    return 4;
  }
  static int st_chan(int bank) { return 5 + bank; }

  void wait(uint32_t mask) {
    if (!mask) return;
    Instr i;
    set_COMMON_OPC(i, OPC_WAIT);
    set_WAIT_MASK(i, mask);
    prog.push_back(i);
    for (int c = 0; c < 8; ++c)
      if ((mask & WAIT_ALL) || ((mask >> c) & 1)) pending_[c].clear();
    if ((mask & WAIT_ALL) || (mask & WAIT_PPU)) ppu_active_ = false;
  }

  void need_bank(int mem, int bank) {
    const int c = ld_chan(mem, bank);
    if (!pending_[c].empty()) wait(1u << c);
  }

  void dma(const DmaDesc &d, int bank, bool store) {
    const uint32_t hi = d.ddr + (d.planes - 1) * d.ddr_pstride + (d.lines - 1) * d.ddr_stride + d.line;
    uint32_t mask = 0;
    for (int c = 0; c < 8; ++c)
      for (const auto &r : pending_[c])
        if (r.store != store && r.lo < hi && d.ddr < r.hi) mask |= 1u << c;
    if (store && ppu_active_ && ppu_o_bank_ == bank) mask |= WAIT_PPU;
    if (!store && d.mem == (int)MEM_LUT && ppu_active_ && ppu_lut_) mask |= WAIT_PPU;
    wait(mask);
    const int chan = store ? st_chan(bank) : ld_chan(d.mem, bank);
    Instr i;
    set_COMMON_OPC(i, store ? OPC_DMA_ST : OPC_DMA_LD);
    set_DMA_DDR_ADDR(i, d.ddr);
    set_DMA_SRAM_OFF(i, d.sram);
    set_DMA_LINE_BYTES(i, d.line);
    set_DMA_LINES(i, d.lines);
    set_DMA_DDR_STRIDE(i, d.ddr_stride);
    set_DMA_SRAM_STRIDE(i, d.sram_stride);
    set_DMA_MEM(i, d.mem);
    set_DMA_BANK(i, bank);
    set_DMA_CHAN(i, chan);
    set_DMA_PLANES(i, d.planes);
    set_DMA_DDR_PLANE_STRIDE(i, d.ddr_pstride);
    set_DMA_SRAM_PLANE_STRIDE(i, d.sram_pstride);
    prog.push_back(i);
    pending_[chan].push_back({store, d.ddr, hi});
    dma_bytes += (uint64_t)d.planes * d.lines * d.line;
  }

  void compute(const Instr &ins) {
    const uint32_t opc = get_COMMON_OPC(ins);
    const bool fin = get_COMMON_FLAGS(ins) & FLAG_FINALIZE;
    const bool lut = get_COMMON_FLAGS(ins) & FLAG_USE_LUT;
    const int acc_bank = (int)get_CONV_ACC_BANK(ins);
    need_bank(MEM_A, (int)get_CONV_A_BANK(ins));
    if (opc != OPC_POOLMAX) need_bank(MEM_W, (int)get_CONV_W_BANK(ins));
    if (fin) need_bank(MEM_P, (int)get_CONV_P_BANK(ins));
    if (ppu_active_ && ppu_acc_bank_ == acc_bank) wait(WAIT_PPU);
    if (fin) launch_ppu((int)get_CONV_O_BANK(ins), acc_bank, lut);
    prog.push_back(ins);
  }

  void eltwise(const Instr &ins) {
    need_bank(MEM_A, (int)get_ELT_A_BANK1(ins));
    need_bank(MEM_A, (int)get_ELT_A_BANK2(ins));
    launch_ppu((int)get_ELT_O_BANK(ins), (int)get_ELT_ACC_BANK(ins), get_COMMON_FLAGS(ins) & FLAG_USE_LUT);
    prog.push_back(ins);
    ppu_active_ = false;
  }

  void halt() {
    wait(WAIT_ALL);
    Instr i;
    set_COMMON_OPC(i, OPC_HALT);
    prog.push_back(i);
  }

  uint64_t dma_bytes = 0;

 private:
  struct Range {
    bool store;
    uint32_t lo, hi;
  };
  std::vector<Range> pending_[8];
  bool ppu_active_ = false;
  int ppu_o_bank_ = 0;
  int ppu_acc_bank_ = 0;
  bool ppu_lut_ = false;

  void launch_ppu(int o_bank, int acc_bank, bool lut) {
    ppu_active_ = false;
    uint32_t mask = 0;
    if (!pending_[st_chan(o_bank)].empty()) mask |= 1u << st_chan(o_bank);
    if (lut && !pending_[4].empty()) mask |= 1u << 4;
    wait(mask);
    ppu_active_ = true;
    ppu_o_bank_ = o_bank;
    ppu_acc_bank_ = acc_bank;
    ppu_lut_ = lut;
  }
};

class ModelCompiler {
 public:
  ModelCompiler(const Model &m, const CompileOptions &o) : model_(m), opt_(o) {}
  Compiled run();

 private:
  const Model &model_;
  const CompileOptions &opt_;
  Compiled out_;
  std::vector<std::vector<int>> consumers_;
  std::vector<bool> is_graph_output_;
  std::vector<int> layer_of_op_;
  std::vector<bool> fused_;
  std::vector<Layer> layers_;
  std::vector<uint8_t> consts_;

  bool npu_op(int k) const;
  void analyze();
  void pack_constants();
  void place_tensors();
  uint32_t add_const(const void *data, size_t n);
  void lower_layer(Layer &L, Emitter &em);
  void lower_conv_like(Layer &L, Emitter &em);
  void lower_add(Layer &L, Emitter &em);
  void schedule(Emitter &em, const std::vector<std::vector<DmaDesc>> &ajobs, const std::vector<std::vector<DmaDesc>> &wjobs, std::vector<ComputeStep> &steps);
  Placement &pl(int t) { return out_.place[t]; }
};

bool ModelCompiler::npu_op(int k) const {
  switch (model_.ops[k].kind) {
    case OpKind::Conv2D:
    case OpKind::DepthwiseConv2D:
    case OpKind::MaxPool2D:
    case OpKind::Add:
    case OpKind::LeakyRelu:
    case OpKind::ResizeNearest:
    case OpKind::Concatenation:
      return true;
    default:
      return false;
  }
}

uint32_t ModelCompiler::add_const(const void *data, size_t n) {
  const uint32_t off = (uint32_t)consts_.size();
  consts_.resize(align_up((uint32_t)(off + n), 64), 0);
  std::memcpy(consts_.data() + off, data, n);
  return off;
}

void ModelCompiler::analyze() {
  const size_t nt = model_.tensors.size();
  consumers_.assign(nt, {});
  is_graph_output_.assign(nt, false);
  for (int t : model_.outputs) is_graph_output_[t] = true;
  for (size_t k = 0; k < model_.ops.size(); ++k)
    for (int t : model_.ops[k].inputs)
      if (t >= 0) consumers_[t].push_back((int)k);
  fused_.assign(model_.ops.size(), false);
  layer_of_op_.assign(model_.ops.size(), -1);
  for (size_t k = 0; k < model_.ops.size(); ++k) {
    const OpKind kind = model_.ops[k].kind;
    if (!npu_op((int)k) || kind == OpKind::Concatenation || fused_[k]) continue;
    Layer L;
    L.plan = golden::prepare_op(model_, (int)k);
    L.main_op = (int)k;
    L.in = L.plan.in;
    L.in2 = L.plan.in2;
    L.out = L.plan.out;
    if (kind == OpKind::LeakyRelu) {
      L.use_lut = true;
      L.lut = L.plan.lut;
    } else {
      const auto &cons = consumers_[L.out];
      if (cons.size() == 1 && !is_graph_output_[L.out] && model_.ops[cons[0]].kind == OpKind::LeakyRelu) {
        const golden::OpPlan lp = golden::prepare_op(model_, cons[0]);
        L.use_lut = true;
        L.lut = lp.lut;
        L.fused_op = cons[0];
        L.out = lp.out;
        fused_[cons[0]] = true;
        layer_of_op_[cons[0]] = (int)layers_.size();
      }
    }
    layer_of_op_[k] = (int)layers_.size();
    layers_.push_back(L);
  }
}

static void nhwc_dims(const TensorInfo &t, int *h, int *w, int *c) {
  if (t.shape.size() == 4) {
    require(t.shape[0] == 1, "batch must be 1");
    *h = t.shape[1];
    *w = t.shape[2];
    *c = t.shape[3];
  } else if (t.shape.size() == 2) {
    require(t.shape[0] == 1, "batch must be 1");
    *h = 1;
    *w = 1;
    *c = t.shape[1];
  } else {
    require(false, "unsupported tensor rank for NPU: " + t.name);
  }
}

void ModelCompiler::pack_constants() {
  for (auto &L : layers_) {
    const golden::OpPlan &p = L.plan;
    if (L.use_lut) L.lut_addr = add_const(L.lut.data(), 256);
    if (p.kind == OpKind::Conv2D) {
      const int cbin = div_up(p.ic, 16), cbout = div_up(p.oc, 16);
      const int taps = p.kh * p.kw;
      require(taps <= 128, "kernel too large");
      const int max_cb = std::max(1, std::min(cbin, (int)(W_BANK_BYTES / W_TILE_BYTES) / taps));
      const int nchunk = div_up(cbin, max_cb);
      const int per = div_up(cbin, nchunk);
      for (int c = 0; c < nchunk; ++c) {
        L.chunk_cb0.push_back(c * per);
        L.chunk_cbn.push_back(std::min(per, cbin - c * per));
      }
      std::vector<int32_t> params(48);
      for (int cob = 0; cob < cbout; ++cob) {
        for (int c = 0; c < nchunk; ++c) {
          const int cb0 = L.chunk_cb0[c], cbn = L.chunk_cbn[c];
          std::vector<uint8_t> w((size_t)taps * cbn * 256, 0);
          for (int tap = 0; tap < taps; ++tap)
            for (int cbl = 0; cbl < cbn; ++cbl)
              for (int ci = 0; ci < 16; ++ci)
                for (int co = 0; co < 16; ++co) {
                  const int gci = (cb0 + cbl) * 16 + ci, gco = cob * 16 + co;
                  if (gci >= p.ic || gco >= p.oc) continue;
                  w[(((size_t)tap * cbn + cbl) * 16 + ci) * 16 + co] = (uint8_t)p.weights[((size_t)gco * taps + tap) * p.ic + gci];
                }
          L.w_addr.push_back(add_const(w.data(), w.size()));
          L.w_bytes.push_back((uint32_t)w.size());
        }
      }
      for (int cob = 0; cob < cbout; ++cob) {
        for (int co = 0; co < 16; ++co) {
          const int g = cob * 16 + co;
          params[co] = g < p.oc ? p.bias_fold[g] : 0;
          params[16 + co] = g < p.oc ? p.mult[g] : 0;
          params[32 + co] = g < p.oc ? p.shift[g] : 0;
        }
        const uint32_t a = add_const(params.data(), 192);
        if (cob == 0) L.param_addr = a;
      }
    } else if (p.kind == OpKind::DepthwiseConv2D) {
      const int cb = div_up(p.oc, 16);
      const int taps = p.kh * p.kw;
      std::vector<int32_t> params(48);
      std::vector<uint8_t> w((size_t)cb * taps * 16, 0);
      for (int b = 0; b < cb; ++b)
        for (int tap = 0; tap < taps; ++tap)
          for (int c = 0; c < 16; ++c)
            if (b * 16 + c < p.oc) w[((size_t)b * taps + tap) * 16 + c] = (uint8_t)p.weights[(size_t)tap * p.oc + b * 16 + c];
      const uint32_t wbase = add_const(w.data(), w.size());
      for (int b = 0; b < cb; ++b) {
        L.w_addr.push_back(wbase + (uint32_t)b * taps * 16);
        L.w_bytes.push_back((uint32_t)taps * 16);
      }
      for (int b = 0; b < cb; ++b) {
        for (int co = 0; co < 16; ++co) {
          const int g = b * 16 + co;
          params[co] = g < p.oc ? p.bias_fold[g] : 0;
          params[16 + co] = g < p.oc ? p.mult[g] : 0;
          params[32 + co] = g < p.oc ? p.shift[g] : 0;
        }
        const uint32_t a = add_const(params.data(), 192);
        if (b == 0) L.param_addr = a;
      }
    } else if (p.kind == OpKind::MaxPool2D || p.kind == OpKind::ResizeNearest || p.kind == OpKind::LeakyRelu) {
      std::vector<int32_t> params(48, 0);
      for (int co = 0; co < 16; ++co) {
        params[16 + co] = 1 << 30;
        params[32 + co] = 1;
      }
      L.ident_param_addr = add_const(params.data(), 192);
    }
  }
}

void ModelCompiler::place_tensors() {
  const size_t nt = model_.tensors.size();
  out_.place.assign(nt, Placement());
  out_.npu_tensor.assign(nt, false);
  std::vector<bool> need(nt, false);
  for (const auto &L : layers_) {
    need[L.in] = true;
    if (L.in2 >= 0) need[L.in2] = true;
    need[L.out] = true;
  }
  for (size_t k = 0; k < model_.ops.size(); ++k)
    if (model_.ops[k].kind == OpKind::Concatenation) {
      need[model_.ops[k].outputs[0]] = true;
      for (int t : model_.ops[k].inputs) need[t] = true;
    }
  for (size_t t = 0; t < nt; ++t) {
    if (!need[t]) continue;
    const TensorInfo &ti = model_.tensors[t];
    require(ti.is_int8, "NPU tensor must be int8: " + ti.name);
    Placement &p = out_.place[t];
    nhwc_dims(ti, &p.h, &p.w, &p.c);
    p.cb = div_up(p.c, 16);
    p.zero_point = ti.zero_point();
    out_.npu_tensor[t] = true;
  }
  uint32_t arena = 0;
  std::vector<bool> aliased(nt, false);
  for (size_t k = 0; k < model_.ops.size(); ++k) {
    if (model_.ops[k].kind != OpKind::Concatenation) continue;
    const int o = model_.ops[k].outputs[0];
    Placement &po = pl(o);
    require(!po.valid, "nested concat");
    po.addr = arena;
    po.valid = true;
    arena = align_up(arena + po.bytes(), 64);
    int cb_off = 0;
    for (size_t i = 0; i < model_.ops[k].inputs.size(); ++i) {
      const int t = model_.ops[k].inputs[i];
      Placement &pi = pl(t);
      require(pi.h == po.h && pi.w == po.w, "concat spatial mismatch");
      require(i + 1 == model_.ops[k].inputs.size() || pi.c % 16 == 0, "concat input channels must be multiple of 16");
      require(!pi.valid, "tensor feeds two concats");
      pi.addr = po.addr + (uint32_t)cb_off * po.h * po.w * 16;
      pi.valid = true;
      aliased[t] = true;
      cb_off += pi.cb;
    }
  }
  for (size_t t = 0; t < nt; ++t) {
    Placement &p = out_.place[t];
    if (!out_.npu_tensor[t] || p.valid) continue;
    p.addr = arena;
    p.valid = true;
    arena = align_up(arena + p.bytes(), 64);
  }
  out_.arena_bytes = arena;
}

static int in_lo(int o0, int up, int s, int pad) { return std::max(0, (o0 >> up) * s - pad); }
static int in_hi(int o1, int up, int s, int k, int d, int pad, int n) { return std::min(n - 1, ((o1 - 1) >> up) * s + (k - 1) * d - pad); }

void ModelCompiler::schedule(Emitter &em, const std::vector<std::vector<DmaDesc>> &ajobs, const std::vector<std::vector<DmaDesc>> &wjobs, std::vector<ComputeStep> &steps) {
  auto load_a = [&](int k) {
    for (const auto &d : ajobs[k]) em.dma(d, k % 2, false);
  };
  auto load_w = [&](int j) {
    for (const auto &d : wjobs[j]) em.dma(d, j % 2, false);
  };
  if (!ajobs.empty()) load_a(0);
  if (!wjobs.empty()) load_w(0);
  int cur_a = -1, cur_w = -1;
  int n_out = 0;
  bool have_prev = false;
  DmaDesc prev_store;
  int prev_bank = 0;
  for (auto &s : steps) {
    if (s.a_job != cur_a) {
      cur_a = s.a_job;
      em.need_bank(MEM_A, cur_a % 2);
      if (cur_a + 1 < (int)ajobs.size()) load_a(cur_a + 1);
    }
    if (s.w_job >= 0 && s.w_job != cur_w) {
      cur_w = s.w_job;
      em.need_bank(MEM_W, cur_w % 2);
      if (cur_w + 1 < (int)wjobs.size()) load_w(cur_w + 1);
    }
    const int bank = n_out % 2;
    if (s.eltwise) {
      set_ELT_A_BANK1(s.ins, cur_a % 2);
      set_ELT_A_BANK2(s.ins, cur_a % 2);
      set_ELT_O_BANK(s.ins, bank);
      set_ELT_ACC_BANK(s.ins, bank);
      em.eltwise(s.ins);
      em.dma(s.store, bank, true);
      ++n_out;
      continue;
    }
    set_CONV_A_BANK(s.ins, cur_a % 2);
    set_CONV_W_BANK(s.ins, s.w_job >= 0 ? cur_w % 2 : 0);
    set_CONV_P_BANK(s.ins, s.w_job >= 0 ? cur_w % 2 : 0);
    set_CONV_O_BANK(s.ins, bank);
    set_CONV_ACC_BANK(s.ins, bank);
    em.compute(s.ins);
    if (s.finalize) {
      if (have_prev) em.dma(prev_store, prev_bank, true);
      have_prev = true;
      prev_store = s.store;
      prev_bank = bank;
      ++n_out;
    }
  }
  if (have_prev) em.dma(prev_store, prev_bank, true);
}

void ModelCompiler::lower_conv_like(Layer &L, Emitter &em) {
  const golden::OpPlan &p = L.plan;
  const Placement &pin = pl(L.in);
  const Placement &pout = pl(L.out);
  const bool is_conv = p.kind == OpKind::Conv2D;
  const bool is_dw = p.kind == OpKind::DepthwiseConv2D;
  const bool is_lut_only = p.kind == OpKind::LeakyRelu;
  const int ih = pin.h, iw = pin.w, oh = pout.h, ow = pout.w;
  const int kh = is_lut_only ? 1 : p.kh, kw = is_lut_only ? 1 : p.kw;
  const int sy = is_lut_only ? 1 : p.sy, sx = is_lut_only ? 1 : p.sx;
  const int dy = (is_conv || is_dw) ? p.dy : 1, dx = (is_conv || is_dw) ? p.dx : 1;
  const int pad_t = (is_lut_only || p.kind == OpKind::ResizeNearest) ? 0 : p.pad_t;
  const int pad_l = (is_lut_only || p.kind == OpKind::ResizeNearest) ? 0 : p.pad_l;
  const int up = p.kind == OpKind::ResizeNearest ? p.up_shift : 0;
  const int cbin = pin.cb, cbout = pout.cb;
  const int unit = 1 << up;
  const int plane_in = ih * iw * 16, plane_out = oh * ow * 16;
  auto a_rows = [&](int oy0, int r) { return in_hi(oy0 + r, up, sy, kh, dy, pad_t, ih) - in_lo(oy0, up, sy, pad_t) + 1; };
  auto a_cols = [&](int ox0, int c) { return in_hi(ox0 + c, up, sx, kw, dx, pad_l, iw) - in_lo(ox0, up, sx, pad_l) + 1; };
  auto worst_rows = [&](int r) { return std::min(ih, ((r - 1) >> up) * sy + (kh - 1) * dy + 1); };
  auto worst_cols = [&](int c) { return std::min(iw, ((c - 1) >> up) * sx + (kw - 1) * dx + 1); };
  const int cb_per_tile = is_conv ? cbin : 1;
  int best_r = 0, best_c = 0;
  for (int div = 1; div <= ow; ++div) {
    int cw = div_up(ow, div);
    if (up) cw = align_up(cw, unit);
    if (cw > (int)ACC_DEPTH) continue;
    int r = std::min(oh, (int)ACC_DEPTH / cw);
    if (up) r = r / unit * unit;
    while (r > 0 && (uint64_t)cb_per_tile * worst_rows(r) * worst_cols(cw) * 16 > A_BANK_BYTES) r -= unit;
    if (r <= 0) continue;
    if ((uint64_t)r * cw > (uint64_t)best_r * best_c) {
      best_r = r;
      best_c = cw;
    }
    if (cw == ow && r == oh) break;
    if (div > 64) break;
  }
  require(best_r > 0, "no feasible tiling for layer " + std::to_string(L.main_op));
  struct Tile {
    int oy0, r, ox0, c;
    int iy0, rows, ix0, cols;
  };
  std::vector<Tile> tiles;
  for (int oy0 = 0; oy0 < oh; oy0 += best_r)
    for (int ox0 = 0; ox0 < ow; ox0 += best_c) {
      Tile t;
      t.oy0 = oy0;
      t.r = std::min(best_r, oh - oy0);
      t.ox0 = ox0;
      t.c = std::min(best_c, ow - ox0);
      t.iy0 = in_lo(oy0, up, sy, pad_t);
      t.rows = a_rows(oy0, t.r);
      t.ix0 = in_lo(ox0, up, sx, pad_l);
      t.cols = a_cols(ox0, t.c);
      require(t.rows > 0 && t.cols > 0, "empty input tile");
      tiles.push_back(t);
    }
  std::vector<std::vector<DmaDesc>> ajobs, wjobs;
  std::vector<ComputeStep> steps;
  const uint32_t opc = is_conv ? OPC_CONV : is_dw ? OPC_DWCONV : OPC_POOLMAX;
  auto base_instr = [&](const Tile &t, int g_cbs) {
    Instr i;
    set_COMMON_OPC(i, opc);
    set_CONV_IN_W(i, t.cols);
    set_CONV_IN_H(i, t.rows);
    set_CONV_CIN_BLK(i, g_cbs);
    set_CONV_KH(i, kh);
    set_CONV_KW(i, kw);
    set_CONV_STRIDE_Y(i, sy);
    set_CONV_STRIDE_X(i, sx);
    set_CONV_DIL_Y(i, dy);
    set_CONV_DIL_X(i, dx);
    set_CONV_OUT_W(i, t.c);
    set_CONV_OUT_H(i, t.r);
    set_CONV_PAD_T(i, t.iy0 + pad_t - (t.oy0 >> up) * sy);
    set_CONV_PAD_L(i, t.ix0 + pad_l - (t.ox0 >> up) * sx);
    set_CONV_UP_SHIFT(i, up);
    set_CONV_PAD_VALUE(i, (is_conv || is_dw) ? p.in_zp : -128);
    set_CONV_ACT_MIN(i, is_lut_only ? -128 : p.act_min);
    set_CONV_ACT_MAX(i, is_lut_only ? 127 : p.act_max);
    set_CONV_OUT_ZP(i, (is_conv || is_dw) ? p.out_zp : 0);
    set_CONV_A_CB_STRIDE(i, (uint32_t)t.rows * t.cols * 16);
    set_CONV_O_OFF(i, 0);
    return i;
  };
  auto a_load = [&](const Tile &t, int cb0, int ncb) {
    DmaDesc d;
    d.mem = MEM_A;
    d.ddr = pin.addr + (uint32_t)cb0 * plane_in + ((uint32_t)t.iy0 * iw + t.ix0) * 16;
    d.sram = 0;
    if (t.cols == iw) {
      d.line = (uint32_t)t.rows * iw * 16;
      d.lines = 1;
    } else {
      d.line = (uint32_t)t.cols * 16;
      d.lines = t.rows;
      d.ddr_stride = (uint32_t)iw * 16;
      d.sram_stride = (uint32_t)t.cols * 16;
    }
    d.planes = ncb;
    d.ddr_pstride = plane_in;
    d.sram_pstride = (uint32_t)t.rows * t.cols * 16;
    return d;
  };
  auto store_of = [&](const Tile &t, int cob) {
    DmaDesc d;
    d.mem = MEM_O;
    d.ddr = pout.addr + (uint32_t)cob * plane_out + ((uint32_t)t.oy0 * ow + t.ox0) * 16;
    d.sram = 0;
    if (t.c == ow) {
      d.line = (uint32_t)t.r * ow * 16;
      d.lines = 1;
    } else {
      d.line = (uint32_t)t.c * 16;
      d.lines = t.r;
      d.ddr_stride = (uint32_t)ow * 16;
      d.sram_stride = (uint32_t)t.c * 16;
    }
    return d;
  };
  if (is_conv) {
    const int nchunk = (int)L.chunk_cb0.size();
    for (const auto &t : tiles) {
      const int a_job = (int)ajobs.size();
      ajobs.push_back({a_load(t, 0, cbin)});
      for (int cob = 0; cob < cbout; ++cob) {
        for (int c = 0; c < nchunk; ++c) {
          const int widx = cob * nchunk + c;
          DmaDesc w;
          w.mem = MEM_W;
          w.ddr = opt_.ddr_base + L.w_addr[widx];
          w.line = L.w_bytes[widx];
          std::vector<DmaDesc> wj = {w};
          if (c == nchunk - 1) {
            DmaDesc pd;
            pd.mem = MEM_P;
            pd.ddr = opt_.ddr_base + L.param_addr + (uint32_t)cob * 192 * 1;
            pd.line = 192;
            wj.push_back(pd);
          }
          ComputeStep s;
          s.a_job = a_job;
          s.w_job = (int)wjobs.size();
          wjobs.push_back(wj);
          s.ins = base_instr(t, L.chunk_cbn[c]);
          set_CONV_A_OFF(s.ins, (uint32_t)L.chunk_cb0[c] * t.rows * t.cols * 16);
          set_CONV_W_OFF(s.ins, 0);
          set_CONV_P_OFF(s.ins, 0);
          uint32_t flags = 0;
          if (c == 0) flags |= FLAG_ACC_CLEAR;
          if (c == nchunk - 1) {
            flags |= FLAG_FINALIZE;
            if (L.use_lut) flags |= FLAG_USE_LUT;
            s.finalize = true;
            s.store = store_of(t, cob);
          }
          set_COMMON_FLAGS(s.ins, flags);
          steps.push_back(s);
        }
      }
    }
  } else {
    uint32_t tile_bytes_max = 16;
    for (const auto &tt : tiles) tile_bytes_max = std::max(tile_bytes_max, (uint32_t)tt.rows * tt.cols * 16);
    const int gmax = std::max(1, std::min({cbin, (int)(A_BANK_BYTES / tile_bytes_max), (int)(P_BANK_BYTES / 192)}));
    for (const auto &t : tiles) {
      for (int cb0 = 0; cb0 < cbin; cb0 += gmax) {
        const int gn = std::min(gmax, cbin - cb0);
        const int a_job = (int)ajobs.size();
        ajobs.push_back({a_load(t, cb0, gn)});
        std::vector<DmaDesc> wj;
        if (is_dw) {
          DmaDesc w;
          w.mem = MEM_W;
          w.ddr = opt_.ddr_base + L.w_addr[cb0];
          w.line = (uint32_t)gn * L.w_bytes[0];
          wj.push_back(w);
          DmaDesc pd;
          pd.mem = MEM_P;
          pd.ddr = opt_.ddr_base + L.param_addr + (uint32_t)cb0 * 192;
          pd.line = (uint32_t)gn * 192;
          wj.push_back(pd);
        } else {
          DmaDesc pd;
          pd.mem = MEM_P;
          pd.ddr = opt_.ddr_base + L.ident_param_addr;
          pd.line = 192;
          wj.push_back(pd);
        }
        const int w_job = (int)wjobs.size();
        wjobs.push_back(wj);
        for (int cb = cb0; cb < cb0 + gn; ++cb) {
          ComputeStep s;
          s.a_job = a_job;
          s.w_job = w_job;
          s.ins = base_instr(t, 1);
          set_CONV_A_OFF(s.ins, (uint32_t)(cb - cb0) * t.rows * t.cols * 16);
          set_CONV_W_OFF(s.ins, is_dw ? (uint32_t)(cb - cb0) * L.w_bytes[0] : 0);
          set_CONV_P_OFF(s.ins, is_dw ? (uint32_t)(cb - cb0) * 192 : 0);
          uint32_t flags = FLAG_ACC_CLEAR | FLAG_FINALIZE;
          if (L.use_lut) flags |= FLAG_USE_LUT;
          set_COMMON_FLAGS(s.ins, flags);
          s.finalize = true;
          s.store = store_of(t, cb);
          steps.push_back(s);
        }
      }
    }
  }
  schedule(em, ajobs, wjobs, steps);
}

void ModelCompiler::lower_add(Layer &L, Emitter &em) {
  const golden::OpPlan &p = L.plan;
  const Placement &pa = pl(L.in), &pb = pl(L.in2), &po = pl(L.out);
  const int pixels = po.h * po.w;
  const int chunk = std::min((int)ACC_DEPTH, (int)(A_BANK_BYTES / 32));
  std::vector<std::vector<DmaDesc>> ajobs, wjobs;
  std::vector<ComputeStep> steps;
  for (int cb = 0; cb < po.cb; ++cb) {
    for (int p0 = 0; p0 < pixels; p0 += chunk) {
      const int n = std::min(chunk, pixels - p0);
      DmaDesc da, db;
      da.mem = db.mem = MEM_A;
      da.ddr = pa.addr + ((uint32_t)cb * pixels + p0) * 16;
      db.ddr = pb.addr + ((uint32_t)cb * pixels + p0) * 16;
      da.line = db.line = (uint32_t)n * 16;
      da.sram = 0;
      db.sram = (uint32_t)n * 16;
      ComputeStep s;
      s.a_job = (int)ajobs.size();
      ajobs.push_back({da, db});
      s.eltwise = true;
      Instr &i = s.ins;
      set_COMMON_OPC(i, OPC_ELTWISE);
      set_COMMON_FLAGS(i, L.use_lut ? FLAG_USE_LUT : 0);
      set_ELT_A_OFF1(i, 0);
      set_ELT_A_OFF2(i, (uint32_t)n * 16);
      set_ELT_PIXELS(i, n);
      set_ELT_IN_OFF1(i, p.in1_offset);
      set_ELT_IN_OFF2(i, p.in2_offset);
      set_ELT_M1(i, p.m1);
      set_ELT_M2(i, p.m2);
      set_ELT_MO(i, p.mo);
      set_ELT_S1(i, p.s1);
      set_ELT_S2(i, p.s2);
      set_ELT_SO(i, p.so);
      set_ELT_LEFT_SHIFT(i, p.left_shift);
      set_ELT_O_OFF(i, 0);
      set_ELT_OUT_ZP(i, p.out_zp);
      set_ELT_ACT_MIN(i, p.act_min);
      set_ELT_ACT_MAX(i, p.act_max);
      s.store.mem = MEM_O;
      s.store.ddr = po.addr + ((uint32_t)cb * pixels + p0) * 16;
      s.store.line = (uint32_t)n * 16;
      steps.push_back(s);
    }
  }
  schedule(em, ajobs, wjobs, steps);
}

void ModelCompiler::lower_layer(Layer &L, Emitter &em) {
  if (L.use_lut) {
    DmaDesc d;
    d.mem = MEM_LUT;
    d.ddr = opt_.ddr_base + L.lut_addr;
    d.line = 256;
    em.dma(d, 0, false);
  }
  if (L.plan.kind == OpKind::Add) lower_add(L, em);
  else lower_conv_like(L, em);
}

Compiled ModelCompiler::run() {
  out_.ddr_base = opt_.ddr_base;
  analyze();
  pack_constants();
  out_.const_bytes = align_up((uint32_t)consts_.size(), 4096);
  place_tensors();
  const uint32_t arena_base = opt_.ddr_base + out_.const_bytes;
  for (auto &p : out_.place)
    if (p.valid) p.addr += arena_base;
  const uint32_t prog_base = arena_base + align_up(out_.arena_bytes, 4096);
  std::vector<Instr> all;
  Emitter *em = nullptr;
  std::vector<Emitter> segments;
  for (size_t k = 0; k < model_.ops.size(); ++k) {
    const OpKind kind = model_.ops[k].kind;
    if (!npu_op((int)k)) {
      if (em) {
        em->halt();
        em = nullptr;
      }
      Step s;
      s.npu = false;
      s.op = (int)k;
      out_.steps.push_back(s);
      continue;
    }
    if (kind == OpKind::Concatenation || fused_[k]) continue;
    if (!em) {
      segments.emplace_back();
      em = &segments.back();
      Step s;
      s.npu = true;
      out_.steps.push_back(s);
    }
    Layer &L = layers_[layer_of_op_[k]];
    LayerInfo info;
    info.name = model_.ops[k].kind_name + (L.fused_op >= 0 ? "+" + model_.ops[L.fused_op].kind_name : "");
    info.ops.push_back((int)k);
    if (L.fused_op >= 0) info.ops.push_back(L.fused_op);
    info.out_tensor = L.out;
    info.first_instr = (uint32_t)em->prog.size();
    const uint64_t dma0 = em->dma_bytes;
    lower_layer(L, *em);
    info.instr_count = (uint32_t)em->prog.size() - info.first_instr;
    info.dma_bytes = em->dma_bytes - dma0;
    const golden::OpPlan &p = L.plan;
    if (p.kind == OpKind::Conv2D) info.macs = (uint64_t)p.oh * p.ow * p.oc * p.kh * p.kw * p.ic;
    else if (p.kind == OpKind::DepthwiseConv2D) info.macs = (uint64_t)p.oh * p.ow * p.oc * p.kh * p.kw;
    info.step = (int)out_.steps.size() - 1;
    out_.steps.back().layers.push_back((int)out_.layers.size());
    out_.layers.push_back(info);
    if (opt_.layer_per_step) {
      em->halt();
      em = nullptr;
    }
  }
  if (em) em->halt();
  uint32_t prog_off = 0;
  size_t seg = 0;
  for (auto &s : out_.steps) {
    if (!s.npu) continue;
    s.prog_addr = prog_base + prog_off;
    s.instr_count = (uint32_t)segments[seg].prog.size();
    prog_off += s.instr_count * INSTR_BYTES;
    ++seg;
  }
  out_.program_bytes = prog_off;
  out_.image.assign(prog_base - opt_.ddr_base + prog_off, 0);
  std::memcpy(out_.image.data(), consts_.data(), consts_.size());
  seg = 0;
  for (auto &s : out_.steps) {
    if (!s.npu) continue;
    std::memcpy(out_.image.data() + (s.prog_addr - opt_.ddr_base), segments[seg].prog.data(), (size_t)s.instr_count * INSTR_BYTES);
    ++seg;
  }
  return out_;
}

}

Compiled compile_model(const Model &model, const CompileOptions &opt) {
  ModelCompiler c(model, opt);
  return c.run();
}

}
