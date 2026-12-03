#include "npusim.h"

#include <algorithm>
#include <cstring>
#include <sstream>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "tensorflow/lite/kernels/internal/common.h"

namespace npu {

using namespace npu_isa;

uint8_t *Ddr::at(uint32_t addr, uint32_t len) {
  if (addr < base || (uint64_t)addr + len > (uint64_t)base + size()) return nullptr;
  return data() + (addr - base);
}

const uint8_t *Ddr::at(uint32_t addr, uint32_t len) const {
  if (addr < base || (uint64_t)addr + len > (uint64_t)base + size()) return nullptr;
  return data() + (addr - base);
}

void io_copy_to(uint8_t *dst, const uint8_t *src, size_t len) {
  size_t i = 0;
  if (((uintptr_t)dst & 7) == 0) {
    volatile uint64_t *d = reinterpret_cast<volatile uint64_t *>(dst);
    for (; i + 8 <= len; i += 8) {
      uint64_t v;
      std::memcpy(&v, src + i, 8);
      d[i / 8] = v;
    }
  }
  volatile uint8_t *db = dst;
  for (; i < len; ++i) db[i] = src[i];
}

void io_copy_from(uint8_t *dst, const uint8_t *src, size_t len) {
  size_t i = 0;
#if defined(__ARM_NEON)
  if (((uintptr_t)src & 15) == 0)
    for (; i + 16 <= len; i += 16) vst1q_u8(dst + i, vld1q_u8(src + i));
#endif
  if (((uintptr_t)(src + i) & 7) == 0) {
    const volatile uint64_t *s = reinterpret_cast<const volatile uint64_t *>(src + i);
    for (size_t k = 0; i + 8 <= len; i += 8, ++k) {
      const uint64_t v = s[k];
      std::memcpy(dst + i, &v, 8);
    }
  }
  const volatile uint8_t *sb = src;
  for (; i < len; ++i) dst[i] = sb[i];
}

void Ddr::load(const std::vector<uint8_t> &image) {
  if (!ext) {
    bytes = image;
    return;
  }
  io_copy_to(ext, image.data(), std::min(image.size(), ext_size));
}

bool Ddr::write(uint32_t addr, const uint8_t *src, size_t len) {
  uint8_t *p = at(addr, (uint32_t)len);
  if (!p) return false;
  if (ext) io_copy_to(p, src, len);
  else std::memcpy(p, src, len);
  return true;
}

bool Ddr::read(uint32_t addr, uint8_t *dst, size_t len) const {
  const uint8_t *p = at(addr, (uint32_t)len);
  if (!p) return false;
  if (ext) io_copy_from(dst, p, len);
  else std::memcpy(dst, p, len);
  return true;
}

NpuSim::NpuSim(Ddr &ddr) : ddr_(ddr) {
  for (int b = 0; b < kBanks; ++b) {
    a[b].assign(A_BANK_BYTES, 0);
    w[b].assign(W_BANK_BYTES, 0);
    p[b].assign(P_BANK_BYTES, 0);
    o[b].assign(O_BANK_BYTES, 0);
    acc[b].assign((size_t)ACC_DEPTH * kLanes, 0);
  }
  lut.assign(LUT_BYTES, 0);
}

void NpuSim::fail(SimResult &r, uint32_t err, const std::string &msg) {
  r.ok = false;
  r.err = err;
  r.message = msg;
}

std::vector<uint8_t> *NpuSim::sram(int mem, int bank) {
  if (bank < 0 || bank >= kBanks) return nullptr;
  switch (mem) {
    case (int)MEM_A: return &a[bank];
    case (int)MEM_W: return &w[bank];
    case (int)MEM_P: return &p[bank];
    case (int)MEM_LUT: return bank == 0 ? &lut : nullptr;
    case (int)MEM_O: return &o[bank];
    default: return nullptr;
  }
}

bool NpuSim::check_sram_free(SimResult &r, int mem, int bank, const char *who) {
  for (const auto &d : pending_) {
    if (!d.store && d.mem == mem && d.bank == bank) {
      std::ostringstream m;
      m << who << " reads mem " << mem << " bank " << bank << " while DMA_LD on channel " << d.chan << " is pending";
      fail(r, ERR_HAZARD, m.str());
      return false;
    }
  }
  return true;
}

void NpuSim::exec_wait(uint32_t mask) {
  const bool all = mask & WAIT_ALL;
  pending_.erase(std::remove_if(pending_.begin(), pending_.end(), [&](const PendingDma &d) { return all || ((mask >> d.chan) & 1u); }), pending_.end());
  if (all || (mask & WAIT_PPU)) ppu_.active = false;
}

bool NpuSim::exec_dma(const Instr &ins, bool store, SimResult &r) {
  const uint32_t ddr_addr = get_DMA_DDR_ADDR(ins);
  const uint32_t sram_off = get_DMA_SRAM_OFF(ins);
  const uint32_t line = get_DMA_LINE_BYTES(ins);
  const uint32_t lines = get_DMA_LINES(ins);
  const uint32_t ddr_stride = get_DMA_DDR_STRIDE(ins);
  const uint32_t sram_stride = get_DMA_SRAM_STRIDE(ins);
  const int mem = (int)get_DMA_MEM(ins);
  const int bank = (int)get_DMA_BANK(ins);
  const int chan = (int)get_DMA_CHAN(ins);
  const uint32_t planes = get_DMA_PLANES(ins);
  const uint32_t ddr_pstride = get_DMA_DDR_PLANE_STRIDE(ins);
  const uint32_t sram_pstride = get_DMA_SRAM_PLANE_STRIDE(ins);
  std::vector<uint8_t> *mem_ptr = sram(mem, bank);
  if (!mem_ptr || (store && mem != (int)MEM_O) || (!store && mem == (int)MEM_O) || chan >= (int)DMA_CHANNELS) {
    fail(r, ERR_BAD_PARAM, "DMA bad memory/bank/channel");
    return false;
  }
  if (line == 0 || lines == 0 || planes == 0 || (ddr_addr | sram_off | line | ddr_stride | sram_stride | ddr_pstride | sram_pstride) % LINE_BYTES) {
    fail(r, ERR_BAD_PARAM, "DMA alignment or zero size");
    return false;
  }
  const uint64_t sram_end = (uint64_t)sram_off + (uint64_t)(planes - 1) * sram_pstride + (uint64_t)(lines - 1) * sram_stride + line;
  if (sram_end > mem_ptr->size()) {
    fail(r, ERR_BAD_PARAM, "DMA SRAM range out of bank");
    return false;
  }
  const uint32_t ddr_hi = (uint32_t)(ddr_addr + (uint64_t)(planes - 1) * ddr_pstride + (uint64_t)(lines - 1) * ddr_stride + line);
  if (store) {
    if (ppu_.active && ppu_.o_bank == bank) {
      fail(r, ERR_HAZARD, "DMA_ST reads O bank still being written by PPU");
      return false;
    }
    for (const auto &d : pending_) {
      if (!d.store && d.ddr_lo < ddr_hi && ddr_addr < d.ddr_hi) {
        fail(r, ERR_HAZARD, "DMA_ST overwrites DDR range of a pending DMA_LD");
        return false;
      }
    }
  } else {
    if (mem == (int)MEM_LUT && ppu_.active && ppu_.uses_lut) {
      fail(r, ERR_HAZARD, "DMA_LD into LUT while PPU uses it");
      return false;
    }
    for (const auto &d : pending_) {
      if (d.store && d.ddr_lo < ddr_hi && ddr_addr < d.ddr_hi) {
        std::ostringstream m;
        m << "DMA_LD reads DDR written by pending DMA_ST on channel " << d.chan;
        fail(r, ERR_HAZARD, m.str());
        return false;
      }
    }
  }
  for (uint32_t pl = 0; pl < planes; ++pl) {
    for (uint32_t ln = 0; ln < lines; ++ln) {
      const uint32_t da = ddr_addr + pl * ddr_pstride + ln * ddr_stride;
      const uint32_t sa = sram_off + pl * sram_pstride + ln * sram_stride;
      uint8_t *dp = ddr_.at(da, line);
      if (!dp) {
        fail(r, ERR_BUS, "DMA DDR address outside image");
        return false;
      }
      if (store) std::memcpy(dp, mem_ptr->data() + sa, line);
      else std::memcpy(mem_ptr->data() + sa, dp, line);
    }
  }
  const uint64_t bytes = (uint64_t)planes * lines * line;
  if (store) stats_.dma_wr_bytes += bytes;
  else stats_.dma_rd_bytes += bytes;
  pending_.push_back({chan, store, mem, bank, ddr_addr, ddr_hi});
  return true;
}

bool NpuSim::launch_ppu(SimResult &r, int acc_bank, int o_bank, bool uses_lut) {
  ppu_.active = false;
  for (const auto &d : pending_) {
    if (d.store && d.bank == o_bank) {
      fail(r, ERR_HAZARD, "PPU writes O bank with pending DMA_ST");
      return false;
    }
    if (!d.store && uses_lut && d.mem == (int)MEM_LUT) {
      fail(r, ERR_HAZARD, "PPU uses LUT with pending DMA_LD");
      return false;
    }
  }
  ppu_.active = true;
  ppu_.acc_bank = acc_bank;
  ppu_.o_bank = o_bank;
  ppu_.uses_lut = uses_lut;
  return true;
}

static int8_t clamp8(int32_t v, int32_t lo, int32_t hi) {
  return (int8_t)std::min(std::max(v, lo), hi);
}

bool NpuSim::exec_compute(const Instr &ins, uint32_t opc, SimResult &r) {
  const uint32_t flags = get_COMMON_FLAGS(ins);
  const uint32_t a_off = get_CONV_A_OFF(ins);
  const int in_w = (int)get_CONV_IN_W(ins), in_h = (int)get_CONV_IN_H(ins);
  const int cin_blk = (int)get_CONV_CIN_BLK(ins);
  const int kh = (int)get_CONV_KH(ins), kw = (int)get_CONV_KW(ins);
  const int sy = (int)get_CONV_STRIDE_Y(ins), sx = (int)get_CONV_STRIDE_X(ins);
  const int dy = (int)get_CONV_DIL_Y(ins), dx = (int)get_CONV_DIL_X(ins);
  const int out_w = (int)get_CONV_OUT_W(ins), out_h = (int)get_CONV_OUT_H(ins);
  const int pad_t = (int)get_CONV_PAD_T(ins), pad_l = (int)get_CONV_PAD_L(ins);
  const int up = (int)get_CONV_UP_SHIFT(ins);
  const int8_t pad_value = (int8_t)get_CONV_PAD_VALUE(ins);
  const int32_t act_min = get_CONV_ACT_MIN(ins), act_max = get_CONV_ACT_MAX(ins), out_zp = get_CONV_OUT_ZP(ins);
  const uint32_t w_off = get_CONV_W_OFF(ins), p_off = get_CONV_P_OFF(ins), o_off = get_CONV_O_OFF(ins);
  const int a_bank = (int)get_CONV_A_BANK(ins), w_bank = (int)get_CONV_W_BANK(ins), p_bank = (int)get_CONV_P_BANK(ins);
  const int o_bank = (int)get_CONV_O_BANK(ins), acc_bank = (int)get_CONV_ACC_BANK(ins);
  const uint32_t cb_stride = get_CONV_A_CB_STRIDE(ins);
  const bool finalize = flags & FLAG_FINALIZE;
  const bool clear = flags & FLAG_ACC_CLEAR;
  const bool use_lut = flags & FLAG_USE_LUT;
  const bool is_conv = opc == OPC_CONV, is_dw = opc == OPC_DWCONV, is_pool = opc == OPC_POOLMAX;
  const int pixels = out_w * out_h;
  const int taps = kh * kw;
  const int tiles = taps * cin_blk;
  if (a_bank >= kBanks || w_bank >= kBanks || p_bank >= kBanks || o_bank >= kBanks || acc_bank >= kBanks || pixels <= 0 || pixels > (int)ACC_DEPTH ||
      kh == 0 || kw == 0 || sy == 0 || sx == 0 || dy == 0 || dx == 0 || cin_blk == 0 || in_w == 0 || in_h == 0 || ((is_dw || is_pool) && cin_blk != 1) ||
      (a_off | cb_stride | w_off | p_off | o_off) % LINE_BYTES) {
    fail(r, ERR_BAD_PARAM, "compute parameters");
    return false;
  }
  if ((uint64_t)a_off + (uint64_t)(cin_blk - 1) * cb_stride + (uint64_t)in_w * in_h * LINE_BYTES > A_BANK_BYTES ||
      (is_conv && (uint64_t)w_off + (uint64_t)tiles * W_TILE_BYTES > W_BANK_BYTES) || (is_dw && (uint64_t)w_off + (uint64_t)taps * LINE_BYTES > W_BANK_BYTES) ||
      (finalize && ((uint64_t)p_off + PARAM_BYTES > P_BANK_BYTES || (uint64_t)o_off + (uint64_t)pixels * LINE_BYTES > O_BANK_BYTES))) {
    fail(r, ERR_BAD_PARAM, "compute SRAM range");
    return false;
  }
  if (!check_sram_free(r, MEM_A, a_bank, "compute")) return false;
  if (!is_pool && !check_sram_free(r, MEM_W, w_bank, "compute")) return false;
  if (finalize && !check_sram_free(r, MEM_P, p_bank, "finalize")) return false;
  if (ppu_.active && ppu_.acc_bank == acc_bank) {
    fail(r, ERR_HAZARD, "compute writes ACC bank still drained by PPU");
    return false;
  }
  std::vector<int32_t> &accb = acc[acc_bank];
  const std::vector<uint8_t> &abank = a[a_bank];
  const std::vector<uint8_t> &wbank = w[w_bank];
  for (int t = 0; t < tiles; ++t) {
    const int cb = t % cin_blk;
    const int tap = t / cin_blk;
    const int ky = tap / kw, kx = tap % kw;
    for (int pix = 0; pix < pixels; ++pix) {
      const int oy = pix / out_w, ox = pix % out_w;
      const int iy = (oy >> up) * sy + ky * dy - pad_t;
      const int ix = (ox >> up) * sx + kx * dx - pad_l;
      int8_t av[16];
      if (iy < 0 || iy >= in_h || ix < 0 || ix >= in_w) {
        std::memset(av, (uint8_t)pad_value, 16);
      } else {
        std::memcpy(av, &abank[a_off + (size_t)cb * cb_stride + ((size_t)iy * in_w + ix) * LINE_BYTES], 16);
      }
      int32_t *ac = &accb[(size_t)pix * kLanes];
      const bool first = clear && t == 0;
      for (int co = 0; co < kLanes; ++co) {
        int32_t val;
        if (is_conv) {
          val = 0;
          const int8_t *wt = (const int8_t *)&wbank[w_off + (size_t)t * W_TILE_BYTES];
          for (int ci = 0; ci < kLanes; ++ci) val += (int32_t)av[ci] * (int32_t)wt[ci * kLanes + co];
        } else if (is_dw) {
          val = (int32_t)av[co] * (int32_t)(int8_t)wbank[w_off + (size_t)tap * LINE_BYTES + co];
        } else {
          val = av[co];
        }
        if (first) ac[co] = val;
        else if (is_pool) ac[co] = std::max(ac[co], val);
        else ac[co] = (int32_t)((uint32_t)ac[co] + (uint32_t)val);
      }
    }
  }
  stats_.mac_cycles += (uint64_t)tiles * pixels;
  stats_.useful_macs += (uint64_t)tiles * pixels * (is_conv ? 256 : 16);
  if (!finalize) return true;
  if (!launch_ppu(r, acc_bank, o_bank, use_lut)) return false;
  const int32_t *bias = (const int32_t *)&p[p_bank][p_off];
  const int32_t *mult = bias + kLanes;
  const int32_t *shift = mult + kLanes;
  for (int pix = 0; pix < pixels; ++pix) {
    for (int c = 0; c < kLanes; ++c) {
      const int32_t v = (int32_t)((uint32_t)accb[(size_t)pix * kLanes + c] + (uint32_t)bias[c]);
      const int32_t q = tflite::MultiplyByQuantizedMultiplier(v, mult[c], shift[c]) + out_zp;
      int8_t y = clamp8(q, act_min, act_max);
      if (use_lut) y = (int8_t)lut[(uint8_t)(y + 128)];
      o[o_bank][o_off + (size_t)pix * LINE_BYTES + c] = (uint8_t)y;
    }
  }
  stats_.ppu_cycles += (uint64_t)pixels * kLanes / PPU_LANES;
  return true;
}

bool NpuSim::exec_eltwise(const Instr &ins, SimResult &r) {
  const uint32_t off1 = get_ELT_A_OFF1(ins), off2 = get_ELT_A_OFF2(ins);
  const int pixels = (int)get_ELT_PIXELS(ins);
  const int32_t in_off1 = get_ELT_IN_OFF1(ins), in_off2 = get_ELT_IN_OFF2(ins);
  const int32_t m1 = get_ELT_M1(ins), m2 = get_ELT_M2(ins), mo = get_ELT_MO(ins);
  const int32_t s1 = get_ELT_S1(ins), s2 = get_ELT_S2(ins), so = get_ELT_SO(ins);
  const uint32_t ls = get_ELT_LEFT_SHIFT(ins);
  const uint32_t o_off = get_ELT_O_OFF(ins);
  const int b1 = (int)get_ELT_A_BANK1(ins), b2 = (int)get_ELT_A_BANK2(ins);
  const int o_bank = (int)get_ELT_O_BANK(ins), acc_bank = (int)get_ELT_ACC_BANK(ins);
  const int32_t out_zp = get_ELT_OUT_ZP(ins), act_min = get_ELT_ACT_MIN(ins), act_max = get_ELT_ACT_MAX(ins);
  const bool use_lut = get_COMMON_FLAGS(ins) & FLAG_USE_LUT;
  if (b1 >= kBanks || b2 >= kBanks || o_bank >= kBanks || acc_bank >= kBanks || pixels <= 0 || pixels > (int)ACC_DEPTH || ls > 31 ||
      (off1 | off2 | o_off) % LINE_BYTES || off1 + (uint64_t)pixels * LINE_BYTES > A_BANK_BYTES || off2 + (uint64_t)pixels * LINE_BYTES > A_BANK_BYTES ||
      o_off + (uint64_t)pixels * LINE_BYTES > O_BANK_BYTES) {
    fail(r, ERR_BAD_PARAM, "eltwise parameters");
    return false;
  }
  ppu_.active = false;
  if (!check_sram_free(r, MEM_A, b1, "eltwise") || !check_sram_free(r, MEM_A, b2, "eltwise")) return false;
  if (!launch_ppu(r, acc_bank, o_bank, use_lut)) return false;
  for (int pix = 0; pix < pixels; ++pix) {
    for (int c = 0; c < kLanes; ++c) {
      const int32_t x1 = (int8_t)a[b1][off1 + (size_t)pix * LINE_BYTES + c];
      const int32_t x2 = (int8_t)a[b2][off2 + (size_t)pix * LINE_BYTES + c];
      const int32_t v1 = (int32_t)((uint32_t)(x1 + in_off1) << ls);
      const int32_t v2 = (int32_t)((uint32_t)(x2 + in_off2) << ls);
      const int32_t t1 = tflite::MultiplyByQuantizedMultiplier(v1, m1, s1);
      const int32_t t2 = tflite::MultiplyByQuantizedMultiplier(v2, m2, s2);
      const int32_t sum = (int32_t)((uint32_t)t1 + (uint32_t)t2);
      acc[acc_bank][(size_t)pix * kLanes + c] = sum;
      const int32_t q = tflite::MultiplyByQuantizedMultiplier(sum, mo, so) + out_zp;
      int8_t y = clamp8(q, act_min, act_max);
      if (use_lut) y = (int8_t)lut[(uint8_t)(y + 128)];
      o[o_bank][o_off + (size_t)pix * LINE_BYTES + c] = (uint8_t)y;
    }
  }
  ppu_.active = false;
  stats_.ppu_cycles += (uint64_t)pixels * kLanes * 3 / PPU_LANES;
  return true;
}

SimResult NpuSim::run(uint32_t prog_addr, uint32_t count) {
  SimResult r;
  r.ok = true;
  pending_.clear();
  ppu_ = PendingPpu();
  for (uint32_t pc = 0; pc < count; ++pc) {
    r.pc = pc;
    const uint8_t *src = ddr_.at(prog_addr + pc * INSTR_BYTES, INSTR_BYTES);
    if (!src) {
      fail(r, ERR_BUS, "fetch outside DDR image");
      return r;
    }
    Instr ins;
    std::memcpy(ins.w, src, INSTR_BYTES);
    if (on_instr) on_instr(pc, ins);
    ++stats_.instructions;
    const uint32_t opc = get_COMMON_OPC(ins);
    bool ok = true;
    switch (opc) {
      case OPC_NOP: break;
      case OPC_HALT:
        pending_.clear();
        ppu_.active = false;
        return r;
      case OPC_WAIT: exec_wait(get_WAIT_MASK(ins)); break;
      case OPC_DMA_LD: ok = exec_dma(ins, false, r); break;
      case OPC_DMA_ST: ok = exec_dma(ins, true, r); break;
      case OPC_CONV:
      case OPC_DWCONV:
      case OPC_POOLMAX: ok = exec_compute(ins, opc, r); break;
      case OPC_ELTWISE: ok = exec_eltwise(ins, r); break;
      default:
        fail(r, ERR_BAD_OPCODE, "bad opcode");
        ok = false;
    }
    if (!ok) return r;
  }
  fail(r, ERR_BAD_PARAM, "program ended without HALT");
  return r;
}

}
