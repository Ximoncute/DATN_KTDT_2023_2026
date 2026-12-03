#include "rtl_backend.h"

#include <cstring>
#include <deque>
#include <sstream>

#include "Vnpu_top.h"
#include "npu_isa.h"
#include "verilated.h"

namespace npu {

using namespace npu_isa;

struct RtlBackend::Impl {
  VerilatedContext ctx;
  std::unique_ptr<Vnpu_top> top;
  DdrTiming timing;
  uint32_t lfsr = 1;

  struct ReadReq {
    uint32_t addr;
    uint32_t beats;
    uint64_t ready;
  };
  std::deque<ReadReq> reads;
  uint32_t read_beat = 0;
  uint64_t last_read_beat = 0;
  bool wr_in_burst = false;
  uint32_t wr_addr = 0, wr_len = 0, wr_idx = 0;
  uint64_t last_write_beat = 0;
  std::deque<uint64_t> wr_responses;
  uint64_t now = 0;
  std::string bus_error;
  std::function<void(uint64_t)> *hook = nullptr;

  explicit Impl(const DdrTiming &t) : timing(t) {
    if (t.trace) ctx.traceEverOn(true);
    top = std::make_unique<Vnpu_top>(&ctx);
    lfsr = t.seed ? t.seed : 1;
  }

  bool random_stall() {
    lfsr ^= lfsr << 13;
    lfsr ^= lfsr >> 17;
    lfsr ^= lfsr << 5;
    return timing.stall_percent > 0 && (int)(lfsr % 100) < timing.stall_percent;
  }

  void tick(Ddr &ddr) {
    Vnpu_top &t = *top;
    const bool rd_stall = random_stall() || (int)reads.size() >= timing.max_reads;
    const bool wr_stall = random_stall() || (now - last_write_beat) < (uint64_t)timing.write_beat_period;
    t.rm_waitrequest = rd_stall;
    t.wm_waitrequest = wr_stall;
    t.rm_readdatavalid = 0;
    if (!reads.empty() && reads.front().ready <= now && (now - last_read_beat) >= (uint64_t)timing.read_beat_period) {
      ReadReq &r = reads.front();
      const uint32_t addr = r.addr + read_beat * 16;
      const uint8_t *p = ddr.at(addr, 16);
      uint32_t words[4] = {0, 0, 0, 0};
      if (p) std::memcpy(words, p, 16);
      else if (bus_error.empty()) bus_error = "read outside DDR image at 0x" + std::to_string(addr);
      for (int i = 0; i < 4; ++i) t.rm_readdata[i] = words[i];
      t.rm_readdatavalid = 1;
      last_read_beat = now;
      if (++read_beat == r.beats) {
        read_beat = 0;
        reads.pop_front();
      }
    }
    t.wm_writeresponsevalid = 0;
    t.wm_response = 0;
    if (!wr_responses.empty() && wr_responses.front() <= now) {
      t.wm_writeresponsevalid = 1;
      wr_responses.pop_front();
    }
    t.clk = 0;
    t.eval();
    if (hook && *hook) (*hook)(now * 2);
    if (t.rm_read && !rd_stall) {
      if (t.rm_burstcount == 0 || t.rm_burstcount > DMA_MAX_BURST || (t.rm_address & 15)) {
        if (bus_error.empty()) bus_error = "bad read burst";
      }
      if (((t.rm_address & 255) + t.rm_burstcount * 16) > 256 && bus_error.empty()) bus_error = "read burst crosses 256 B boundary";
      reads.push_back({t.rm_address, t.rm_burstcount, now + (uint64_t)timing.read_latency});
    }
    if (t.wm_write && !wr_stall) {
      if (!wr_in_burst) {
        wr_addr = t.wm_address;
        wr_len = t.wm_burstcount;
        wr_idx = 0;
        wr_in_burst = true;
        if (wr_len == 0 || wr_len > DMA_MAX_BURST || (wr_addr & 15) || ((wr_addr & 255) + wr_len * 16) > 256) {
          if (bus_error.empty()) bus_error = "bad write burst";
        }
      } else if (t.wm_address != wr_addr || t.wm_burstcount != wr_len) {
        if (bus_error.empty()) bus_error = "write burst address/burstcount changed mid-burst";
      }
      const uint32_t addr = wr_addr + wr_idx * 16;
      uint8_t *p = ddr.at(addr, 16);
      if (p) {
        uint32_t words[4];
        for (int i = 0; i < 4; ++i) words[i] = t.wm_writedata[i];
        std::memcpy(p, words, 16);
      } else if (bus_error.empty()) {
        bus_error = "write outside DDR image";
      }
      last_write_beat = now;
      if (++wr_idx == wr_len) {
        wr_in_burst = false;
        wr_responses.push_back(now + (uint64_t)timing.write_latency);
      }
    }
    t.clk = 1;
    t.eval();
    if (hook && *hook) (*hook)(now * 2 + 1);
    ++now;
  }

  void csr_write(Ddr &ddr, uint32_t addr, uint32_t value) {
    top->s_address = addr >> 2;
    top->s_write = 1;
    top->s_writedata = value;
    tick(ddr);
    top->s_write = 0;
  }

  uint32_t csr_read(Ddr &ddr, uint32_t addr) {
    top->s_address = addr >> 2;
    top->s_read = 1;
    tick(ddr);
    top->s_read = 0;
    tick(ddr);
    return top->s_readdata;
  }
};

RtlBackend::RtlBackend(const DdrTiming &timing) : impl_(std::make_unique<Impl>(timing)) {
  impl_->hook = &on_eval;
  Vnpu_top &t = *impl_->top;
  t.rst = 1;
  Ddr dummy;
  for (int i = 0; i < 8; ++i) impl_->tick(dummy);
  t.rst = 0;
  impl_->tick(dummy);
}

RtlBackend::~RtlBackend() = default;

Vnpu_top *RtlBackend::model() { return impl_->top.get(); }

bool RtlBackend::run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) {
  Impl &m = *impl_;
  m.bus_error.clear();
  if (m.csr_read(ddr, CSR_ID) != NPU_ID) {
    err = "CSR ID mismatch";
    return false;
  }
  m.csr_write(ddr, CSR_PROG_BASE, prog_addr);
  m.csr_write(ddr, CSR_PROG_COUNT, count);
  m.csr_write(ddr, CSR_CTRL, CTRL_START);
  m.top->s_address = CSR_STATUS >> 2;
  m.tick(ddr);
  m.tick(ddr);
  uint64_t n = 0;
  while (true) {
    m.tick(ddr);
    const uint32_t st = m.top->s_readdata;
    if (!(st & STATUS_BUSY) && (st & STATUS_DONE)) break;
    if (++n > max_cycles) {
      std::ostringstream o;
      o << "RTL timeout, pc " << m.csr_read(ddr, CSR_PC);
      err = o.str();
      return false;
    }
  }
  const uint32_t st = m.csr_read(ddr, CSR_STATUS);
  const uint64_t cycles = m.csr_read(ddr, CSR_CYCLES_LO) | ((uint64_t)m.csr_read(ddr, CSR_CYCLES_HI) << 32);
  stats.cycles += cycles;
  stats.mac_busy += m.csr_read(ddr, CSR_MAC_BUSY);
  stats.ppu_busy += m.csr_read(ddr, CSR_PPU_BUSY);
  stats.stall_dma += m.csr_read(ddr, CSR_STALL_DMA);
  stats.stall_ppu += m.csr_read(ddr, CSR_STALL_PPU);
  stats.rd_bytes += m.csr_read(ddr, CSR_DMA_RD_BYTES);
  stats.wr_bytes += m.csr_read(ddr, CSR_DMA_WR_BYTES);
  ++stats.programs;
  if (st & STATUS_ERROR) {
    std::ostringstream o;
    o << "RTL error code " << m.csr_read(ddr, CSR_ERR_CODE) << " at pc " << m.csr_read(ddr, CSR_PC);
    err = o.str();
    return false;
  }
  if (!m.bus_error.empty()) {
    err = "bus protocol: " + m.bus_error;
    return false;
  }
  return true;
}

bool CheckedBackend::run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) {
  Ddr ref = ddr;
  if (!sim.run_program(ref, prog_addr, count, err)) return false;
  if (!rtl_.run_program(ddr, prog_addr, count, err)) return false;
  if (ref.bytes != ddr.bytes) {
    size_t first = 0, diff = 0;
    for (size_t i = 0; i < ddr.bytes.size(); ++i) {
      if (ref.bytes[i] != ddr.bytes[i]) {
        if (!diff) first = i;
        ++diff;
      }
    }
    std::ostringstream o;
    o << "RTL DDR differs from npusim: " << diff << " bytes, first at 0x" << std::hex << (ddr.base + first);
    err = o.str();
    ++mismatched_programs;
    last_ref = ref;
    last_rtl = ddr;
    return false;
  }
  return true;
}

}
