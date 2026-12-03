#include "npu_diag.h"

namespace npu {

using namespace npu_isa;

static Instr wait_instr(uint32_t mask) {
  Instr i;
  set_COMMON_OPC(i, OPC_WAIT);
  set_WAIT_MASK(i, mask);
  return i;
}

static Instr dma_instr(bool store, uint32_t ddr, uint32_t mem, uint32_t bank, uint32_t chan, uint32_t bytes) {
  const uint32_t line = 4096;
  Instr i;
  set_COMMON_OPC(i, store ? OPC_DMA_ST : OPC_DMA_LD);
  set_DMA_DDR_ADDR(i, ddr);
  set_DMA_SRAM_OFF(i, 0);
  set_DMA_LINE_BYTES(i, line);
  set_DMA_LINES(i, bytes / line);
  set_DMA_DDR_STRIDE(i, line);
  set_DMA_SRAM_STRIDE(i, line);
  set_DMA_MEM(i, mem);
  set_DMA_BANK(i, bank);
  set_DMA_CHAN(i, chan);
  set_DMA_PLANES(i, 1);
  set_DMA_DDR_PLANE_STRIDE(i, 0);
  set_DMA_SRAM_PLANE_STRIDE(i, 0);
  return i;
}

static DiagProgram make_bw(bool store, uint32_t addr, uint32_t total_bytes) {
  DiagProgram d;
  const uint32_t chunk = store ? kDiagWriteChunk : kDiagReadChunk;
  const uint32_t n = total_bytes / chunk;
  for (uint32_t k = 0; k < n; ++k) {
    const uint32_t bank = k & 1u;
    const uint32_t chan = store ? 5u + bank : bank;
    if (k >= 2) d.prog.push_back(wait_instr(1u << chan));
    d.prog.push_back(dma_instr(store, addr + k * chunk, store ? (uint32_t)MEM_O : (uint32_t)MEM_A, bank, chan, chunk));
    d.bytes += chunk;
  }
  d.prog.push_back(wait_instr(WAIT_ALL));
  Instr h;
  set_COMMON_OPC(h, OPC_HALT);
  d.prog.push_back(h);
  return d;
}

DiagProgram make_read_bw(uint32_t src, uint32_t total_bytes) { return make_bw(false, src, total_bytes); }

DiagProgram make_write_bw(uint32_t dst, uint32_t total_bytes) { return make_bw(true, dst, total_bytes); }

bool place_program(Ddr &ddr, uint32_t addr, const std::vector<Instr> &prog) {
  return ddr.write(addr, reinterpret_cast<const uint8_t *>(prog.data()), prog.size() * sizeof(Instr));
}

}
