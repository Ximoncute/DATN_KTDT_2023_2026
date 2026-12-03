#include <cstdio>
#include <string>

#include "npu_board.h"
#include "npu_isa.h"
#include "tee_log.h"

using namespace npu;
using namespace npu_isa;

int main(int argc, char **argv) {
  TeeLog log(argc > 1 ? argv[1] : nullptr);
  std::string err;
  HpsInfo info;
  if (!read_hps_info(info, err)) {
    log.printf("npu_probe FAIL: %s\n", err.c_str());
    return 1;
  }
  log.printf("hps: %s\n", info.text().c_str());
  if (!info.fpga_user_mode() || info.lw_in_reset()) {
    log.printf("npu_probe SKIP: FPGA not in user mode or LW bridge in reset, CSR not read\n");
    return 3;
  }
  if (!fpga_loaded_this_boot(err)) {
    log.printf("npu_probe SKIP: %s\n", err.c_str());
    return 3;
  }
  PhysMap csr;
  if (!csr.open(kNpuCsrBase, 4096, err)) {
    log.printf("npu_probe FAIL: %s\n", err.c_str());
    return 1;
  }
  static const struct {
    const char *name;
    uint32_t off;
  } regs[] = {{"ID", CSR_ID},
              {"VERSION", CSR_VERSION},
              {"CONFIG", CSR_CONFIG},
              {"CTRL", CSR_CTRL},
              {"STATUS", CSR_STATUS},
              {"PROG_BASE", CSR_PROG_BASE},
              {"PROG_COUNT", CSR_PROG_COUNT},
              {"PC", CSR_PC},
              {"ERR_CODE", CSR_ERR_CODE},
              {"CYCLES_LO", CSR_CYCLES_LO},
              {"CYCLES_HI", CSR_CYCLES_HI},
              {"MAC_BUSY", CSR_MAC_BUSY},
              {"DMA_RD_BYTES", CSR_DMA_RD_BYTES},
              {"DMA_WR_BYTES", CSR_DMA_WR_BYTES},
              {"STALL_DMA", CSR_STALL_DMA},
              {"TRACE_BASE", CSR_TRACE_BASE},
              {"PPU_BUSY", CSR_PPU_BUSY},
              {"STALL_PPU", CSR_STALL_PPU}};
  for (const auto &r : regs) log.printf("csr %-13s 0x%02x = 0x%08x\n", r.name, r.off, csr.rd32(r.off));
  int fails = 0;
  const uint32_t id = csr.rd32(CSR_ID);
  const uint32_t ver = csr.rd32(CSR_VERSION);
  const uint32_t cfg = csr.rd32(CSR_CONFIG);
  const uint32_t want_cfg = ((A_BANK_BYTES / 1024u) << 24) | ((ACC_DEPTH / 16u) << 16) | (COUT_L << 8) | CIN_L;
  log.printf("ID '%c%c%c%c' %s\n", (char)(id >> 24), (char)(id >> 16), (char)(id >> 8), (char)id, id == NPU_ID ? "ok" : "WRONG");
  fails += id != NPU_ID;
  log.printf("VERSION 0x%08x %s\n", ver, ver == NPU_VERSION ? "ok" : "WRONG");
  fails += ver != NPU_VERSION;
  log.printf("CONFIG 0x%08x expected 0x%08x %s\n", cfg, want_cfg, cfg == want_cfg ? "ok" : "WRONG");
  fails += cfg != want_cfg;
  const uint32_t pats[] = {0x30000000u, 0x3ffffff0u, 0x0u, 0x35a5a5a0u};
  for (uint32_t p : pats) {
    csr.wr32(CSR_PROG_BASE, p);
    const uint32_t back = csr.rd32(CSR_PROG_BASE);
    if (back != p) {
      log.printf("PROG_BASE write 0x%08x read 0x%08x WRONG\n", p, back);
      ++fails;
    }
  }
  csr.wr32(CSR_PROG_BASE, 0);
  const double t0 = now_ms();
  const int n = 100000;
  uint32_t acc = 0;
  for (int i = 0; i < n; ++i) acc += csr.rd32(CSR_STATUS);
  const double t1 = now_ms();
  log.printf("csr read latency %.3f us (%d reads, x%u)\n", (t1 - t0) * 1000.0 / n, n, acc & 1u);
  log.printf("npu_probe %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
