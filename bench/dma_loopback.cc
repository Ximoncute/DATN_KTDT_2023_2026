#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "npu_board.h"
#include "npu_diag.h"
#include "npu_isa.h"
#include "tee_log.h"

using namespace npu;
using namespace npu_isa;

static uint64_t pattern(uint64_t i) {
  uint64_t x = i * 0x9E3779B97F4A7C15ull + 0x1234567ull;
  x ^= x >> 29;
  return x;
}

static double mbps(size_t bytes, double ms) { return ms > 0 ? bytes / 1e3 / ms : 0.0; }

static int cpu_mode(TeeLog &log) {
  std::string err;
  const size_t test_bytes = 64u << 20;
  PhysMap mem;
  if (!mem.open(kNpuDdrBase, test_bytes, err)) {
    log.printf("dma_loopback cpu FAIL: %s\n", err.c_str());
    return 1;
  }
  volatile uint64_t *p64 = reinterpret_cast<volatile uint64_t *>(mem.ptr());
  volatile uint32_t *p32 = reinterpret_cast<volatile uint32_t *>(mem.ptr());
  volatile uint8_t *p8 = mem.ptr();
  const size_t n64 = test_bytes / 8;
  double t0 = now_ms();
  for (size_t i = 0; i < n64; ++i) p64[i] = pattern(i);
  double t1 = now_ms();
  size_t bad = 0;
  for (size_t i = 0; i < n64; ++i)
    if (p64[i] != pattern(i)) ++bad;
  double t2 = now_ms();
  log.printf("devmem 0x%08x %zu MB pattern: %zu bad words of %zu\n", kNpuDdrBase, test_bytes >> 20, bad, n64);
  log.printf("uncached write u64: %.1f MB/s, read u64: %.1f MB/s\n", mbps(test_bytes, t1 - t0), mbps(test_bytes, t2 - t1));
  const size_t small = 4u << 20;
  t0 = now_ms();
  for (size_t i = 0; i < small / 4; ++i) p32[i] = (uint32_t)i;
  t1 = now_ms();
  uint32_t acc = 0;
  for (size_t i = 0; i < small / 4; ++i) acc += p32[i];
  t2 = now_ms();
  log.printf("uncached write u32: %.1f MB/s, read u32: %.1f MB/s\n", mbps(small, t1 - t0), mbps(small, t2 - t1));
  const size_t tiny = 1u << 20;
  t0 = now_ms();
  for (size_t i = 0; i < tiny; ++i) p8[i] = (uint8_t)i;
  t1 = now_ms();
  for (size_t i = 0; i < tiny; ++i) acc += p8[i];
  t2 = now_ms();
  log.printf("uncached write u8: %.1f MB/s, read u8: %.1f MB/s\n", mbps(tiny, t1 - t0), mbps(tiny, t2 - t1));
  std::vector<uint8_t> host(16u << 20, 1), host2(16u << 20, 0);
  t0 = now_ms();
  io_copy_to(mem.ptr(), host.data(), host.size());
  t1 = now_ms();
  io_copy_from(host2.data(), mem.ptr(), host2.size());
  t2 = now_ms();
  log.printf("io_copy_to: %.1f MB/s, io_copy_from: %.1f MB/s, data %s\n", mbps(host.size(), t1 - t0), mbps(host.size(), t2 - t1), host == host2 ? "ok" : "WRONG");
#if defined(__ARM_NEON)
  {
    const size_t nb = host.size() / 16;
    double a0 = now_ms();
    for (size_t i = 0; i < nb; ++i) vst1q_u8(mem.ptr() + 16 * i, vld1q_u8(host.data() + 16 * i));
    double a1 = now_ms();
    for (size_t i = 0; i < nb; ++i) vst1q_u8(host2.data() + 16 * i, vld1q_u8(mem.ptr() + 16 * i));
    double a2 = now_ms();
    uint8_t *d = mem.ptr();
    double b0 = now_ms();
    for (size_t i = 0; i < nb / 4; ++i) {
      const uint8x16x4_t v = vld4q_u8(host.data() + 64 * i);
      vst4q_u8(d + 64 * i, v);
    }
    double b1 = now_ms();
    log.printf("neon 128-bit store: %.1f MB/s, load: %.1f MB/s, data %s; vst4 64 B: %.1f MB/s\n", mbps(host.size(), a1 - a0), mbps(host.size(), a2 - a1),
               host == host2 ? "ok" : "WRONG", mbps(host.size(), b1 - b0));
  }
#endif
  t0 = now_ms();
  for (int r = 0; r < 4; ++r) std::memcpy(host2.data(), host.data(), host.size());
  t1 = now_ms();
  log.printf("cached RAM memcpy: %.1f MB/s (x%u)\n", mbps(host.size() * 4, t1 - t0), acc & 1u);
  const bool okall = bad == 0 && host == host2;
  log.printf("dma_loopback cpu %s\n", okall ? "PASS" : "FAIL");
  return okall ? 0 : 1;
}

static int npu_mode(TeeLog &log, double mhz) {
  std::string err;
  BoardNpu npu;
  if (!npu.open(err)) {
    log.printf("dma_loopback npu FAIL: %s\n", err.c_str());
    return 1;
  }
  Ddr &ddr = npu.ddr();
  const uint32_t src = kNpuDdrBase + 0x01000000u;
  const uint32_t dst = kNpuDdrBase + 0x02000000u;
  const uint32_t prog = kNpuDdrBase + 0x0F000000u;
  const uint32_t total = 16u << 20;
  int fails = 0;
  {
    std::vector<uint8_t> buf(total);
    for (uint32_t i = 0; i < total; ++i) buf[i] = (uint8_t)(i * 13 + (i >> 9));
    ddr.write(src, buf.data(), buf.size());
    const DiagProgram d = make_read_bw(src, total);
    place_program(ddr, prog, d.prog);
    BoardStats s;
    if (!npu.run(prog, (uint32_t)d.prog.size(), 10000.0, s, err)) {
      log.printf("read test FAIL: %s\n", err.c_str());
      ++fails;
    } else {
      const bool ok = s.rd_bytes == d.bytes + d.prog.size() * INSTR_BYTES || s.rd_bytes == d.bytes;
      log.printf("read  %llu B: cycles %llu, %.3f B/cycle, wall %.3f ms, %.1f MB/s wall, clock estimate %.1f MHz, DMA_RD_BYTES %llu %s, stall_dma %llu\n",
                 (unsigned long long)d.bytes, (unsigned long long)s.cycles, (double)d.bytes / s.cycles, s.wall_ms, mbps(d.bytes, s.wall_ms), s.cycles / (s.wall_ms * 1e3),
                 (unsigned long long)s.rd_bytes, ok ? "ok" : "UNEXPECTED", (unsigned long long)s.stall_dma);
      if (mhz > 0) log.printf("read  at %.1f MHz: %.1f MB/s from cycles\n", mhz, (double)d.bytes / s.cycles * mhz);
    }
  }
  {
    std::vector<uint8_t> fill(total, 0xA5);
    ddr.write(dst, fill.data(), fill.size());
    const DiagProgram d = make_write_bw(dst, total);
    place_program(ddr, prog, d.prog);
    BoardStats s;
    if (!npu.run(prog, (uint32_t)d.prog.size(), 10000.0, s, err)) {
      log.printf("write test FAIL: %s\n", err.c_str());
      ++fails;
    } else {
      std::vector<uint8_t> got(total);
      ddr.read(dst, got.data(), got.size());
      const uint32_t chunks = total / kDiagWriteChunk;
      uint32_t untouched = 0, differ = 0;
      for (uint32_t k = 0; k < chunks; ++k) {
        const uint8_t *c = &got[(size_t)k * kDiagWriteChunk];
        if (std::all_of(c, c + kDiagWriteChunk, [](uint8_t v) { return v == 0xA5; })) ++untouched;
        if (std::memcmp(c, &got[(size_t)(k & 1u) * kDiagWriteChunk], kDiagWriteChunk) != 0) ++differ;
      }
      log.printf("write %llu B: cycles %llu, %.3f B/cycle, wall %.3f ms, %.1f MB/s wall, DMA_WR_BYTES %llu, chunks untouched %u, chunks differing from bank copy %u\n",
                 (unsigned long long)d.bytes, (unsigned long long)s.cycles, (double)d.bytes / s.cycles, s.wall_ms, mbps(d.bytes, s.wall_ms), (unsigned long long)s.wr_bytes,
                 untouched, differ);
      if (mhz > 0) log.printf("write at %.1f MHz: %.1f MB/s from cycles\n", mhz, (double)d.bytes / s.cycles * mhz);
      if (s.wr_bytes != d.bytes || differ) ++fails;
    }
  }
  log.printf("dma_loopback npu %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: dma_loopback <cpu|npu> <log> [mhz]\n");
    return 2;
  }
  TeeLog log(argv[2]);
  const std::string mode = argv[1];
  const double mhz = argc > 3 ? std::atof(argv[3]) : 0.0;
  if (mode == "cpu") return cpu_mode(log);
  if (mode == "npu") return npu_mode(log, mhz);
  std::fprintf(stderr, "unknown mode\n");
  return 2;
}
