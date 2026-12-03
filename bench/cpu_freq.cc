#include <sched.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "npu_board.h"
#include "tee_log.h"

using namespace npu;

#if defined(__thumb__)
#define BNE_BACK "bne.w 1b\n"
#else
#define BNE_BACK "bne 1b\n"
#endif

__attribute__((noinline)) static uint32_t chain64(uint32_t x, uint32_t n) {
#if defined(__arm__)
  asm volatile(
      "1:\n"
      ".rept 64\n"
      "add %0, %0, #1\n"
      ".endr\n"
      "subs %1, %1, #1\n"
      BNE_BACK
      : "+r"(x), "+r"(n)
      :
      : "cc");
#else
  for (uint32_t i = 0; i < n * 64; ++i) x = x * 3 + 1;
#endif
  return x;
}

__attribute__((noinline)) static uint32_t chain512(uint32_t x, uint32_t n) {
#if defined(__arm__)
  asm volatile(
      "1:\n"
      ".rept 512\n"
      "add %0, %0, #1\n"
      ".endr\n"
      "subs %1, %1, #1\n"
      BNE_BACK
      : "+r"(x), "+r"(n)
      :
      : "cc");
#else
  for (uint32_t i = 0; i < n * 512; ++i) x = x * 3 + 1;
#endif
  return x;
}

static bool pin(int cpu) {
  cpu_set_t s;
  CPU_ZERO(&s);
  CPU_SET(cpu, &s);
  return sched_setaffinity(0, sizeof(s), &s) == 0;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: cpu_freq <log>\n");
    return 2;
  }
  TeeLog log(argv[1]);
  log.printf("method 1: dependent ADD chain (each ADD needs the previous result, 1 ADD per cycle at best), wall time from steady clock\n");
  double best = 0;
  for (int cpu = 0; cpu < 2; ++cpu) {
    const bool ok = pin(cpu);
    for (int block : {64, 512}) {
      const uint32_t adds = 1u << 30;
      const uint32_t iters = adds / (uint32_t)block;
      std::vector<double> f;
      uint32_t sink = 0;
      for (int r = 0; r < 5; ++r) {
        const double t0 = now_ms();
        sink += block == 64 ? chain64(r, iters) : chain512(r, iters);
        const double ms = now_ms() - t0;
        f.push_back((double)iters * block / (ms * 1e3));
      }
      double mx = 0, mn = 1e18;
      for (double v : f) mx = std::max(mx, v), mn = std::min(mn, v);
      best = std::max(best, mx);
      log.printf("  cpu %d%s, %3d ADD per loop: %.1f .. %.1f MHz over 5 runs of %u ADD (x%u)\n", cpu, ok ? "" : " (affinity failed)", block, mn, mx, adds, sink & 1u);
    }
  }
  log.printf("method 1 result: %.1f MHz (lower bound: loop branch and timer overhead only lower it)\n", best);
  log.printf("method 2: Linux clock driver (reads HPS Clock Manager registers), /sys/kernel/debug/clk/clk_summary\n");
  std::ifstream cs("/sys/kernel/debug/clk/clk_summary");
  std::string line;
  bool found = false;
  while (std::getline(cs, line))
    if (line.find("main_pll ") != std::string::npos || line.find("mpuclk ") != std::string::npos || line.find(" osc1 ") != std::string::npos) {
      log.printf("  %s\n", line.c_str());
      found = true;
    }
  if (!found) log.printf("  clk_summary not readable (debugfs not mounted?)\n");
  PhysMap cm;
  std::string err;
  if (cm.open(0xFFD04000u, 4096, err)) {
    log.printf("method 2 raw Clock Manager registers (read only): bypass 0x%08x, mainpll vco 0x%08x, mainpll mpuclk 0x%08x, alt mpuclk 0x%08x\n", cm.rd32(0x04), cm.rd32(0x40),
               cm.rd32(0x48), cm.rd32(0xE0));
  } else {
    log.printf("Clock Manager not mapped: %s\n", err.c_str());
  }
  return 0;
}
