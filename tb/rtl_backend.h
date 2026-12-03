#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "runner.h"

class Vnpu_top;

namespace npu {

struct DdrTiming {
  int read_latency = 24;
  int write_latency = 16;
  int max_reads = 32;
  int read_beat_period = 1;
  int write_beat_period = 1;
  int stall_percent = 0;
  uint32_t seed = 1;
  bool trace = false;
};

struct RtlStats {
  uint64_t cycles = 0;
  uint64_t mac_busy = 0;
  uint64_t ppu_busy = 0;
  uint64_t stall_dma = 0;
  uint64_t stall_ppu = 0;
  uint64_t rd_bytes = 0;
  uint64_t wr_bytes = 0;
  uint64_t programs = 0;
};

class RtlBackend : public Backend {
 public:
  explicit RtlBackend(const DdrTiming &timing);
  ~RtlBackend() override;
  bool run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) override;
  RtlStats stats;
  uint64_t max_cycles = 400000000ull;
  std::function<void(uint64_t)> on_eval;
  Vnpu_top *model();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class CheckedBackend : public Backend {
 public:
  explicit CheckedBackend(RtlBackend &rtl) : rtl_(rtl) {}
  bool run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) override;
  SimBackend sim;
  int mismatched_programs = 0;
  Ddr last_ref;
  Ddr last_rtl;

 private:
  RtlBackend &rtl_;
};

}
