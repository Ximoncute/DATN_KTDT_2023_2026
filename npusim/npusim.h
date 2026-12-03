#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "npu_isa.h"

namespace npu {

struct Ddr {
  uint32_t base = 0x30000000u;
  std::vector<uint8_t> bytes;
  uint8_t *ext = nullptr;
  size_t ext_size = 0;
  size_t size() const { return ext ? ext_size : bytes.size(); }
  uint8_t *data() { return ext ? ext : bytes.data(); }
  const uint8_t *data() const { return ext ? ext : bytes.data(); }
  uint8_t *at(uint32_t addr, uint32_t len);
  const uint8_t *at(uint32_t addr, uint32_t len) const;
  void load(const std::vector<uint8_t> &image);
  bool write(uint32_t addr, const uint8_t *src, size_t len);
  bool read(uint32_t addr, uint8_t *dst, size_t len) const;
};

void io_copy_to(uint8_t *dst, const uint8_t *src, size_t len);
void io_copy_from(uint8_t *dst, const uint8_t *src, size_t len);

struct SimStats {
  uint64_t instructions = 0;
  uint64_t mac_cycles = 0;
  uint64_t ppu_cycles = 0;
  uint64_t dma_rd_bytes = 0;
  uint64_t dma_wr_bytes = 0;
  uint64_t useful_macs = 0;
};

struct SimResult {
  bool ok = false;
  uint32_t err = 0;
  uint32_t pc = 0;
  std::string message;
};

class NpuSim {
 public:
  explicit NpuSim(Ddr &ddr);
  SimResult run(uint32_t prog_addr, uint32_t count);
  const SimStats &stats() const { return stats_; }
  void reset_stats() { stats_ = SimStats(); }
  std::function<void(uint32_t pc, const npu_isa::Instr &)> on_instr;

  static constexpr int kBanks = (int)npu_isa::NUM_BANKS;
  static constexpr int kLanes = (int)npu_isa::COUT_L;
  std::array<std::vector<uint8_t>, kBanks> a, w, p, o;
  std::vector<uint8_t> lut;
  std::array<std::vector<int32_t>, kBanks> acc;

 private:
  struct PendingDma {
    int chan;
    bool store;
    int mem;
    int bank;
    uint32_t ddr_lo;
    uint32_t ddr_hi;
  };
  struct PendingPpu {
    bool active = false;
    int acc_bank = 0;
    int o_bank = 0;
    bool uses_lut = false;
  };

  Ddr &ddr_;
  SimStats stats_;
  std::vector<PendingDma> pending_;
  PendingPpu ppu_;

  void fail(SimResult &r, uint32_t err, const std::string &msg);
  bool check_sram_free(SimResult &r, int mem, int bank, const char *who);
  bool exec_dma(const npu_isa::Instr &ins, bool store, SimResult &r);
  bool exec_compute(const npu_isa::Instr &ins, uint32_t opc, SimResult &r);
  bool exec_eltwise(const npu_isa::Instr &ins, SimResult &r);
  void exec_wait(uint32_t mask);
  bool launch_ppu(SimResult &r, int acc_bank, int o_bank, bool uses_lut);
  std::vector<uint8_t> *sram(int mem, int bank);
};

}
