#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "runner.h"

namespace npu {

constexpr uint32_t kLwBridgeBase = 0xFF200000u;
constexpr uint32_t kNpuCsrBase = 0xFF200000u;
constexpr uint32_t kFpgaMgrBase = 0xFF706000u;
constexpr uint32_t kRstMgrBase = 0xFFD05000u;
constexpr uint32_t kRstMgrBrgModRst = 0x1Cu;
constexpr uint32_t kNpuDdrBase = 0x30000000u;
constexpr size_t kNpuDdrBytes = 0x10000000u;

class PhysMap {
 public:
  PhysMap() = default;
  PhysMap(const PhysMap &) = delete;
  PhysMap &operator=(const PhysMap &) = delete;
  ~PhysMap();
  bool open(uint32_t phys, size_t len, std::string &err);
  uint8_t *ptr() const { return ptr_; }
  size_t size() const { return len_; }
  uint32_t rd32(uint32_t off) const { return *reinterpret_cast<volatile uint32_t *>(ptr_ + off); }
  void wr32(uint32_t off, uint32_t v) const { *reinterpret_cast<volatile uint32_t *>(ptr_ + off) = v; }

 private:
  int fd_ = -1;
  void *map_ = nullptr;
  size_t map_len_ = 0;
  uint8_t *ptr_ = nullptr;
  size_t len_ = 0;
};

struct HpsInfo {
  uint32_t fpgamgr_stat = 0;
  uint32_t brgmodrst = 0;
  bool fpga_user_mode() const { return (fpgamgr_stat & 7u) == 4u; }
  bool h2f_in_reset() const { return brgmodrst & 1u; }
  bool lw_in_reset() const { return brgmodrst & 2u; }
  bool f2h_in_reset() const { return brgmodrst & 4u; }
  std::string text() const;
};

bool read_hps_info(HpsInfo &info, std::string &err);

constexpr const char *kFpgaBootMarker = "/root/npu/fpga_boot_id";
bool fpga_loaded_this_boot(std::string &err);

struct BoardStats {
  uint64_t cycles = 0;
  uint64_t mac_busy = 0;
  uint64_t ppu_busy = 0;
  uint64_t stall_dma = 0;
  uint64_t stall_ppu = 0;
  uint64_t rd_bytes = 0;
  uint64_t wr_bytes = 0;
  uint64_t programs = 0;
  double wall_ms = 0;
};

class BoardNpu {
 public:
  bool open(std::string &err, bool require_bridges = true);
  uint32_t rd(uint32_t off) const { return csr_.rd32(off); }
  void wr(uint32_t off, uint32_t v) const { csr_.wr32(off, v); }
  Ddr &ddr() { return ddr_; }
  Ddr view(uint32_t base, size_t size) const {
    Ddr d;
    d.base = base;
    d.ext = ddr_.ext + (base - ddr_.base);
    d.ext_size = size;
    return d;
  }
  bool run(uint32_t prog_addr, uint32_t count, double timeout_ms, BoardStats &stats, std::string &err);

 private:
  PhysMap csr_;
  PhysMap mem_;
  Ddr ddr_;
};

class BoardBackend : public Backend {
 public:
  explicit BoardBackend(BoardNpu &npu) : npu_(npu) {}
  bool run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) override;
  BoardStats stats;
  double timeout_ms = 20000.0;

 private:
  BoardNpu &npu_;
};

class BoardCheckedBackend : public Backend {
 public:
  explicit BoardCheckedBackend(BoardBackend &hw) : hw_(hw) {}
  bool run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) override;
  SimBackend sim;
  int programs = 0;
  int mismatched_programs = 0;
  uint32_t image_bytes = 0;

 private:
  BoardBackend &hw_;
};

double now_ms();

}
