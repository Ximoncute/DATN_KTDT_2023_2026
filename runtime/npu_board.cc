#include "npu_board.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <vector>

#include "npu_isa.h"

namespace npu {

using namespace npu_isa;

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

PhysMap::~PhysMap() {
  if (map_) munmap(map_, map_len_);
  if (fd_ >= 0) close(fd_);
}

bool PhysMap::open(uint32_t phys, size_t len, std::string &err) {
  fd_ = ::open("/dev/mem", O_RDWR | O_SYNC);
  if (fd_ < 0) {
    err = std::string("open /dev/mem: ") + std::strerror(errno);
    return false;
  }
  const uint32_t page = (uint32_t)sysconf(_SC_PAGESIZE);
  const uint32_t aligned = phys & ~(page - 1);
  map_len_ = len + (phys - aligned);
  map_ = mmap(nullptr, map_len_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, aligned);
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    char buf[96];
    std::snprintf(buf, sizeof(buf), "mmap 0x%08x+0x%zx: ", phys, len);
    err = buf + std::string(std::strerror(errno));
    return false;
  }
  ptr_ = static_cast<uint8_t *>(map_) + (phys - aligned);
  len_ = len;
  return true;
}

std::string HpsInfo::text() const {
  static const char *modes[] = {"power-off", "reset", "configuring", "init", "user", "unknown", "unknown", "unknown"};
  char buf[256];
  std::snprintf(buf, sizeof(buf), "fpgamgr stat 0x%08x mode %s; brgmodrst 0x%08x h2f %s lwh2f %s f2h %s", fpgamgr_stat, modes[fpgamgr_stat & 7u], brgmodrst,
                h2f_in_reset() ? "RESET" : "on", lw_in_reset() ? "RESET" : "on", f2h_in_reset() ? "RESET" : "on");
  return buf;
}

bool read_hps_info(HpsInfo &info, std::string &err) {
  PhysMap fm, rm;
  if (!fm.open(kFpgaMgrBase, 4096, err) || !rm.open(kRstMgrBase, 4096, err)) return false;
  info.fpgamgr_stat = fm.rd32(0);
  info.brgmodrst = rm.rd32(kRstMgrBrgModRst);
  return true;
}

static std::string first_line(const char *path) {
  std::FILE *f = std::fopen(path, "r");
  if (!f) return "";
  char buf[128] = {0};
  if (!std::fgets(buf, sizeof(buf), f)) buf[0] = 0;
  std::fclose(f);
  std::string s(buf);
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  return s;
}

bool fpga_loaded_this_boot(std::string &err) {
  const std::string now = first_line("/proc/sys/kernel/random/boot_id");
  const std::string mark = first_line(kFpgaBootMarker);
  if (now.empty()) {
    err = "cannot read /proc/sys/kernel/random/boot_id";
    return false;
  }
  if (mark != now) {
    err = std::string("FPGA not loaded by board-fpga since this boot (") + kFpgaBootMarker + " = '" + mark + "', boot_id '" + now +
          "'); NPU CSR not touched, run make board-fpga";
    return false;
  }
  return true;
}

bool BoardNpu::open(std::string &err, bool require_bridges) {
  HpsInfo info;
  if (!read_hps_info(info, err)) return false;
  if (require_bridges && (!info.fpga_user_mode() || info.lw_in_reset() || info.f2h_in_reset())) {
    err = "FPGA/bridge not ready: " + info.text();
    return false;
  }
  if (require_bridges && !fpga_loaded_this_boot(err)) return false;
  if (!csr_.open(kNpuCsrBase, 4096, err)) return false;
  if (!mem_.open(kNpuDdrBase, kNpuDdrBytes, err)) return false;
  ddr_.base = kNpuDdrBase;
  ddr_.ext = mem_.ptr();
  ddr_.ext_size = mem_.size();
  const uint32_t id = rd(CSR_ID);
  if (id != NPU_ID) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "CSR ID 0x%08x, expected 0x%08x", id, (uint32_t)NPU_ID);
    err = buf;
    return false;
  }
  return true;
}

bool BoardNpu::run(uint32_t prog_addr, uint32_t count, double timeout_ms, BoardStats &stats, std::string &err) {
  if (rd(CSR_STATUS) & STATUS_BUSY) {
    err = "NPU busy before START";
    return false;
  }
  __sync_synchronize();
  wr(CSR_PROG_BASE, prog_addr);
  wr(CSR_PROG_COUNT, count);
  const double t0 = now_ms();
  wr(CSR_CTRL, CTRL_START);
  uint32_t st = 0;
  while (true) {
    st = rd(CSR_STATUS);
    if (!(st & STATUS_BUSY) && (st & (STATUS_DONE | STATUS_ERROR))) break;
    if (now_ms() - t0 > timeout_ms) {
      std::ostringstream o;
      o << "NPU timeout, status 0x" << std::hex << st << std::dec << " pc " << rd(CSR_PC);
      err = o.str();
      wr(CSR_CTRL, CTRL_SOFT_RESET);
      return false;
    }
  }
  stats.wall_ms += now_ms() - t0;
  __sync_synchronize();
  stats.cycles += (uint64_t)rd(CSR_CYCLES_LO) | ((uint64_t)rd(CSR_CYCLES_HI) << 32);
  stats.mac_busy += rd(CSR_MAC_BUSY);
  stats.ppu_busy += rd(CSR_PPU_BUSY);
  stats.stall_dma += rd(CSR_STALL_DMA);
  stats.stall_ppu += rd(CSR_STALL_PPU);
  stats.rd_bytes += rd(CSR_DMA_RD_BYTES);
  stats.wr_bytes += rd(CSR_DMA_WR_BYTES);
  ++stats.programs;
  if (st & STATUS_ERROR) {
    std::ostringstream o;
    o << "NPU error code " << rd(CSR_ERR_CODE) << " at pc " << rd(CSR_PC);
    err = o.str();
    return false;
  }
  return true;
}

bool BoardBackend::run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) {
  const Ddr &win = npu_.ddr();
  if (!ddr.ext || ddr.ext < win.ext || ddr.ext + ddr.ext_size > win.ext + win.ext_size || ddr.base - win.base != (uint32_t)(ddr.ext - win.ext)) {
    err = "BoardBackend needs a view inside the device DDR window";
    return false;
  }
  return npu_.run(prog_addr, count, timeout_ms, stats, err);
}

bool BoardCheckedBackend::run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) {
  const size_t n = image_bytes ? image_bytes : ddr.size();
  Ddr ref;
  ref.base = ddr.base;
  ref.bytes.resize(n);
  io_copy_from(ref.bytes.data(), ddr.data(), n);
  if (!sim.run_program(ref, prog_addr, count, err)) return false;
  if (!hw_.run_program(ddr, prog_addr, count, err)) return false;
  ++programs;
  std::vector<uint8_t> got(n);
  io_copy_from(got.data(), ddr.data(), n);
  if (got != ref.bytes) {
    size_t first = 0, diff = 0;
    for (size_t i = 0; i < n; ++i)
      if (got[i] != ref.bytes[i]) {
        if (!diff) first = i;
        ++diff;
      }
    std::ostringstream o;
    o << "board DDR differs from npusim: " << diff << " bytes, first at 0x" << std::hex << (ddr.base + first) << std::dec << " (npusim " << (int)(int8_t)ref.bytes[first]
      << " board " << (int)(int8_t)got[first] << ")";
    err = o.str();
    ++mismatched_programs;
    return false;
  }
  return true;
}

}
