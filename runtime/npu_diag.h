#pragma once
#include <cstdint>
#include <vector>

#include "npu_isa.h"
#include "npusim.h"

namespace npu {

struct DiagProgram {
  std::vector<npu_isa::Instr> prog;
  uint64_t bytes = 0;
};

constexpr uint32_t kDiagReadChunk = 65536;
constexpr uint32_t kDiagWriteChunk = 8192;

DiagProgram make_read_bw(uint32_t src, uint32_t total_bytes);
DiagProgram make_write_bw(uint32_t dst, uint32_t total_bytes);
bool place_program(Ddr &ddr, uint32_t addr, const std::vector<npu_isa::Instr> &prog);

}
