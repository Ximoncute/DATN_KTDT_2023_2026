#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "golden.h"
#include "npu_isa.h"
#include "tfl_model.h"

namespace npu {

struct Placement {
  bool valid = false;
  uint32_t addr = 0;
  int h = 1;
  int w = 1;
  int c = 0;
  int cb = 0;
  int32_t zero_point = 0;
  uint32_t bytes() const { return (uint32_t)cb * h * w * 16; }
};

struct LayerInfo {
  std::string name;
  std::vector<int> ops;
  int out_tensor = -1;
  uint32_t first_instr = 0;
  uint32_t instr_count = 0;
  uint64_t macs = 0;
  uint64_t ideal_cycles = 0;
  uint64_t dma_bytes = 0;
  int step = -1;
};

struct Step {
  bool npu = false;
  int op = -1;
  uint32_t prog_addr = 0;
  uint32_t instr_count = 0;
  std::vector<int> layers;
};

struct CompileOptions {
  uint32_t ddr_base = 0x30000000u;
  bool layer_per_step = false;
};

struct Compiled {
  uint32_t ddr_base = 0;
  std::vector<uint8_t> image;
  std::vector<Placement> place;
  std::vector<Step> steps;
  std::vector<LayerInfo> layers;
  std::vector<bool> npu_tensor;
  uint32_t program_bytes = 0;
  uint32_t const_bytes = 0;
  uint32_t arena_bytes = 0;
};

Compiled compile_model(const Model &model, const CompileOptions &opt = CompileOptions());

void dense_to_blocked(const Placement &p, const int8_t *dense, uint8_t *blocked);
void blocked_to_dense(const Placement &p, const uint8_t *blocked, int8_t *dense);
void pack_lanes(const Placement &p, const int8_t *dense, int cb, size_t px0, size_t n, uint8_t *out);
void unpack_lanes(const Placement &p, const uint8_t *in, int cb, size_t px0, size_t n, int8_t *dense);

}
