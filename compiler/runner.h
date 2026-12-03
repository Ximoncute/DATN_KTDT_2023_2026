#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "compiler.h"
#include "npusim.h"

namespace npu {

class Backend {
 public:
  virtual ~Backend() = default;
  virtual bool run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) = 0;
};

class SimBackend : public Backend {
 public:
  bool run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) override;
  SimStats stats;
};

struct RunResult {
  bool ok = false;
  std::string error;
  std::vector<std::vector<int8_t>> values;
};

struct RunOptions {
  bool load_image = true;
  bool read_all = true;
};

RunResult run_compiled(const Model &model, const Compiled &comp, Backend &backend, const std::vector<std::vector<int8_t>> &inputs, Ddr &ddr, const RunOptions &opt = RunOptions());

void write_tensor_dense(Ddr &ddr, const Placement &p, const int8_t *dense);
bool write_tensor_narrow(Ddr &ddr, const Placement &p, const int8_t *dense);
void read_tensor_dense(const Ddr &ddr, const Placement &p, int8_t *dense);

std::vector<int8_t> make_test_input(size_t n, int seed);

}
