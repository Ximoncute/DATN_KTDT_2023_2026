#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "compiler.h"
#include "runner.h"
#include "tensorflow/lite/core/c/common.h"

namespace npu {

struct DelegateStats {
  uint64_t evals = 0;
  uint64_t programs = 0;
  double write_ms = 0;
  double run_ms = 0;
  double read_ms = 0;
};

struct DelegateContext {
  const Model *model = nullptr;
  const Compiled *comp = nullptr;
  Backend *backend = nullptr;
  Ddr *ddr = nullptr;
  std::vector<int> op_step;
  int partitions = 0;
  int delegated_ops = 0;
  std::string error;
  DelegateStats stats;
};

void prepare_delegate_context(DelegateContext &dc, const Model &model, const Compiled &comp, Backend &backend, Ddr &ddr);
TfLiteDelegate *create_npu_delegate(DelegateContext *dc);
void delete_npu_delegate(TfLiteDelegate *d);

}
