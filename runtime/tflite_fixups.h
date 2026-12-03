#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

#include "tensorflow/lite/schema/schema_generated.h"

namespace npu {

inline int fix_quantized_dimension(std::vector<char> &buf) {
  const tflite::Model *model = tflite::GetModel(buf.data());
  int fixed = 0;
  for (const auto *sg : *model->subgraphs()) {
    for (const auto *t : *sg->tensors()) {
      const auto *q = t->quantization();
      const int rank = t->shape() ? (int)t->shape()->size() : 0;
      if (!q || rank == 0 || q->quantized_dimension() < rank) continue;
      const uint8_t *field = reinterpret_cast<const flatbuffers::Table *>(q)->GetAddressOf(tflite::QuantizationParameters::VT_QUANTIZED_DIMENSION);
      if (!field) continue;
      const int32_t zero = 0;
      std::memcpy(const_cast<uint8_t *>(field), &zero, sizeof(zero));
      ++fixed;
    }
  }
  return fixed;
}

}
