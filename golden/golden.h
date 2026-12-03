#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "tfl_model.h"

namespace golden {

using npu::OpKind;

struct OpPlan {
  OpKind kind = OpKind::Unknown;
  int op_index = -1;
  int in = -1;
  int in2 = -1;
  int out = -1;
  std::vector<int> concat_inputs;
  int ih = 0, iw = 0, ic = 0;
  int oh = 0, ow = 0, oc = 0;
  int kh = 1, kw = 1, sy = 1, sx = 1, dy = 1, dx = 1;
  int pad_t = 0, pad_l = 0;
  int32_t in_zp = 0, out_zp = 0;
  int32_t act_min = -128, act_max = 127;
  std::vector<int8_t> weights;
  std::vector<int32_t> bias;
  std::vector<int32_t> bias_fold;
  std::vector<int32_t> mult;
  std::vector<int32_t> shift;
  int32_t in1_offset = 0, in2_offset = 0, left_shift = 0;
  int32_t m1 = 0, s1 = 0, m2 = 0, s2 = 0, mo = 0, so = 0;
  bool use_lut = false;
  std::array<int8_t, 256> lut{};
  int up_shift = 0;
  int32_t softmax_multiplier = 0;
  int32_t softmax_left_shift = 0;
  int32_t softmax_diff_min = 0;
  int rows = 0;
  int depth = 0;
  size_t out_elements = 0;
  std::vector<size_t> concat_sizes;
};

OpPlan prepare_op(const npu::Model &model, int op_index);

void quantize_multiplier(double real, int32_t *mult, int *shift);
void quantize_multiplier_smaller_than_one_exp(double real, int32_t *mult, int *shift);
int32_t mbqm(int32_t x, int32_t mult, int shift);
std::array<int8_t, 256> leaky_relu_lut(float in_scale, int32_t in_zp, float out_scale, int32_t out_zp, float alpha);
std::array<int8_t, 256> identity_lut();

void conv_npu(const OpPlan &p, const int8_t *in, int8_t *out);
void dwconv_npu(const OpPlan &p, const int8_t *in, int8_t *out);
void maxpool_npu(const OpPlan &p, const int8_t *in, int8_t *out);
void add_npu(const OpPlan &p, const int8_t *in1, const int8_t *in2, int8_t *out);
void lut_npu(const OpPlan &p, const int8_t *in, int8_t *out, size_t n);
void resize_npu(const OpPlan &p, const int8_t *in, int8_t *out);
void concat_npu(const OpPlan &p, const std::vector<const int8_t *> &ins, int8_t *out);
void avgpool_cpu(const OpPlan &p, const int8_t *in, int8_t *out);
void softmax_cpu(const OpPlan &p, const int8_t *in, int8_t *out);

void run_op(const npu::Model &model, const OpPlan &plan, std::vector<std::vector<int8_t>> &values);
std::vector<std::vector<int8_t>> run_model(const npu::Model &model, const std::vector<std::vector<int8_t>> &inputs);

}
