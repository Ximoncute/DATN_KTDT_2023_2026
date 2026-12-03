#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "golden.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/conv.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/depthwise_conv.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/pooling.h"
#include "tensorflow/lite/kernels/internal/reference/leaky_relu.h"
#include "tensorflow/lite/kernels/internal/reference/resize_nearest_neighbor.h"
#include "tensorflow/lite/kernels/padding.h"

using golden::OpPlan;

static std::mt19937 rng(12345);

static int rnd(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }
static float rndf(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); }

static std::vector<int8_t> rand_i8(size_t n, int lo = -128, int hi = 127) {
  std::vector<int8_t> v(n);
  for (auto &x : v) x = (int8_t)rnd(lo, hi);
  return v;
}

static void act_range(int kind, float scale, int zp, int32_t *mn, int32_t *mx) {
  auto q = [&](float f) { return zp + (int32_t)tflite::TfLiteRound(f / scale); };
  *mn = -128;
  *mx = 127;
  if (kind == 1) *mn = std::max(-128, q(0.0f));
  if (kind == 2) {
    *mn = std::max(-128, q(0.0f));
    *mx = std::min(127, q(6.0f));
  }
}

static void setup_geometry(OpPlan &p, bool same) {
  int oh = 0, ow = 0;
  const TfLitePaddingValues pad = tflite::ComputePaddingHeightWidth(p.sy, p.sx, p.dy, p.dx, p.ih, p.iw, p.kh, p.kw, same ? kTfLitePaddingSame : kTfLitePaddingValid, &oh, &ow);
  p.oh = oh;
  p.ow = ow;
  p.pad_t = pad.height;
  p.pad_l = pad.width;
}

static bool conv_case(bool depthwise, int index) {
  OpPlan p;
  p.ih = rnd(1, 14);
  p.iw = rnd(1, 14);
  p.ic = depthwise ? rnd(1, 48) : rnd(1, 40);
  p.oc = depthwise ? p.ic : rnd(1, 40);
  p.kh = rnd(1, 5);
  p.kw = rnd(1, 5);
  p.sy = rnd(1, 3);
  p.sx = rnd(1, 3);
  p.dy = rnd(1, 2);
  p.dx = rnd(1, 2);
  const bool same = rnd(0, 1);
  if (!same && (p.ih < (p.kh - 1) * p.dy + 1 || p.iw < (p.kw - 1) * p.dx + 1)) return true;
  setup_geometry(p, same);
  if (p.oh <= 0 || p.ow <= 0) return true;
  p.in_zp = rnd(-128, 127);
  p.out_zp = rnd(-128, 127);
  const float in_scale = rndf(0.002f, 0.1f);
  const float out_scale = rndf(0.01f, 0.5f);
  act_range(rnd(0, 2), out_scale, p.out_zp, &p.act_min, &p.act_max);
  if (p.act_min > p.act_max) return true;
  const size_t wn = depthwise ? (size_t)p.kh * p.kw * p.oc : (size_t)p.oc * p.kh * p.kw * p.ic;
  p.weights = rand_i8(wn, -127, 127);
  p.bias.resize(p.oc);
  p.mult.resize(p.oc);
  p.shift.resize(p.oc);
  p.bias_fold.resize(p.oc);
  for (int c = 0; c < p.oc; ++c) {
    p.bias[c] = rnd(-200000, 200000);
    const double eff = (double)in_scale * (double)rndf(0.0005f, 0.05f) / (double)out_scale;
    int s;
    golden::quantize_multiplier(eff, &p.mult[c], &s);
    p.shift[c] = s;
    int64_t wsum = 0;
    if (depthwise) {
      for (int t = 0; t < p.kh * p.kw; ++t) wsum += p.weights[(size_t)t * p.oc + c];
    } else {
      for (int i = 0; i < p.kh * p.kw * p.ic; ++i) wsum += p.weights[(size_t)c * p.kh * p.kw * p.ic + i];
    }
    p.bias_fold[c] = (int32_t)(p.bias[c] - (int64_t)p.in_zp * wsum);
  }
  const auto in = rand_i8((size_t)p.ih * p.iw * p.ic);
  std::vector<int8_t> ref((size_t)p.oh * p.ow * p.oc), got(ref.size());
  const tflite::RuntimeShape in_shape({1, p.ih, p.iw, p.ic});
  const tflite::RuntimeShape out_shape({1, p.oh, p.ow, p.oc});
  const tflite::RuntimeShape bias_shape({p.oc});
  if (depthwise) {
    tflite::DepthwiseParams dp;
    dp.input_offset = -p.in_zp;
    dp.output_offset = p.out_zp;
    dp.stride_height = p.sy;
    dp.stride_width = p.sx;
    dp.dilation_height_factor = p.dy;
    dp.dilation_width_factor = p.dx;
    dp.padding_values.height = p.pad_t;
    dp.padding_values.width = p.pad_l;
    dp.depth_multiplier = 1;
    dp.quantized_activation_min = p.act_min;
    dp.quantized_activation_max = p.act_max;
    const tflite::RuntimeShape f_shape({1, p.kh, p.kw, p.oc});
    tflite::reference_integer_ops::DepthwiseConvPerChannel(dp, p.mult.data(), p.shift.data(), in_shape, in.data(), f_shape, p.weights.data(), bias_shape, p.bias.data(), out_shape, ref.data());
    golden::dwconv_npu(p, in.data(), got.data());
  } else {
    tflite::ConvParams cp;
    cp.input_offset = -p.in_zp;
    cp.output_offset = p.out_zp;
    cp.stride_height = p.sy;
    cp.stride_width = p.sx;
    cp.dilation_height_factor = p.dy;
    cp.dilation_width_factor = p.dx;
    cp.padding_values.height = p.pad_t;
    cp.padding_values.width = p.pad_l;
    cp.quantized_activation_min = p.act_min;
    cp.quantized_activation_max = p.act_max;
    const tflite::RuntimeShape f_shape({p.oc, p.kh, p.kw, p.ic});
    tflite::reference_integer_ops::ConvPerChannel(cp, p.mult.data(), p.shift.data(), in_shape, in.data(), f_shape, p.weights.data(), bias_shape, p.bias.data(), out_shape, ref.data());
    golden::conv_npu(p, in.data(), got.data());
  }
  if (ref != got) {
    std::printf("FAIL %s case %d\n", depthwise ? "dwconv" : "conv", index);
    return false;
  }
  return true;
}

static bool maxpool_case(int index) {
  OpPlan p;
  p.ih = rnd(1, 20);
  p.iw = rnd(1, 20);
  p.ic = rnd(1, 40);
  p.oc = p.ic;
  p.kh = rnd(1, 5);
  p.kw = rnd(1, 5);
  p.sy = rnd(1, 3);
  p.sx = rnd(1, 3);
  const bool same = rnd(0, 1);
  if (!same && (p.ih < p.kh || p.iw < p.kw)) return true;
  setup_geometry(p, same);
  if (p.oh <= 0 || p.ow <= 0) return true;
  act_range(rnd(0, 2), rndf(0.01f, 0.2f), rnd(-128, 127), &p.act_min, &p.act_max);
  if (p.act_min > p.act_max) return true;
  const auto in = rand_i8((size_t)p.ih * p.iw * p.ic);
  std::vector<int8_t> ref((size_t)p.oh * p.ow * p.oc), got(ref.size());
  tflite::PoolParams pp;
  pp.stride_height = p.sy;
  pp.stride_width = p.sx;
  pp.filter_height = p.kh;
  pp.filter_width = p.kw;
  pp.padding_values.height = p.pad_t;
  pp.padding_values.width = p.pad_l;
  pp.quantized_activation_min = p.act_min;
  pp.quantized_activation_max = p.act_max;
  tflite::reference_integer_ops::MaxPool(pp, tflite::RuntimeShape({1, p.ih, p.iw, p.ic}), in.data(), tflite::RuntimeShape({1, p.oh, p.ow, p.oc}), ref.data());
  golden::maxpool_npu(p, in.data(), got.data());
  if (ref != got) {
    std::printf("FAIL maxpool case %d\n", index);
    return false;
  }
  return true;
}

static bool add_case(int index) {
  OpPlan p;
  p.oh = rnd(1, 10);
  p.ow = rnd(1, 10);
  p.oc = rnd(1, 64);
  const float sa = rndf(0.005f, 0.3f), sb = rndf(0.005f, 0.3f), so = rndf(0.005f, 0.5f);
  const int za = rnd(-128, 127), zb = rnd(-128, 127);
  p.out_zp = rnd(-128, 127);
  p.in1_offset = -za;
  p.in2_offset = -zb;
  p.left_shift = 20;
  const double twice_max_input_scale = 2 * std::max(sa, sb);
  int s;
  golden::quantize_multiplier_smaller_than_one_exp(sa / twice_max_input_scale, &p.m1, &s);
  p.s1 = s;
  golden::quantize_multiplier_smaller_than_one_exp(sb / twice_max_input_scale, &p.m2, &s);
  p.s2 = s;
  golden::quantize_multiplier_smaller_than_one_exp(twice_max_input_scale / ((1 << 20) * so), &p.mo, &s);
  p.so = s;
  act_range(rnd(0, 2), so, p.out_zp, &p.act_min, &p.act_max);
  if (p.act_min > p.act_max) return true;
  const size_t n = (size_t)p.oh * p.ow * p.oc;
  const auto a = rand_i8(n), b = rand_i8(n);
  std::vector<int8_t> ref(n), got(n);
  tflite::ArithmeticParams ap;
  ap.left_shift = 20;
  ap.input1_offset = p.in1_offset;
  ap.input2_offset = p.in2_offset;
  ap.input1_multiplier = p.m1;
  ap.input1_shift = p.s1;
  ap.input2_multiplier = p.m2;
  ap.input2_shift = p.s2;
  ap.output_offset = p.out_zp;
  ap.output_multiplier = p.mo;
  ap.output_shift = p.so;
  tflite::SetActivationParams(p.act_min, p.act_max, &ap);
  const tflite::RuntimeShape shape({1, p.oh, p.ow, p.oc});
  tflite::reference_integer_ops::Add(ap, shape, a.data(), shape, b.data(), shape, ref.data());
  golden::add_npu(p, a.data(), b.data(), got.data());
  if (ref != got) {
    std::printf("FAIL add case %d\n", index);
    return false;
  }
  return true;
}

static bool leaky_case(int index) {
  OpPlan p;
  const float si = rndf(0.005f, 0.3f), so = rndf(0.005f, 0.3f), alpha = rndf(0.01f, 0.3f);
  const int zi = rnd(-128, 127), zo = rnd(-128, 127);
  p.lut = golden::leaky_relu_lut(si, zi, so, zo, alpha);
  const auto in = rand_i8(1000);
  std::vector<int8_t> ref(in.size()), got(in.size());
  tflite::LeakyReluParams lp;
  int32_t ma, mi;
  int sa, sid;
  golden::quantize_multiplier(si * alpha / so, &ma, &sa);
  golden::quantize_multiplier(si / so, &mi, &sid);
  lp.input_offset = zi;
  lp.output_offset = zo;
  lp.output_multiplier_alpha = ma;
  lp.output_shift_alpha = sa;
  lp.output_multiplier_identity = mi;
  lp.output_shift_identity = sid;
  const tflite::RuntimeShape shape({(int)in.size()});
  tflite::reference_ops::QuantizeLeakyRelu(lp, shape, in.data(), shape, ref.data());
  golden::lut_npu(p, in.data(), got.data(), in.size());
  if (ref != got) {
    std::printf("FAIL leaky case %d\n", index);
    return false;
  }
  return true;
}

static bool resize_case(int index) {
  OpPlan p;
  p.ih = rnd(1, 16);
  p.iw = rnd(1, 16);
  p.ic = rnd(1, 40);
  p.oc = p.ic;
  p.oh = 2 * p.ih;
  p.ow = 2 * p.iw;
  p.up_shift = 1;
  const auto in = rand_i8((size_t)p.ih * p.iw * p.ic);
  std::vector<int8_t> ref((size_t)p.oh * p.ow * p.oc), got(ref.size());
  tflite::ResizeNearestNeighborParams rp;
  rp.align_corners = false;
  rp.half_pixel_centers = rnd(0, 1);
  const int32_t size[2] = {p.oh, p.ow};
  tflite::reference_ops::ResizeNearestNeighbor(rp, tflite::RuntimeShape({1, p.ih, p.iw, p.ic}), in.data(), tflite::RuntimeShape({2}), size, tflite::RuntimeShape({1, p.oh, p.ow, p.oc}), ref.data());
  golden::resize_npu(p, in.data(), got.data());
  if (ref != got) {
    std::printf("FAIL resize case %d\n", index);
    return false;
  }
  return true;
}

int main(int argc, char **argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 300;
  struct Suite {
    const char *name;
    bool (*fn)(int);
  };
  const Suite suites[] = {
      {"conv", [](int i) { return conv_case(false, i); }},
      {"dwconv", [](int i) { return conv_case(true, i); }},
      {"maxpool", maxpool_case},
      {"add", add_case},
      {"leaky_lut", leaky_case},
      {"resize", resize_case},
  };
  int failures = 0;
  for (const auto &s : suites) {
    int fails = 0;
    for (int i = 0; i < n; ++i) fails += s.fn(i) ? 0 : 1;
    std::printf("golden-random %-10s %d cases, %d mismatches\n", s.name, n, fails);
    failures += fails;
  }
  std::printf("golden-random %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
