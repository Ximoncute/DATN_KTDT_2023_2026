#include "golden.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/pooling.h"
#include "tensorflow/lite/kernels/internal/reference/leaky_relu.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/padding.h"

namespace golden {

using npu::Activation;
using npu::Model;
using npu::OpInfo;
using npu::TensorInfo;

static void require(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error("golden: " + what);
}

void quantize_multiplier(double real, int32_t *mult, int *shift) {
  tflite::QuantizeMultiplier(real, mult, shift);
}

void quantize_multiplier_smaller_than_one_exp(double real, int32_t *mult, int *shift) {
  tflite::QuantizeMultiplierSmallerThanOneExp(real, mult, shift);
}

int32_t mbqm(int32_t x, int32_t mult, int shift) {
  return tflite::MultiplyByQuantizedMultiplier(x, mult, shift);
}

static int32_t quantize_value(float scale, int32_t zero_point, float f) {
  const float tmp = tflite::TfLiteRound(f / scale);
  return zero_point + static_cast<int32_t>(tmp);
}

static void activation_range(Activation act, const TensorInfo &out, int32_t *act_min, int32_t *act_max) {
  const int32_t qmin = std::numeric_limits<int8_t>::min();
  const int32_t qmax = std::numeric_limits<int8_t>::max();
  const float scale = out.scale();
  const int32_t zp = out.zero_point();
  if (act == Activation::Relu) {
    *act_min = std::max(qmin, quantize_value(scale, zp, 0.0f));
    *act_max = qmax;
  } else if (act == Activation::Relu6) {
    *act_min = std::max(qmin, quantize_value(scale, zp, 0.0f));
    *act_max = std::min(qmax, quantize_value(scale, zp, 6.0f));
  } else if (act == Activation::ReluN1To1) {
    *act_min = std::max(qmin, quantize_value(scale, zp, -1.0f));
    *act_max = std::min(qmax, quantize_value(scale, zp, 1.0f));
  } else {
    require(act == Activation::None, "unsupported fused activation");
    *act_min = qmin;
    *act_max = qmax;
  }
}

static TfLitePadding tfl_padding(npu::Padding p) {
  return p == npu::Padding::Same ? kTfLitePaddingSame : kTfLitePaddingValid;
}

static void nhwc(const TensorInfo &t, int *h, int *w, int *c) {
  require(t.shape.size() == 4 && t.shape[0] == 1, "expected NHWC batch 1 tensor " + t.name);
  *h = t.shape[1];
  *w = t.shape[2];
  *c = t.shape[3];
}

std::array<int8_t, 256> identity_lut() {
  std::array<int8_t, 256> lut{};
  for (int i = 0; i < 256; ++i) lut[i] = (int8_t)(i - 128);
  return lut;
}

std::array<int8_t, 256> leaky_relu_lut(float in_scale, int32_t in_zp, float out_scale, int32_t out_zp, float alpha) {
  tflite::LeakyReluParams params;
  int32_t m_alpha, m_identity;
  int s_alpha, s_identity;
  double alpha_multiplier = in_scale * alpha / out_scale;
  tflite::QuantizeMultiplier(alpha_multiplier, &m_alpha, &s_alpha);
  double identity_multiplier = in_scale / out_scale;
  tflite::QuantizeMultiplier(identity_multiplier, &m_identity, &s_identity);
  params.input_offset = in_zp;
  params.output_offset = out_zp;
  params.output_multiplier_alpha = m_alpha;
  params.output_shift_alpha = s_alpha;
  params.output_multiplier_identity = m_identity;
  params.output_shift_identity = s_identity;
  int8_t in[256];
  int8_t out[256];
  for (int i = 0; i < 256; ++i) in[i] = (int8_t)(i - 128);
  const tflite::RuntimeShape shape({256});
  tflite::reference_ops::QuantizeLeakyRelu(params, shape, in, shape, out);
  std::array<int8_t, 256> lut{};
  for (int i = 0; i < 256; ++i) lut[i] = out[i];
  return lut;
}

OpPlan prepare_op(const Model &model, int op_index) {
  const OpInfo &op = model.ops[op_index];
  OpPlan p;
  p.kind = op.kind;
  p.op_index = op_index;
  p.out = op.outputs.at(0);
  const TensorInfo &out = model.tensors[p.out];
  p.out_elements = out.elements();
  p.out_zp = out.zero_point();
  if (op.kind != OpKind::Concatenation) p.in = op.inputs.at(0);
  switch (op.kind) {
    case OpKind::Conv2D:
    case OpKind::DepthwiseConv2D: {
      const TensorInfo &in = model.tensors[p.in];
      const TensorInfo &filter = model.tensors[op.inputs.at(1)];
      const int bias_id = op.inputs.size() > 2 ? op.inputs[2] : -1;
      require(in.is_int8 && filter.is_int8 && out.is_int8, "conv types");
      nhwc(in, &p.ih, &p.iw, &p.ic);
      nhwc(out, &p.oh, &p.ow, &p.oc);
      p.kh = filter.shape[1];
      p.kw = filter.shape[2];
      p.sy = op.stride_h;
      p.sx = op.stride_w;
      p.dy = op.dilation_h;
      p.dx = op.dilation_w;
      int out_h = 0, out_w = 0;
      const TfLitePaddingValues pad = tflite::ComputePaddingHeightWidth(p.sy, p.sx, p.dy, p.dx, p.ih, p.iw, p.kh, p.kw, tfl_padding(op.padding), &out_h, &out_w);
      require(out_h == p.oh && out_w == p.ow, "conv output size mismatch");
      p.pad_t = pad.height;
      p.pad_l = pad.width;
      p.in_zp = in.zero_point();
      p.weights.assign((const int8_t *)filter.data, (const int8_t *)filter.data + filter.elements());
      if (op.kind == OpKind::DepthwiseConv2D) {
        require(filter.shape[0] == 1 && filter.shape[3] == p.oc, "depthwise filter shape");
        if (p.ic == 1 && op.depth_multiplier == p.oc && p.oc > 1) {
          p.kind = OpKind::Conv2D;
          std::vector<int8_t> conv_w((size_t)p.oc * p.kh * p.kw);
          for (int co = 0; co < p.oc; ++co)
            for (int t = 0; t < p.kh * p.kw; ++t) conv_w[(size_t)co * p.kh * p.kw + t] = p.weights[(size_t)t * p.oc + co];
          p.weights = conv_w;
        } else {
          require(op.depth_multiplier == 1 && p.ic == p.oc, "depthwise multiplier must be 1 unless input has one channel");
        }
      } else {
        require(filter.shape[0] == p.oc && filter.shape[3] == p.ic, "conv filter shape");
      }
      p.bias.assign(p.oc, 0);
      if (bias_id >= 0) {
        const TensorInfo &b = model.tensors[bias_id];
        require(b.is_int32 && (int)b.elements() == p.oc, "bias");
        std::memcpy(p.bias.data(), b.data, p.oc * sizeof(int32_t));
      }
      const bool per_channel = filter.q.scale.size() > 1;
      for (size_t z = 0; z < filter.q.zero_point.size(); ++z) require(filter.q.zero_point[z] == 0, "filter zero point");
      p.mult.resize(p.oc);
      p.shift.resize(p.oc);
      const float input_scale = in.scale();
      const float output_scale = out.scale();
      for (int c = 0; c < p.oc; ++c) {
        const float scale = per_channel ? filter.q.scale[c] : filter.q.scale[0];
        const double filter_scale = static_cast<double>(scale);
        const double effective_output_scale = static_cast<double>(input_scale) * filter_scale / static_cast<double>(output_scale);
        int32_t significand;
        int channel_shift;
        tflite::QuantizeMultiplier(effective_output_scale, &significand, &channel_shift);
        p.mult[c] = significand;
        p.shift[c] = channel_shift;
      }
      activation_range(op.activation, out, &p.act_min, &p.act_max);
      p.bias_fold.resize(p.oc);
      for (int co = 0; co < p.oc; ++co) {
        int64_t wsum = 0;
        if (p.kind == OpKind::Conv2D) {
          for (int i = 0; i < p.kh * p.kw * p.ic; ++i) wsum += p.weights[(size_t)co * p.kh * p.kw * p.ic + i];
        } else {
          for (int t = 0; t < p.kh * p.kw; ++t) wsum += p.weights[(size_t)t * p.oc + co];
        }
        p.bias_fold[co] = (int32_t)((int64_t)p.bias[co] - (int64_t)p.in_zp * wsum);
      }
      break;
    }
    case OpKind::MaxPool2D:
    case OpKind::AveragePool2D: {
      const TensorInfo &in = model.tensors[p.in];
      require(in.is_int8 && out.is_int8, "pool types");
      nhwc(in, &p.ih, &p.iw, &p.ic);
      nhwc(out, &p.oh, &p.ow, &p.oc);
      require(in.scale() == out.scale() && in.zero_point() == out.zero_point(), "pool requires same quantization");
      p.kh = op.filter_h;
      p.kw = op.filter_w;
      p.sy = op.stride_h;
      p.sx = op.stride_w;
      int out_h = 0, out_w = 0;
      const TfLitePaddingValues pad = tflite::ComputePaddingHeightWidth(p.sy, p.sx, 1, 1, p.ih, p.iw, p.kh, p.kw, tfl_padding(op.padding), &out_h, &out_w);
      require(out_h == p.oh && out_w == p.ow, "pool output size mismatch");
      p.pad_t = pad.height;
      p.pad_l = pad.width;
      p.in_zp = in.zero_point();
      activation_range(op.activation, out, &p.act_min, &p.act_max);
      break;
    }
    case OpKind::Add: {
      p.in2 = op.inputs.at(1);
      const TensorInfo &a = model.tensors[p.in];
      const TensorInfo &b = model.tensors[p.in2];
      require(a.is_int8 && b.is_int8 && out.is_int8, "add types");
      require(a.shape == b.shape && a.shape == out.shape, "add without broadcast only");
      nhwc(out, &p.oh, &p.ow, &p.oc);
      p.ih = p.oh;
      p.iw = p.ow;
      p.ic = p.oc;
      p.in1_offset = -a.zero_point();
      p.in2_offset = -b.zero_point();
      p.left_shift = 20;
      const double twice_max_input_scale = 2 * std::max(a.scale(), b.scale());
      const double real_input1_multiplier = a.scale() / twice_max_input_scale;
      const double real_input2_multiplier = b.scale() / twice_max_input_scale;
      const double real_output_multiplier = twice_max_input_scale / ((1 << p.left_shift) * out.scale());
      int s;
      tflite::QuantizeMultiplierSmallerThanOneExp(real_input1_multiplier, &p.m1, &s);
      p.s1 = s;
      tflite::QuantizeMultiplierSmallerThanOneExp(real_input2_multiplier, &p.m2, &s);
      p.s2 = s;
      tflite::QuantizeMultiplierSmallerThanOneExp(real_output_multiplier, &p.mo, &s);
      p.so = s;
      activation_range(op.activation, out, &p.act_min, &p.act_max);
      break;
    }
    case OpKind::LeakyRelu: {
      const TensorInfo &in = model.tensors[p.in];
      require(in.is_int8 && out.is_int8, "leaky types");
      p.use_lut = true;
      p.lut = leaky_relu_lut(in.scale(), in.zero_point(), out.scale(), out.zero_point(), op.alpha);
      break;
    }
    case OpKind::ResizeNearest: {
      const TensorInfo &in = model.tensors[p.in];
      require(in.is_int8 && out.is_int8, "resize types");
      require(in.scale() == out.scale() && in.zero_point() == out.zero_point(), "resize requires same quantization");
      nhwc(in, &p.ih, &p.iw, &p.ic);
      nhwc(out, &p.oh, &p.ow, &p.oc);
      require(!op.align_corners, "resize align_corners unsupported");
      require(p.oh == 2 * p.ih && p.ow == 2 * p.iw && p.oc == p.ic, "resize must be exactly x2");
      p.up_shift = 1;
      break;
    }
    case OpKind::Concatenation: {
      require(out.is_int8, "concat type");
      const int rank = (int)out.shape.size();
      const int axis = op.axis < 0 ? op.axis + rank : op.axis;
      require(axis == rank - 1, "concat only on last axis");
      p.concat_inputs.assign(op.inputs.begin(), op.inputs.end());
      p.in = p.concat_inputs[0];
      size_t outer = 1;
      for (int d = 0; d < rank - 1; ++d) outer *= out.shape[d];
      p.rows = (int)outer;
      p.depth = out.shape[rank - 1];
      for (int id : p.concat_inputs) {
        const TensorInfo &t = model.tensors[id];
        require(t.is_int8, "concat input type");
        require(t.scale() == out.scale() && t.zero_point() == out.zero_point(), "concat requires same quantization");
        p.concat_sizes.push_back(t.shape[rank - 1]);
      }
      break;
    }
    case OpKind::Reshape: {
      const TensorInfo &in = model.tensors[p.in];
      require(in.elements() == out.elements(), "reshape size");
      break;
    }
    case OpKind::Softmax: {
      const TensorInfo &in = model.tensors[p.in];
      require(in.is_int8 && out.is_int8, "softmax types");
      require(out.zero_point() == -128, "softmax output zero point");
      const int kScaledDiffIntegerBits = 5;
      int input_left_shift;
      tflite::PreprocessSoftmaxScaling(static_cast<double>(op.beta), static_cast<double>(in.scale()), kScaledDiffIntegerBits, &p.softmax_multiplier, &input_left_shift);
      p.softmax_left_shift = input_left_shift;
      p.softmax_diff_min = -1.0 * tflite::CalculateInputRadius(kScaledDiffIntegerBits, input_left_shift);
      p.depth = in.shape.back();
      p.rows = (int)(in.elements() / p.depth);
      break;
    }
    default:
      require(false, "unsupported op " + op.kind_name);
  }
  return p;
}

void conv_npu(const OpPlan &p, const int8_t *in, int8_t *out) {
  for (int oy = 0; oy < p.oh; ++oy) {
    for (int ox = 0; ox < p.ow; ++ox) {
      for (int co = 0; co < p.oc; ++co) {
        int32_t acc = 0;
        for (int ky = 0; ky < p.kh; ++ky) {
          const int iy = oy * p.sy + ky * p.dy - p.pad_t;
          for (int kx = 0; kx < p.kw; ++kx) {
            const int ix = ox * p.sx + kx * p.dx - p.pad_l;
            const bool pad = iy < 0 || iy >= p.ih || ix < 0 || ix >= p.iw;
            const int8_t *w = &p.weights[(((size_t)co * p.kh + ky) * p.kw + kx) * p.ic];
            const int8_t *x = pad ? nullptr : &in[((size_t)iy * p.iw + ix) * p.ic];
            for (int ci = 0; ci < p.ic; ++ci) {
              const int32_t xv = pad ? p.in_zp : x[ci];
              acc += xv * (int32_t)w[ci];
            }
          }
        }
        const int32_t v = acc + p.bias_fold[co];
        int32_t q = mbqm(v, p.mult[co], p.shift[co]) + p.out_zp;
        q = std::min(std::max(q, p.act_min), p.act_max);
        out[((size_t)oy * p.ow + ox) * p.oc + co] = (int8_t)q;
      }
    }
  }
}

void dwconv_npu(const OpPlan &p, const int8_t *in, int8_t *out) {
  for (int oy = 0; oy < p.oh; ++oy) {
    for (int ox = 0; ox < p.ow; ++ox) {
      for (int c = 0; c < p.oc; ++c) {
        int32_t acc = 0;
        for (int ky = 0; ky < p.kh; ++ky) {
          const int iy = oy * p.sy + ky * p.dy - p.pad_t;
          for (int kx = 0; kx < p.kw; ++kx) {
            const int ix = ox * p.sx + kx * p.dx - p.pad_l;
            const bool pad = iy < 0 || iy >= p.ih || ix < 0 || ix >= p.iw;
            const int32_t xv = pad ? p.in_zp : in[((size_t)iy * p.iw + ix) * p.ic + c];
            acc += xv * (int32_t)p.weights[((size_t)ky * p.kw + kx) * p.oc + c];
          }
        }
        const int32_t v = acc + p.bias_fold[c];
        int32_t q = mbqm(v, p.mult[c], p.shift[c]) + p.out_zp;
        q = std::min(std::max(q, p.act_min), p.act_max);
        out[((size_t)oy * p.ow + ox) * p.oc + c] = (int8_t)q;
      }
    }
  }
}

void maxpool_npu(const OpPlan &p, const int8_t *in, int8_t *out) {
  for (int oy = 0; oy < p.oh; ++oy) {
    for (int ox = 0; ox < p.ow; ++ox) {
      for (int c = 0; c < p.oc; ++c) {
        int32_t acc = 0;
        bool first = true;
        for (int ky = 0; ky < p.kh; ++ky) {
          const int iy = oy * p.sy + ky - p.pad_t;
          for (int kx = 0; kx < p.kw; ++kx) {
            const int ix = ox * p.sx + kx - p.pad_l;
            const bool pad = iy < 0 || iy >= p.ih || ix < 0 || ix >= p.iw;
            const int32_t xv = pad ? -128 : in[((size_t)iy * p.iw + ix) * p.ic + c];
            acc = first ? xv : std::max(acc, xv);
            first = false;
          }
        }
        int32_t q = mbqm(acc, 1 << 30, 1);
        q = std::min(std::max(q, p.act_min), p.act_max);
        out[((size_t)oy * p.ow + ox) * p.oc + c] = (int8_t)q;
      }
    }
  }
}

void add_npu(const OpPlan &p, const int8_t *in1, const int8_t *in2, int8_t *out) {
  const size_t n = (size_t)p.oh * p.ow * p.oc;
  for (size_t i = 0; i < n; ++i) {
    const int32_t a = (int32_t)(((uint32_t)(in1[i] + p.in1_offset)) << p.left_shift);
    const int32_t b = (int32_t)(((uint32_t)(in2[i] + p.in2_offset)) << p.left_shift);
    int32_t acc = mbqm(a, p.m1, p.s1);
    acc += mbqm(b, p.m2, p.s2);
    int32_t q = mbqm(acc, p.mo, p.so) + p.out_zp;
    q = std::min(std::max(q, p.act_min), p.act_max);
    out[i] = (int8_t)q;
  }
}

void lut_npu(const OpPlan &p, const int8_t *in, int8_t *out, size_t n) {
  for (size_t i = 0; i < n; ++i) out[i] = p.lut[(uint8_t)(in[i] + 128)];
}

void resize_npu(const OpPlan &p, const int8_t *in, int8_t *out) {
  for (int oy = 0; oy < p.oh; ++oy) {
    for (int ox = 0; ox < p.ow; ++ox) {
      const int iy = oy >> p.up_shift;
      const int ix = ox >> p.up_shift;
      for (int c = 0; c < p.oc; ++c) {
        int32_t q = mbqm(in[((size_t)iy * p.iw + ix) * p.ic + c], 1 << 30, 1);
        q = std::min(std::max(q, p.act_min), p.act_max);
        out[((size_t)oy * p.ow + ox) * p.oc + c] = (int8_t)q;
      }
    }
  }
}

void concat_npu(const OpPlan &p, const std::vector<const int8_t *> &ins, int8_t *out) {
  for (int r = 0; r < p.rows; ++r) {
    size_t off = 0;
    for (size_t k = 0; k < ins.size(); ++k) {
      std::memcpy(out + (size_t)r * p.depth + off, ins[k] + (size_t)r * p.concat_sizes[k], p.concat_sizes[k]);
      off += p.concat_sizes[k];
    }
  }
}

void avgpool_cpu(const OpPlan &p, const int8_t *in, int8_t *out) {
  tflite::PoolParams op_params;
  op_params.stride_height = p.sy;
  op_params.stride_width = p.sx;
  op_params.filter_height = p.kh;
  op_params.filter_width = p.kw;
  op_params.padding_values.height = p.pad_t;
  op_params.padding_values.width = p.pad_l;
  op_params.quantized_activation_min = p.act_min;
  op_params.quantized_activation_max = p.act_max;
  const tflite::RuntimeShape in_shape({1, p.ih, p.iw, p.ic});
  const tflite::RuntimeShape out_shape({1, p.oh, p.ow, p.oc});
  tflite::reference_integer_ops::AveragePool(op_params, in_shape, in, out_shape, out);
}

void softmax_cpu(const OpPlan &p, const int8_t *in, int8_t *out) {
  tflite::SoftmaxParams params;
  params.input_multiplier = p.softmax_multiplier;
  params.input_left_shift = p.softmax_left_shift;
  params.diff_min = p.softmax_diff_min;
  const tflite::RuntimeShape shape({p.rows, p.depth});
  tflite::reference_ops::Softmax(params, shape, in, shape, out);
}

void run_op(const Model &model, const OpPlan &plan, std::vector<std::vector<int8_t>> &values) {
  std::vector<int8_t> &out = values[plan.out];
  out.assign(plan.out_elements, 0);
  switch (plan.kind) {
    case OpKind::Conv2D: conv_npu(plan, values[plan.in].data(), out.data()); break;
    case OpKind::DepthwiseConv2D: dwconv_npu(plan, values[plan.in].data(), out.data()); break;
    case OpKind::MaxPool2D: maxpool_npu(plan, values[plan.in].data(), out.data()); break;
    case OpKind::AveragePool2D: avgpool_cpu(plan, values[plan.in].data(), out.data()); break;
    case OpKind::Add: add_npu(plan, values[plan.in].data(), values[plan.in2].data(), out.data()); break;
    case OpKind::LeakyRelu: lut_npu(plan, values[plan.in].data(), out.data(), out.size()); break;
    case OpKind::ResizeNearest: resize_npu(plan, values[plan.in].data(), out.data()); break;
    case OpKind::Concatenation: {
      std::vector<const int8_t *> ins;
      for (int id : plan.concat_inputs) ins.push_back(values[id].data());
      concat_npu(plan, ins, out.data());
      break;
    }
    case OpKind::Reshape: out = values[plan.in]; break;
    case OpKind::Softmax: softmax_cpu(plan, values[plan.in].data(), out.data()); break;
    default: require(false, "run_op unsupported");
  }
  (void)model;
}

std::vector<std::vector<int8_t>> run_model(const Model &model, const std::vector<std::vector<int8_t>> &inputs) {
  std::vector<std::vector<int8_t>> values(model.tensors.size());
  for (size_t i = 0; i < model.inputs.size(); ++i) values[model.inputs[i]] = inputs.at(i);
  for (size_t i = 0; i < model.ops.size(); ++i) run_op(model, prepare_op(model, (int)i), values);
  return values;
}

}
