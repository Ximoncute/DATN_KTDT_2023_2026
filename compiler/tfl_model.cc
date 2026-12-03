#include "tfl_model.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>

#include "tensorflow/lite/schema/schema_generated.h"

namespace npu {

size_t TensorInfo::elements() const {
  size_t n = 1;
  for (int d : shape) n *= (size_t)d;
  return n;
}

const char *op_kind_name(OpKind kind) {
  switch (kind) {
    case OpKind::Conv2D: return "CONV_2D";
    case OpKind::DepthwiseConv2D: return "DEPTHWISE_CONV_2D";
    case OpKind::FullyConnected: return "FULLY_CONNECTED";
    case OpKind::MaxPool2D: return "MAX_POOL_2D";
    case OpKind::AveragePool2D: return "AVERAGE_POOL_2D";
    case OpKind::Add: return "ADD";
    case OpKind::LeakyRelu: return "LEAKY_RELU";
    case OpKind::Concatenation: return "CONCATENATION";
    case OpKind::ResizeNearest: return "RESIZE_NEAREST_NEIGHBOR";
    case OpKind::Reshape: return "RESHAPE";
    case OpKind::Softmax: return "SOFTMAX";
    default: return "UNKNOWN";
  }
}

static Activation map_activation(tflite::ActivationFunctionType a) {
  switch (a) {
    case tflite::ActivationFunctionType_NONE: return Activation::None;
    case tflite::ActivationFunctionType_RELU: return Activation::Relu;
    case tflite::ActivationFunctionType_RELU6: return Activation::Relu6;
    case tflite::ActivationFunctionType_RELU_N1_TO_1: return Activation::ReluN1To1;
    default: return Activation::Other;
  }
}

static Padding map_padding(tflite::Padding p) {
  return p == tflite::Padding_SAME ? Padding::Same : Padding::Valid;
}

Model load_model(const std::string &path) {
  Model m;
  m.path = path;
  m.name = path.substr(path.find_last_of('/') + 1);
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open model " + path);
  m.buffer.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  flatbuffers::Verifier verifier(m.buffer.data(), m.buffer.size());
  if (!tflite::VerifyModelBuffer(verifier)) throw std::runtime_error("invalid tflite " + path);
  const tflite::Model *fb = tflite::GetModel(m.buffer.data());
  if (fb->subgraphs()->size() != 1) throw std::runtime_error("expected one subgraph");
  const auto *sg = fb->subgraphs()->Get(0);
  for (size_t i = 0; i < sg->tensors()->size(); ++i) {
    const auto *t = sg->tensors()->Get(i);
    TensorInfo ti;
    ti.name = t->name() ? t->name()->str() : "";
    ti.type = t->type();
    ti.is_int8 = t->type() == tflite::TensorType_INT8;
    ti.is_int32 = t->type() == tflite::TensorType_INT32;
    if (t->shape()) ti.shape.assign(t->shape()->begin(), t->shape()->end());
    if (const auto *q = t->quantization()) {
      if (q->scale()) ti.q.scale.assign(q->scale()->begin(), q->scale()->end());
      if (q->zero_point()) ti.q.zero_point.assign(q->zero_point()->begin(), q->zero_point()->end());
      ti.q.dim = q->quantized_dimension();
    }
    const auto *b = fb->buffers()->Get(t->buffer());
    if (b && b->data() && b->data()->size() > 0) {
      ti.data = b->data()->data();
      ti.bytes = b->data()->size();
    } else if (b && b->offset() > 1) {
      ti.data = m.buffer.data() + b->offset();
      ti.bytes = b->size();
    }
    m.tensors.push_back(ti);
  }
  m.inputs.assign(sg->inputs()->begin(), sg->inputs()->end());
  m.outputs.assign(sg->outputs()->begin(), sg->outputs()->end());
  for (size_t i = 0; i < sg->operators()->size(); ++i) {
    const auto *op = sg->operators()->Get(i);
    const auto *oc = fb->operator_codes()->Get(op->opcode_index());
    const auto code = std::max(oc->builtin_code(), static_cast<tflite::BuiltinOperator>(oc->deprecated_builtin_code()));
    OpInfo o;
    o.kind_name = tflite::EnumNameBuiltinOperator(code);
    if (op->inputs()) o.inputs.assign(op->inputs()->begin(), op->inputs()->end());
    if (op->outputs()) o.outputs.assign(op->outputs()->begin(), op->outputs()->end());
    switch (code) {
      case tflite::BuiltinOperator_CONV_2D: {
        o.kind = OpKind::Conv2D;
        const auto *x = op->builtin_options_as_Conv2DOptions();
        o.padding = map_padding(x->padding());
        o.stride_h = x->stride_h();
        o.stride_w = x->stride_w();
        o.dilation_h = x->dilation_h_factor();
        o.dilation_w = x->dilation_w_factor();
        o.activation = map_activation(x->fused_activation_function());
        break;
      }
      case tflite::BuiltinOperator_DEPTHWISE_CONV_2D: {
        o.kind = OpKind::DepthwiseConv2D;
        const auto *x = op->builtin_options_as_DepthwiseConv2DOptions();
        o.padding = map_padding(x->padding());
        o.stride_h = x->stride_h();
        o.stride_w = x->stride_w();
        o.dilation_h = x->dilation_h_factor();
        o.dilation_w = x->dilation_w_factor();
        o.depth_multiplier = x->depth_multiplier();
        o.activation = map_activation(x->fused_activation_function());
        break;
      }
      case tflite::BuiltinOperator_FULLY_CONNECTED: {
        o.kind = OpKind::FullyConnected;
        const auto *x = op->builtin_options_as_FullyConnectedOptions();
        o.activation = map_activation(x->fused_activation_function());
        o.keep_num_dims = x->keep_num_dims();
        break;
      }
      case tflite::BuiltinOperator_MAX_POOL_2D:
      case tflite::BuiltinOperator_AVERAGE_POOL_2D: {
        o.kind = code == tflite::BuiltinOperator_MAX_POOL_2D ? OpKind::MaxPool2D : OpKind::AveragePool2D;
        const auto *x = op->builtin_options_as_Pool2DOptions();
        o.padding = map_padding(x->padding());
        o.stride_h = x->stride_h();
        o.stride_w = x->stride_w();
        o.filter_h = x->filter_height();
        o.filter_w = x->filter_width();
        o.activation = map_activation(x->fused_activation_function());
        break;
      }
      case tflite::BuiltinOperator_ADD: {
        o.kind = OpKind::Add;
        const auto *x = op->builtin_options_as_AddOptions();
        o.activation = x ? map_activation(x->fused_activation_function()) : Activation::None;
        break;
      }
      case tflite::BuiltinOperator_LEAKY_RELU: {
        o.kind = OpKind::LeakyRelu;
        o.alpha = op->builtin_options_as_LeakyReluOptions()->alpha();
        break;
      }
      case tflite::BuiltinOperator_CONCATENATION: {
        o.kind = OpKind::Concatenation;
        const auto *x = op->builtin_options_as_ConcatenationOptions();
        o.axis = x->axis();
        o.activation = map_activation(x->fused_activation_function());
        break;
      }
      case tflite::BuiltinOperator_RESIZE_NEAREST_NEIGHBOR: {
        o.kind = OpKind::ResizeNearest;
        const auto *x = op->builtin_options_as_ResizeNearestNeighborOptions();
        o.align_corners = x ? x->align_corners() : false;
        o.half_pixel_centers = x ? x->half_pixel_centers() : false;
        break;
      }
      case tflite::BuiltinOperator_RESHAPE:
        o.kind = OpKind::Reshape;
        break;
      case tflite::BuiltinOperator_SOFTMAX:
        o.kind = OpKind::Softmax;
        o.beta = op->builtin_options_as_SoftmaxOptions()->beta();
        break;
      default:
        o.kind = OpKind::Unknown;
        break;
    }
    m.ops.push_back(o);
  }
  return m;
}

}
