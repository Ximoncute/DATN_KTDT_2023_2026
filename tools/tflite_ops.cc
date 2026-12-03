#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "tensorflow/lite/schema/schema_generated.h"

static std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}

static tflite::BuiltinOperator op_code_of(const tflite::OperatorCode *oc) {
  return std::max(oc->builtin_code(), static_cast<tflite::BuiltinOperator>(oc->deprecated_builtin_code()));
}

static std::string tier_of(tflite::BuiltinOperator op) {
  using B = tflite::BuiltinOperator;
  switch (op) {
    case B::BuiltinOperator_CONV_2D:
    case B::BuiltinOperator_FULLY_CONNECTED:
    case B::BuiltinOperator_MAX_POOL_2D:
    case B::BuiltinOperator_RELU:
    case B::BuiltinOperator_RELU6:
      return "T1-NPU";
    case B::BuiltinOperator_DEPTHWISE_CONV_2D:
    case B::BuiltinOperator_LOGISTIC:
    case B::BuiltinOperator_TANH:
    case B::BuiltinOperator_LEAKY_RELU:
    case B::BuiltinOperator_HARD_SWISH:
    case B::BuiltinOperator_QUANTIZE:
      return "T2-NPU";
    case B::BuiltinOperator_ADD:
    case B::BuiltinOperator_MUL:
    case B::BuiltinOperator_CONCATENATION:
    case B::BuiltinOperator_SPLIT:
    case B::BuiltinOperator_SLICE:
    case B::BuiltinOperator_RESIZE_NEAREST_NEIGHBOR:
      return "T3-NPU";
    case B::BuiltinOperator_SOFTMAX:
    case B::BuiltinOperator_RESHAPE:
    case B::BuiltinOperator_MEAN:
    case B::BuiltinOperator_AVERAGE_POOL_2D:
    case B::BuiltinOperator_DEQUANTIZE:
    case B::BuiltinOperator_TRANSPOSE:
      return "CPU";
    default:
      return "UNSUPPORTED";
  }
}

static std::string shape_str(const tflite::Tensor *t) {
  std::ostringstream o;
  o << "[";
  if (t->shape()) {
    for (size_t i = 0; i < t->shape()->size(); ++i) o << (i ? "," : "") << t->shape()->Get(i);
  }
  o << "]";
  return o.str();
}

static std::string quant_str(const tflite::Tensor *t) {
  const auto *q = t->quantization();
  if (!q || !q->scale() || q->scale()->size() == 0) return "noquant";
  std::ostringstream o;
  if (q->scale()->size() == 1) {
    o << "s=" << q->scale()->Get(0) << " zp=" << (q->zero_point() && q->zero_point()->size() ? q->zero_point()->Get(0) : 0);
  } else {
    float lo = 1e30f, hi = 0;
    int64_t zmin = 0, zmax = 0;
    for (size_t i = 0; i < q->scale()->size(); ++i) {
      lo = std::min(lo, q->scale()->Get(i));
      hi = std::max(hi, q->scale()->Get(i));
    }
    if (q->zero_point()) {
      for (size_t i = 0; i < q->zero_point()->size(); ++i) {
        zmin = std::min(zmin, q->zero_point()->Get(i));
        zmax = std::max(zmax, q->zero_point()->Get(i));
      }
    }
    o << "perch" << q->scale()->size() << " dim=" << q->quantized_dimension() << " s=[" << lo << ".." << hi << "] zp=[" << zmin << ".." << zmax << "]";
  }
  return o.str();
}

static std::string options_str(const tflite::Operator *op, tflite::BuiltinOperator code) {
  using B = tflite::BuiltinOperator;
  std::ostringstream o;
  auto pad = [](tflite::Padding p) { return std::string(tflite::EnumNamePadding(p)); };
  auto act = [](tflite::ActivationFunctionType a) { return std::string(tflite::EnumNameActivationFunctionType(a)); };
  if (code == B::BuiltinOperator_CONV_2D) {
    const auto *x = op->builtin_options_as_Conv2DOptions();
    if (x) o << "pad=" << pad(x->padding()) << " s=" << x->stride_h() << "x" << x->stride_w() << " d=" << x->dilation_h_factor() << "x" << x->dilation_w_factor() << " act=" << act(x->fused_activation_function());
  } else if (code == B::BuiltinOperator_DEPTHWISE_CONV_2D) {
    const auto *x = op->builtin_options_as_DepthwiseConv2DOptions();
    if (x) o << "pad=" << pad(x->padding()) << " s=" << x->stride_h() << "x" << x->stride_w() << " d=" << x->dilation_h_factor() << "x" << x->dilation_w_factor() << " mult=" << x->depth_multiplier() << " act=" << act(x->fused_activation_function());
  } else if (code == B::BuiltinOperator_MAX_POOL_2D || code == B::BuiltinOperator_AVERAGE_POOL_2D) {
    const auto *x = op->builtin_options_as_Pool2DOptions();
    if (x) o << "pad=" << pad(x->padding()) << " s=" << x->stride_h() << "x" << x->stride_w() << " k=" << x->filter_height() << "x" << x->filter_width() << " act=" << act(x->fused_activation_function());
  } else if (code == B::BuiltinOperator_FULLY_CONNECTED) {
    const auto *x = op->builtin_options_as_FullyConnectedOptions();
    if (x) o << "act=" << act(x->fused_activation_function()) << " keep_dims=" << x->keep_num_dims();
  } else if (code == B::BuiltinOperator_ADD) {
    const auto *x = op->builtin_options_as_AddOptions();
    if (x) o << "act=" << act(x->fused_activation_function());
  } else if (code == B::BuiltinOperator_CONCATENATION) {
    const auto *x = op->builtin_options_as_ConcatenationOptions();
    if (x) o << "axis=" << x->axis() << " act=" << act(x->fused_activation_function());
  } else if (code == B::BuiltinOperator_LEAKY_RELU) {
    const auto *x = op->builtin_options_as_LeakyReluOptions();
    if (x) o << "alpha=" << x->alpha();
  } else if (code == B::BuiltinOperator_RESIZE_NEAREST_NEIGHBOR) {
    const auto *x = op->builtin_options_as_ResizeNearestNeighborOptions();
    if (x) o << "align_corners=" << x->align_corners() << " half_pixel=" << x->half_pixel_centers();
  } else if (code == B::BuiltinOperator_SOFTMAX) {
    const auto *x = op->builtin_options_as_SoftmaxOptions();
    if (x) o << "beta=" << x->beta();
  } else if (code == B::BuiltinOperator_MEAN) {
    const auto *x = op->builtin_options_as_ReducerOptions();
    if (x) o << "keep_dims=" << x->keep_dims();
  }
  return o.str();
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: tflite_ops <model.tflite>...\n";
    return 2;
  }
  int rc = 0;
  for (int a = 1; a < argc; ++a) {
    const std::string buf = read_file(argv[a]);
    flatbuffers::Verifier verifier(reinterpret_cast<const uint8_t *>(buf.data()), buf.size());
    if (!tflite::VerifyModelBuffer(verifier)) {
      std::cout << "## " << argv[a] << "\n\nINVALID flatbuffer\n\n";
      rc = 1;
      continue;
    }
    const tflite::Model *model = tflite::GetModel(buf.data());
    const auto *sg = model->subgraphs()->Get(0);
    const auto *tensors = sg->tensors();
    std::string name = argv[a];
    name = name.substr(name.find_last_of('/') + 1);
    std::cout << "## " << name << "\n\n";
    std::cout << "- schema version " << model->version() << ", subgraphs " << model->subgraphs()->size() << ", operators " << sg->operators()->size() << ", tensors " << tensors->size() << "\n";
    for (size_t i = 0; i < sg->inputs()->size(); ++i) {
      const auto *t = tensors->Get(sg->inputs()->Get(i));
      std::cout << "- input " << t->name()->str() << " " << tflite::EnumNameTensorType(t->type()) << " " << shape_str(t) << " " << quant_str(t) << "\n";
    }
    for (size_t i = 0; i < sg->outputs()->size(); ++i) {
      const auto *t = tensors->Get(sg->outputs()->Get(i));
      std::cout << "- output " << t->name()->str() << " " << tflite::EnumNameTensorType(t->type()) << " " << shape_str(t) << " " << quant_str(t) << "\n";
    }
    std::map<std::string, int> counts;
    std::map<std::string, std::string> tiers;
    std::set<std::string> types;
    bool full_int8 = true;
    bool weights_sym = true;
    uint64_t macs = 0;
    std::ostringstream table;
    table << "\n| # | op | tier | in | out | options |\n|---|---|---|---|---|---|\n";
    for (size_t i = 0; i < sg->operators()->size(); ++i) {
      const auto *op = sg->operators()->Get(i);
      const auto code = op_code_of(model->operator_codes()->Get(op->opcode_index()));
      const std::string opname = tflite::EnumNameBuiltinOperator(code);
      counts[opname]++;
      tiers[opname] = tier_of(code);
      std::ostringstream ins, outs;
      for (size_t k = 0; k < op->inputs()->size(); ++k) {
        const int ti = op->inputs()->Get(k);
        if (ti < 0) continue;
        const auto *t = tensors->Get(ti);
        const std::string ty = tflite::EnumNameTensorType(t->type());
        types.insert(ty);
        ins << (k ? "<br>" : "") << ty << shape_str(t) << " " << quant_str(t);
        if (t->type() != tflite::TensorType_INT8 && t->type() != tflite::TensorType_INT32) full_int8 = false;
        if (t->type() == tflite::TensorType_INT8 && k == 1 &&
            (code == tflite::BuiltinOperator_CONV_2D || code == tflite::BuiltinOperator_DEPTHWISE_CONV_2D || code == tflite::BuiltinOperator_FULLY_CONNECTED)) {
          const auto *q = t->quantization();
          if (q && q->zero_point()) {
            for (size_t z = 0; z < q->zero_point()->size(); ++z) {
              if (q->zero_point()->Get(z) != 0) weights_sym = false;
            }
          }
        }
      }
      for (size_t k = 0; k < op->outputs()->size(); ++k) {
        const auto *t = tensors->Get(op->outputs()->Get(k));
        const std::string ty = tflite::EnumNameTensorType(t->type());
        types.insert(ty);
        outs << (k ? "<br>" : "") << ty << shape_str(t) << " " << quant_str(t);
        if (t->type() != tflite::TensorType_INT8 && t->type() != tflite::TensorType_INT32) full_int8 = false;
      }
      if ((code == tflite::BuiltinOperator_CONV_2D || code == tflite::BuiltinOperator_DEPTHWISE_CONV_2D || code == tflite::BuiltinOperator_FULLY_CONNECTED) && op->inputs()->size() > 1) {
        const auto *w = tensors->Get(op->inputs()->Get(1));
        const auto *y = tensors->Get(op->outputs()->Get(0));
        uint64_t out_elems = 1, per_out = 1;
        for (size_t d = 0; d < y->shape()->size(); ++d) out_elems *= (uint64_t)y->shape()->Get(d);
        const auto *ws = w->shape();
        if (code == tflite::BuiltinOperator_CONV_2D) per_out = (uint64_t)ws->Get(1) * ws->Get(2) * ws->Get(3);
        else if (code == tflite::BuiltinOperator_DEPTHWISE_CONV_2D) per_out = (uint64_t)ws->Get(1) * ws->Get(2);
        else per_out = (uint64_t)ws->Get(ws->size() - 1);
        macs += out_elems * per_out;
      }
      table << "| " << i << " | " << opname << " | " << tier_of(code) << " | " << ins.str() << " | " << outs.str() << " | " << options_str(op, code) << " |\n";
    }
    std::cout << "- tensor types:";
    for (const auto &t : types) std::cout << " " << t;
    std::cout << "\n- full-integer INT8: " << (full_int8 ? "YES" : "NO") << "\n";
    std::cout << "- weight zero-points all 0: " << (weights_sym ? "YES" : "NO") << "\n";
    std::cout << "- MAC (Conv + DepthwiseConv + FC, unpadded): " << macs << "\n\n";
    std::cout << "| op | count | tier |\n|---|---|---|\n";
    bool unsupported = false;
    for (const auto &c : counts) {
      std::cout << "| " << c.first << " | " << c.second << " | " << tiers[c.first] << " |\n";
      if (tiers[c.first] == "UNSUPPORTED") unsupported = true;
    }
    std::cout << "\n- ops outside supported list: " << (unsupported ? "YES (see UNSUPPORTED rows)" : "none") << "\n";
    std::cout << table.str() << "\n";
    if (!full_int8) rc = 1;
  }
  return rc;
}
