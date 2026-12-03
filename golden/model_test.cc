#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "golden.h"
#include "tflite_fixups.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/interpreter_builder.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/kernels/register_ref.h"
#include "tensorflow/lite/model_builder.h"

static std::vector<int8_t> make_input(size_t n, int seed) {
  std::vector<int8_t> v(n);
  if (seed == 0) {
    for (size_t i = 0; i < n; ++i) v[i] = (int8_t)((int)(i * 7 % 256) - 128);
    return v;
  }
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> d(-128, 127);
  for (auto &x : v) x = (int8_t)d(rng);
  return v;
}

static std::unique_ptr<tflite::Interpreter> build(const tflite::FlatBufferModel &fb, bool reference) {
  std::unique_ptr<tflite::Interpreter> interp;
  tflite::InterpreterOptions options;
  options.SetPreserveAllTensors(true);
  if (reference) {
    tflite::ops::builtin::BuiltinRefOpResolver resolver;
    tflite::InterpreterBuilder(fb, resolver, &options)(&interp);
  } else {
    tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
    tflite::InterpreterBuilder(fb, resolver, &options)(&interp);
  }
  if (!interp || interp->AllocateTensors() != kTfLiteOk) return nullptr;
  interp->SetNumThreads(1);
  return interp;
}

static std::vector<int8_t> tensor_bytes(tflite::Interpreter &it, int id) {
  const TfLiteTensor *t = it.tensor(id);
  return std::vector<int8_t>((const int8_t *)t->data.raw, (const int8_t *)t->data.raw + t->bytes);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: model_test <model.tflite> [seeds]\n");
    return 2;
  }
  const std::string path = argv[1];
  const int seeds = argc > 2 ? std::atoi(argv[2]) : 3;
  const npu::Model model = npu::load_model(path);
  std::vector<char> file_buf(model.buffer.begin(), model.buffer.end());
  const int fixed = npu::fix_quantized_dimension(file_buf);
  if (fixed) std::printf("note: %s has %d rank-1 tensors with out-of-range quantized_dimension; set to 0 in memory for the TF 2.18.1 interpreter (not used by int8 kernels)\n", model.name.c_str(), fixed);
  auto fb = tflite::FlatBufferModel::BuildFromBuffer(file_buf.data(), file_buf.size());
  auto ref = build(*fb, true);
  auto opt = build(*fb, false);
  if (!ref || !opt) {
    std::printf("FAIL cannot build interpreter\n");
    return 1;
  }
  int layer_fail = 0, chain_fail = 0, opt_diff_layers = 0;
  size_t layers_checked = 0;
  for (int seed = 0; seed < seeds; ++seed) {
    std::vector<std::vector<int8_t>> inputs;
    for (size_t i = 0; i < model.inputs.size(); ++i) {
      const int id = model.inputs[i];
      const TfLiteTensor *t = ref->tensor(id);
      inputs.push_back(make_input(t->bytes, seed));
      std::memcpy(ref->tensor(id)->data.raw, inputs.back().data(), t->bytes);
      std::memcpy(opt->tensor(id)->data.raw, inputs.back().data(), t->bytes);
    }
    if (ref->Invoke() != kTfLiteOk || opt->Invoke() != kTfLiteOk) {
      std::printf("FAIL invoke\n");
      return 1;
    }
    std::vector<std::vector<int8_t>> values(model.tensors.size());
    for (size_t i = 0; i < model.tensors.size(); ++i) {
      if (ref->tensor(i)->type == kTfLiteInt8 && ref->tensor(i)->data.raw) values[i] = tensor_bytes(*ref, (int)i);
    }
    for (size_t k = 0; k < model.ops.size(); ++k) {
      const golden::OpPlan plan = golden::prepare_op(model, (int)k);
      std::vector<std::vector<int8_t>> local = values;
      golden::run_op(model, plan, local);
      const auto expect = tensor_bytes(*ref, plan.out);
      ++layers_checked;
      if (local[plan.out] != expect) {
        size_t diff = 0;
        for (size_t i = 0; i < expect.size(); ++i) diff += local[plan.out][i] != expect[i];
        std::printf("LAYER MISMATCH seed %d op %zu %s: %zu of %zu bytes\n", seed, k, model.ops[k].kind_name.c_str(), diff, expect.size());
        ++layer_fail;
      }
      if (tensor_bytes(*opt, plan.out) != expect) ++opt_diff_layers;
    }
    const auto chain = golden::run_model(model, inputs);
    for (size_t k = 0; k < model.ops.size(); ++k) {
      const int out = model.ops[k].outputs[0];
      if (chain[out] != tensor_bytes(*ref, out)) {
        std::printf("CHAIN MISMATCH seed %d first at op %zu %s\n", seed, k, model.ops[k].kind_name.c_str());
        ++chain_fail;
        break;
      }
    }
    for (int out : model.outputs) {
      if (chain[out] != tensor_bytes(*ref, out)) {
        std::printf("OUTPUT MISMATCH seed %d tensor %d\n", seed, out);
        ++chain_fail;
      }
    }
  }
  std::printf("golden-model %s: %zu layer checks over %d inputs, %d layer mismatches, %d chain mismatches; optimized TFLite differs from reference on %d layer checks (info only)\n",
              model.name.c_str(), layers_checked, seeds, layer_fail, chain_fail, opt_diff_layers);
  std::printf("golden-model %s %s\n", model.name.c_str(), (layer_fail || chain_fail) ? "FAIL" : "PASS");
  return (layer_fail || chain_fail) ? 1 : 0;
}
