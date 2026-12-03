#pragma once
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "bench_util.h"
#include "flatbuffers/flatbuffers.h"
#include "image_util.h"
#include "stb_image.h"
#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/interpreter_options.h"
#include "tensorflow/lite/schema/schema_utils.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace npu {

struct BuildOpt {
  CpuKind kind = CpuKind::Reference;
  int threads = 1;
  bool qs8 = true;
  bool preserve = false;
  TfLiteDelegate *extra = nullptr;
};

inline std::unique_ptr<CpuInterp> build_interp(const tflite::FlatBufferModel &fb, const BuildOpt &o) {
  auto c = std::make_unique<CpuInterp>();
  tflite::InterpreterOptions io;
  io.SetPreserveAllTensors(o.preserve);
  if (o.kind == CpuKind::Reference) {
    tflite::ops::builtin::BuiltinRefOpResolver r;
    tflite::InterpreterBuilder(fb, r, &io)(&c->interp);
  } else {
    tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates r;
    tflite::InterpreterBuilder(fb, r, &io)(&c->interp);
  }
  if (!c->interp) return nullptr;
  c->interp->SetNumThreads(o.threads);
  if (o.kind == CpuKind::Xnnpack) {
    TfLiteXNNPackDelegateOptions xo = TfLiteXNNPackDelegateOptionsDefault();
    xo.num_threads = o.threads;
    if (o.qs8)
      xo.flags |= TFLITE_XNNPACK_DELEGATE_FLAG_QS8 | TFLITE_XNNPACK_DELEGATE_FLAG_QU8;
    else
      xo.flags &= ~(TFLITE_XNNPACK_DELEGATE_FLAG_QS8 | TFLITE_XNNPACK_DELEGATE_FLAG_QU8);
    c->xnn = TfLiteXNNPackDelegateCreate(&xo);
    if (c->interp->ModifyGraphWithDelegate(c->xnn) != kTfLiteOk) return nullptr;
  }
  if (o.extra && c->interp->ModifyGraphWithDelegate(o.extra) != kTfLiteOk) return nullptr;
  if (c->interp->AllocateTensors() != kTfLiteOk) return nullptr;
  return c;
}

inline int delegated_nodes(const tflite::Interpreter &in) {
  int n = 0;
  for (int idx : in.execution_plan()) {
    const auto *nr = in.node_and_registration(idx);
    if (nr && nr->second.builtin_code == kTfLiteBuiltinDelegate) ++n;
  }
  return n;
}

inline std::string op_name(const tflite::Model *m, int op_index) {
  const auto *sg = m->subgraphs()->Get(0);
  const auto *op = sg->operators()->Get(op_index);
  const auto *oc = m->operator_codes()->Get(op->opcode_index());
  return tflite::EnumNameBuiltinOperator(tflite::GetBuiltinCode(oc));
}

struct SingleOp {
  std::vector<uint8_t> buf;
  std::unique_ptr<tflite::FlatBufferModel> fb;
  std::vector<int> inputs, outputs;
};

inline std::unique_ptr<SingleOp> single_op_model(const std::vector<char> &model_buf, int op_index) {
  std::unique_ptr<tflite::ModelT> m(tflite::GetModel(model_buf.data())->UnPack());
  auto &sg = *m->subgraphs[0];
  auto op = std::move(sg.operators[op_index]);
  auto s = std::make_unique<SingleOp>();
  for (int t : op->inputs) {
    if (t < 0) continue;
    const uint32_t b = sg.tensors[t]->buffer;
    const bool constant = b != 0 && b < m->buffers.size() && !m->buffers[b]->data.empty();
    bool seen = false;
    for (int x : s->inputs) seen = seen || x == t;
    if (!constant && !seen) s->inputs.push_back(t);
  }
  s->outputs = op->outputs;
  sg.operators.clear();
  sg.operators.push_back(std::move(op));
  sg.inputs = s->inputs;
  sg.outputs = s->outputs;
  m->signature_defs.clear();
  flatbuffers::FlatBufferBuilder fbb;
  fbb.Finish(tflite::Model::Pack(fbb, m.get()), tflite::ModelIdentifier());
  s->buf.assign(fbb.GetBufferPointer(), fbb.GetBufferPointer() + fbb.GetSize());
  s->fb = tflite::FlatBufferModel::BuildFromBuffer(reinterpret_cast<const char *>(s->buf.data()), s->buf.size());
  if (!s->fb) return nullptr;
  return s;
}

struct TDiff {
  size_t bytes = 0, differ = 0;
  int maxd = 0;
  double sum = 0;
  void add(const int8_t *a, const int8_t *b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      const int d = std::abs((int)a[i] - (int)b[i]);
      ++bytes;
      sum += d;
      if (d) ++differ;
      if (d > maxd) maxd = d;
    }
  }
  void merge(const TDiff &o) {
    bytes += o.bytes;
    differ += o.differ;
    sum += o.sum;
    if (o.maxd > maxd) maxd = o.maxd;
  }
};

inline TDiff tensor_diff(const TfLiteTensor *a, const TfLiteTensor *b) {
  TDiff d;
  if (a && b && a->bytes == b->bytes && a->data.raw && b->data.raw) d.add(a->data.int8, b->data.int8, a->bytes);
  return d;
}

inline std::vector<std::vector<char>> make_input(const tflite::Interpreter &in, const std::string &spec, std::string &err) {
  if (spec.rfind("rand:", 0) == 0) return random_inputs(in, std::atoi(spec.c_str() + 5));
  const TfLiteTensor *it = in.tensor(in.inputs()[0]);
  const int ih = it->dims->data[1], iw = it->dims->data[2], ic = it->dims->size > 3 ? it->dims->data[3] : 1;
  const int want = ic == 1 ? 1 : 3;
  int w = 0, h = 0, c = 0;
  uint8_t *px = stbi_load(spec.c_str(), &w, &h, &c, want);
  if (!px) {
    err = std::string("cannot decode ") + spec + " (" + stbi_failure_reason() + ")";
    return {};
  }
  const auto rs = crop_resize(px, w, h, want, iw, ih);
  stbi_image_free(px);
  return {quantize_pixels(rs, want, it->params.scale, it->params.zero_point, it->bytes)};
}

inline double cosine(const std::vector<char> &a, const std::vector<char> &b, int zp) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    const double x = (int8_t)a[i] - zp, y = (int8_t)b[i] - zp;
    ab += x * y;
    aa += x * x;
    bb += y * y;
  }
  return aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : 1.0;
}

}
