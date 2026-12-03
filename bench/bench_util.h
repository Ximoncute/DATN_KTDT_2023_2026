#pragma once
#include <algorithm>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "npu_board.h"
#include "runner.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/interpreter_builder.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/kernels/register_ref.h"
#include "tensorflow/lite/model_builder.h"
#include "tflite_fixups.h"

namespace npu {

enum class CpuKind { Reference, Builtin, Xnnpack };

struct CpuInterp {
  std::unique_ptr<tflite::Interpreter> interp;
  TfLiteDelegate *xnn = nullptr;
  CpuInterp() = default;
  CpuInterp(const CpuInterp &) = delete;
  CpuInterp &operator=(const CpuInterp &) = delete;
  ~CpuInterp() {
    interp.reset();
    if (xnn) TfLiteXNNPackDelegateDelete(xnn);
  }
};

struct FlatModel {
  std::vector<char> buf;
  std::unique_ptr<tflite::FlatBufferModel> fb;
  bool load(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    buf.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    fix_quantized_dimension(buf);
    fb = tflite::FlatBufferModel::BuildFromBuffer(buf.data(), buf.size());
    return fb != nullptr;
  }
};

inline std::unique_ptr<CpuInterp> make_interp(const tflite::FlatBufferModel &fb, CpuKind kind, int threads, TfLiteDelegate *extra = nullptr) {
  auto c = std::make_unique<CpuInterp>();
  if (kind == CpuKind::Reference) {
    tflite::ops::builtin::BuiltinRefOpResolver r;
    tflite::InterpreterBuilder(fb, r)(&c->interp);
  } else {
    tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates r;
    tflite::InterpreterBuilder(fb, r)(&c->interp);
  }
  if (!c->interp) return nullptr;
  c->interp->SetNumThreads(threads);
  if (kind == CpuKind::Xnnpack) {
    TfLiteXNNPackDelegateOptions o = TfLiteXNNPackDelegateOptionsDefault();
    o.num_threads = threads;
    o.flags |= TFLITE_XNNPACK_DELEGATE_FLAG_QS8 | TFLITE_XNNPACK_DELEGATE_FLAG_QU8;
    c->xnn = TfLiteXNNPackDelegateCreate(&o);
    if (c->interp->ModifyGraphWithDelegate(c->xnn) != kTfLiteOk) return nullptr;
  }
  if (extra && c->interp->ModifyGraphWithDelegate(extra) != kTfLiteOk) return nullptr;
  if (c->interp->AllocateTensors() != kTfLiteOk) return nullptr;
  return c;
}

inline std::vector<std::vector<char>> random_inputs(const tflite::Interpreter &in, int seed) {
  std::mt19937 rng(seed);
  std::vector<std::vector<char>> v;
  for (int id : in.inputs()) {
    const TfLiteTensor *t = in.tensor(id);
    std::vector<char> b(t->bytes);
    for (auto &x : b) x = (char)(rng() & 0xff);
    v.push_back(std::move(b));
  }
  return v;
}

inline void put_inputs(tflite::Interpreter &in, const std::vector<std::vector<char>> &v) {
  for (size_t i = 0; i < in.inputs().size() && i < v.size(); ++i) {
    TfLiteTensor *t = in.tensor(in.inputs()[i]);
    std::copy(v[i].begin(), v[i].begin() + std::min(v[i].size(), t->bytes), t->data.raw);
  }
}

inline std::vector<std::vector<char>> get_outputs(const tflite::Interpreter &in) {
  std::vector<std::vector<char>> o;
  for (int id : in.outputs()) {
    const TfLiteTensor *t = in.tensor(id);
    o.emplace_back(t->data.raw, t->data.raw + t->bytes);
  }
  return o;
}

inline size_t count_diff(const std::vector<std::vector<char>> &a, const std::vector<std::vector<char>> &b) {
  size_t d = 0;
  for (size_t i = 0; i < std::max(a.size(), b.size()); ++i) {
    if (i >= a.size() || i >= b.size() || a[i].size() != b[i].size()) {
      d += 1u << 30;
      continue;
    }
    for (size_t k = 0; k < a[i].size(); ++k) d += a[i][k] != b[i][k];
  }
  return d;
}

inline double median_of(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

inline double pct_of(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(v.size() * q))];
}

class LockedBackend : public Backend {
 public:
  LockedBackend(Backend &b, std::mutex &m) : b_(b), m_(m) {}
  bool run_program(Ddr &ddr, uint32_t prog_addr, uint32_t count, std::string &err) override {
    std::lock_guard<std::mutex> g(m_);
    return b_.run_program(ddr, prog_addr, count, err);
  }

 private:
  Backend &b_;
  std::mutex &m_;
};

inline Ddr make_view(const Ddr &win, uint32_t base, size_t size) {
  Ddr d;
  d.base = base;
  d.ext = win.ext + (base - win.base);
  d.ext_size = size;
  return d;
}

}
