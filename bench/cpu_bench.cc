#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/interpreter_builder.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/kernels/register_ref.h"
#include "tensorflow/lite/model_builder.h"
#include "tflite_fixups.h"

enum class Backend { Reference, Builtin, Xnnpack };

struct Instance {
  std::unique_ptr<tflite::Interpreter> interp;
  TfLiteDelegate *delegate = nullptr;
  ~Instance() {
    interp.reset();
    if (delegate) TfLiteXNNPackDelegateDelete(delegate);
  }
};

static std::unique_ptr<Instance> make_instance(const tflite::FlatBufferModel &fb, Backend backend, int threads) {
  auto inst = std::make_unique<Instance>();
  if (backend == Backend::Reference) {
    tflite::ops::builtin::BuiltinRefOpResolver resolver;
    tflite::InterpreterBuilder(fb, resolver)(&inst->interp);
  } else {
    tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
    tflite::InterpreterBuilder(fb, resolver)(&inst->interp);
  }
  if (!inst->interp) return nullptr;
  inst->interp->SetNumThreads(threads);
  if (backend == Backend::Xnnpack) {
    TfLiteXNNPackDelegateOptions opts = TfLiteXNNPackDelegateOptionsDefault();
    opts.num_threads = threads;
    opts.flags |= TFLITE_XNNPACK_DELEGATE_FLAG_QS8 | TFLITE_XNNPACK_DELEGATE_FLAG_QU8;
    inst->delegate = TfLiteXNNPackDelegateCreate(&opts);
    if (inst->interp->ModifyGraphWithDelegate(inst->delegate) != kTfLiteOk) return nullptr;
  }
  if (inst->interp->AllocateTensors() != kTfLiteOk) return nullptr;
  std::mt19937 rng(1);
  for (int id : inst->interp->inputs()) {
    TfLiteTensor *t = inst->interp->tensor(id);
    for (size_t i = 0; i < t->bytes; ++i) t->data.raw[i] = (char)(rng() & 0xff);
  }
  return inst;
}

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static const char *backend_name(Backend b) {
  return b == Backend::Reference ? "reference" : b == Backend::Builtin ? "builtin" : "xnnpack";
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: cpu_bench <model.tflite> [runs] [warmup] [batch]\n");
    return 2;
  }
  const std::string path = argv[1];
  const int runs = argc > 2 ? std::atoi(argv[2]) : 100;
  const int warmup = argc > 3 ? std::atoi(argv[3]) : 10;
  const int batch = argc > 4 ? std::atoi(argv[4]) : 16;
  const std::string only = argc > 5 ? argv[5] : "";
  std::ifstream in(path, std::ios::binary);
  std::vector<char> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  npu::fix_quantized_dimension(buf);
  auto fb = tflite::FlatBufferModel::BuildFromBuffer(buf.data(), buf.size());
  if (!fb) {
    std::printf("cannot load %s\n", path.c_str());
    return 1;
  }
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  std::printf("model %s cores %u runs %d warmup %d\n", path.c_str(), hw, runs, warmup);
  std::printf("%-10s %-7s %12s %12s %12s\n", "backend", "threads", "median_ms", "p95_ms", "min_ms");
  for (Backend backend : {Backend::Builtin, Backend::Xnnpack, Backend::Reference}) {
    for (int threads : {1, 2}) {
      if (backend == Backend::Reference && threads == 2) continue;
      if (!only.empty() && only != backend_name(backend)) continue;
      auto inst = make_instance(*fb, backend, threads);
      if (!inst) {
        std::printf("%-10s %-7d unavailable\n", backend_name(backend), threads);
        continue;
      }
      const int n = backend == Backend::Reference ? std::max(3, runs / 20) : runs;
      const int wu = backend == Backend::Reference ? std::min(warmup, 1) : warmup;
      for (int i = 0; i < wu; ++i) inst->interp->Invoke();
      std::vector<double> times;
      for (int i = 0; i < n; ++i) {
        const double t0 = now_ms();
        if (inst->interp->Invoke() != kTfLiteOk) {
          std::printf("invoke failed\n");
          return 1;
        }
        times.push_back(now_ms() - t0);
      }
      std::sort(times.begin(), times.end());
      const double median = times[times.size() / 2];
      const double p95 = times[std::min(times.size() - 1, (size_t)(times.size() * 0.95))];
      std::printf("%-10s %-7d %12.3f %12.3f %12.3f\n", backend_name(backend), threads, median, p95, times.front());
      std::printf("%-10s %-7d execution plan %zu nodes after delegation\n", backend_name(backend), threads, inst->interp->execution_plan().size());
    }
  }
  std::printf("throughput: %d images, independent 1-thread interpreters\n", batch);
  for (Backend backend : {Backend::Builtin, Backend::Xnnpack}) {
    for (unsigned workers : {1u, 2u}) {
      if (!only.empty() && only != backend_name(backend)) continue;
      if (workers > hw) continue;
      std::vector<std::unique_ptr<Instance>> pool;
      for (unsigned w = 0; w < workers; ++w) pool.push_back(make_instance(*fb, backend, 1));
      if (!pool.back()) continue;
      for (auto &p : pool) p->interp->Invoke();
      const double t0 = now_ms();
      std::vector<std::thread> ths;
      for (unsigned w = 0; w < workers; ++w) {
        ths.emplace_back([&, w] {
          for (int i = (int)w; i < batch; i += (int)workers) pool[w]->interp->Invoke();
        });
      }
      for (auto &t : ths) t.join();
      const double total = now_ms() - t0;
      std::printf("%-10s workers %u: %.3f ms total, %.3f ms/image, %.2f images/s\n", backend_name(backend), workers, total, total / batch, 1000.0 * batch / total);
    }
  }
  return 0;
}
