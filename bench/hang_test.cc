#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "bench_util.h"
#include "compiler.h"
#include "npu_board.h"
#include "npu_delegate.h"
#include "npu_isa.h"
#include "tee_log.h"

using namespace npu;
using namespace npu_isa;

static void show_csr(TeeLog &log, BoardNpu &npu, const char *when) {
  log.printf("  %-34s STATUS 0x%08x PC %u ERR_CODE %u\n", when, npu.rd(CSR_STATUS), npu.rd(CSR_PC), npu.rd(CSR_ERR_CODE));
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: hang_test <log> <model.tflite> [forced timeout ms, default 0.05] [recovery runs, default 5]\n");
    return 2;
  }
  TeeLog log(argv[1]);
  const std::string path = argv[2];
  const double forced = argc > 3 ? std::atof(argv[3]) : 0.05;
  const int runs = argc > 4 ? std::atoi(argv[4]) : 5;
  FlatModel fm;
  if (!fm.load(path)) {
    log.printf("hang_test FAIL: cannot load %s\n", path.c_str());
    return 1;
  }
  const Model model = load_model(path);
  const Compiled comp = compile_model(model);
  auto ref = make_interp(*fm.fb, CpuKind::Reference, 1);
  const auto inputs = random_inputs(*ref->interp, 1);
  put_inputs(*ref->interp, inputs);
  ref->interp->Invoke();
  const auto want = get_outputs(*ref->interp);
  ref.reset();

  std::string err;
  BoardNpu npu;
  if (!npu.open(err)) {
    log.printf("hang_test FAIL: %s\n", err.c_str());
    return 1;
  }
  BoardBackend hw(npu);
  DelegateContext dc;
  prepare_delegate_context(dc, model, comp, hw, npu.ddr());
  TfLiteDelegate *d = create_npu_delegate(&dc);
  auto nin = make_interp(*fm.fb, CpuKind::Builtin, 2, d);
  if (!nin) {
    log.printf("hang_test FAIL: NPU delegate rejected (%s)\n", dc.error.c_str());
    return 1;
  }
  put_inputs(*nin->interp, inputs);
  log.printf("hang_test %s: normal timeout %.0f ms, forced timeout %.3f ms, %d recovery runs\n", path.c_str(), hw.timeout_ms, forced, runs);

  int step = 0;
  auto attempt = [&](const char *what) {
    ++step;
    dc.error.clear();
    const double t0 = now_ms();
    const bool ok = nin->interp->Invoke() == kTfLiteOk;
    const double ms = now_ms() - t0;
    const size_t diff = ok ? count_diff(get_outputs(*nin->interp), want) : 0;
    log.printf("step %d %-30s invoke %s in %.3f ms%s%s, output bytes differing from reference %zu\n", step, what, ok ? "ok" : "FAILED", ms, ok ? "" : ": ", ok ? "" : dc.error.c_str(),
               diff);
    show_csr(log, npu, "CSR after");
    return ok && diff == 0;
  };

  show_csr(log, npu, "CSR before");
  const bool before = attempt("normal run");
  bool forced_ok = false;
  if (forced > 0) {
    hw.timeout_ms = forced;
    forced_ok = attempt("forced timeout");
    hw.timeout_ms = 20000.0;
  }
  int good = 0;
  for (int i = 0; i < runs; ++i) good += attempt("recovery run") ? 1 : 0;
  log.printf("summary: normal run %s, forced-timeout run %s (expected FAILED), recovery runs correct %d of %d\n", before ? "ok" : "FAILED",
             forced > 0 ? (forced_ok ? "ok" : "FAILED") : "skipped", good, runs);
  nin.reset();
  delete_npu_delegate(d);
  const bool pass = before && !forced_ok && good == runs;
  log.printf("hang_test %s\n", pass ? "PASS" : (before && forced > 0 && !forced_ok ? "NEEDS_FPGA_RELOAD" : "FAIL"));
  return pass ? 0 : (before && forced > 0 && !forced_ok ? 4 : 1);
}
