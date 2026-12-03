#pragma once
#include <cstdarg>
#include <cstdio>

namespace npu {

class TeeLog {
 public:
  explicit TeeLog(const char *path) : f_(path ? std::fopen(path, "a") : nullptr) {}
  ~TeeLog() {
    if (f_) std::fclose(f_);
  }
  bool ok() const { return f_ != nullptr; }
  void printf(const char *fmt, ...) __attribute__((format(printf, 2, 3))) {
    va_list a;
    va_start(a, fmt);
    va_list b;
    va_copy(b, a);
    std::vprintf(fmt, a);
    std::fflush(stdout);
    if (f_) {
      std::vfprintf(f_, fmt, b);
      std::fflush(f_);
    }
    va_end(b);
    va_end(a);
  }

 private:
  std::FILE *f_;
};

}
