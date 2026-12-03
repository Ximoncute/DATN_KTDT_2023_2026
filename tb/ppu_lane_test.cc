#include <cstdint>
#include <cstdio>
#include <deque>
#include <limits>
#include <random>
#include <vector>

#include "Vnpu_ppu_lane.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "verilated.h"

struct Case {
  int32_t src, bias, mult;
  int shift, pre;
};

static int32_t expected(const Case &c) {
  const int32_t v = (int32_t)((uint32_t)c.src + (uint32_t)c.bias);
  const int32_t x = (int32_t)((uint32_t)v << c.pre);
  return tflite::MultiplyByQuantizedMultiplier(x, c.mult, c.shift);
}

int main(int argc, char **argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 200000;
  VerilatedContext ctx;
  Vnpu_ppu_lane lane(&ctx);
  std::mt19937 rng(7);
  std::uniform_int_distribution<int32_t> any(std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max());
  std::uniform_int_distribution<int32_t> qm(1 << 30, std::numeric_limits<int32_t>::max());
  std::uniform_int_distribution<int> sh(-31, 30), pre(0, 20), small(-300, 300), kind(0, 9);
  std::vector<Case> cases;
  const int32_t edge[] = {0, 1, -1, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(), 1 << 30, -(1 << 30)};
  for (int32_t a : edge)
    for (int32_t m : edge)
      for (int s = -31; s <= 30; ++s)
        if (s <= 0 || a == 0 || a == 1 || a == -1) cases.push_back({a, 0, m, s, 0});
  for (int i = 0; i < n; ++i) {
    const int k = kind(rng);
    Case c;
    if (k < 6) {
      c = {any(rng) >> (k * 4), any(rng) >> 8, qm(rng), sh(rng), 0};
      if (c.shift > 0) {
        c.src >>= c.shift + 1;
        c.bias >>= c.shift + 1;
      }
    } else if (k < 9) {
      c = {small(rng), small(rng), qm(rng), -(int)(rng() % 32), pre(rng)};
    } else {
      c = {any(rng), any(rng), any(rng), -(int)(rng() % 32), 0};
    }
    cases.push_back(c);
  }
  std::deque<size_t> inflight;
  size_t issued = 0, checked = 0, fails = 0;
  lane.clk = 0;
  lane.eval();
  while (checked < cases.size()) {
    if (issued < cases.size()) {
      const Case &c = cases[issued];
      lane.in_valid = 1;
      lane.in_src = (uint32_t)c.src;
      lane.in_bias = (uint32_t)c.bias;
      lane.in_mult = (uint32_t)c.mult;
      lane.in_shift = (uint8_t)(int8_t)c.shift;
      lane.in_preshift = c.pre;
      inflight.push_back(issued++);
    } else {
      lane.in_valid = 0;
    }
    lane.clk = 1;
    lane.eval();
    lane.clk = 0;
    lane.eval();
    if (lane.out_valid) {
      const size_t idx = inflight.front();
      inflight.pop_front();
      const int32_t got = (int32_t)lane.out_val;
      const int32_t exp = expected(cases[idx]);
      if (got != exp) {
        if (fails < 10) {
          const Case &c = cases[idx];
          std::printf("ppu-lane mismatch src %d bias %d mult %d shift %d pre %d: rtl %d tflite %d\n", c.src, c.bias, c.mult, c.shift, c.pre, got, exp);
        }
        ++fails;
      }
      ++checked;
    }
  }
  std::printf("ppu-lane: %zu cases, %zu mismatches vs tflite::MultiplyByQuantizedMultiplier %s\n", checked, fails, fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
