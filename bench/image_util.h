#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace npu {

inline std::vector<uint8_t> crop_resize(const uint8_t *img, int w, int h, int ch, int ow, int oh) {
  const int side = std::min(w, h);
  const double x0 = (w - side) / 2.0, y0 = (h - side) / 2.0;
  std::vector<uint8_t> out((size_t)ow * oh * ch);
  for (int y = 0; y < oh; ++y)
    for (int x = 0; x < ow; ++x) {
      const double sx = x0 + (x + 0.5) * side / ow - 0.5;
      const double sy = y0 + (y + 0.5) * side / oh - 0.5;
      const int ix = std::max(0, std::min(w - 1, (int)std::floor(sx)));
      const int iy = std::max(0, std::min(h - 1, (int)std::floor(sy)));
      const int jx = std::min(w - 1, ix + 1), jy = std::min(h - 1, iy + 1);
      const double fx = std::max(0.0, std::min(1.0, sx - ix)), fy = std::max(0.0, std::min(1.0, sy - iy));
      for (int c = 0; c < ch; ++c) {
        const double a = img[((size_t)iy * w + ix) * ch + c], b = img[((size_t)iy * w + jx) * ch + c];
        const double p = img[((size_t)jy * w + ix) * ch + c], q = img[((size_t)jy * w + jx) * ch + c];
        const double v = (a * (1 - fx) + b * fx) * (1 - fy) + (p * (1 - fx) + q * fx) * fy;
        out[((size_t)y * ow + x) * ch + c] = (uint8_t)std::lround(std::max(0.0, std::min(255.0, v)));
      }
    }
  return out;
}

inline std::vector<char> quantize_pixels(const std::vector<uint8_t> &px, int ch, double scale, int zp, size_t bytes) {
  std::vector<char> q(bytes);
  const bool unit_range = (-128 - zp) * scale > -0.5;
  for (size_t i = 0; i < px.size() && i < bytes; ++i) {
    long v;
    if (ch == 3) {
      const double x = unit_range ? px[i] / 255.0 : px[i] / 127.5 - 1.0;
      v = std::lround(x / scale) + zp;
    } else {
      v = (long)px[i] - 128;
    }
    q[i] = (char)std::max(-128L, std::min(127L, v));
  }
  return q;
}

}
