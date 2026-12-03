#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

struct Row {
  int depth = 0;
  std::string name;
  std::vector<double> v;
};

static std::vector<std::string> split(const std::string &s) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == ';') {
      out.push_back(cur);
      cur.clear();
    } else {
      cur += c;
    }
  }
  out.push_back(cur);
  return out;
}

static std::string trim(const std::string &s) {
  const size_t a = s.find_first_not_of(' '), b = s.find_last_not_of(' ');
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

static std::string group_key(const std::string &name) {
  return std::regex_replace(name, std::regex("\\[[0-9]+\\]"), "[]");
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: fit_report <fit.rpt> <fit.summary> <root entity, e.g. npu_top:npu_0> [depth]\n");
    return 2;
  }
  const std::string root = argv[3];
  const int maxd = argc > 4 ? std::atoi(argv[4]) : 2;
  std::ifstream in(argv[1]);
  if (!in) {
    std::fprintf(stderr, "fit_report: cannot read %s\n", argv[1]);
    return 1;
  }
  std::string line;
  bool in_table = false;
  std::vector<std::string> head;
  std::vector<Row> rows;
  while (std::getline(in, line)) {
    if (!in_table) {
      if (line.find("; Fitter Resource Utilization by Entity") == 0) in_table = true;
      continue;
    }
    if (line.find("; Compilation Hierarchy Node") == 0) {
      for (auto &h : split(line)) head.push_back(trim(h));
      continue;
    }
    if (line.empty() || (line[0] == '+' && !rows.empty() && line.find("Note:") != std::string::npos)) break;
    if (line[0] != ';') {
      if (!rows.empty() && line[0] != '+') break;
      continue;
    }
    const auto cols = split(line);
    if (cols.size() < 3) continue;
    const size_t bar = cols[1].find('|');
    if (bar == std::string::npos) continue;
    Row r;
    r.depth = (int)bar;
    std::string n = trim(cols[1]);
    n = n.substr(1);
    if (!n.empty() && n.back() == '|') n.pop_back();
    r.name = n;
    for (size_t i = 2; i < cols.size(); ++i) r.v.push_back(std::atof(trim(cols[i]).c_str()));
    rows.push_back(r);
  }
  auto col = [&](const std::string &want) {
    for (size_t i = 2; i < head.size(); ++i)
      if (head[i].find(want) == 0) return (int)i - 2;
    return -1;
  };
  const int c_alm = col("ALMs needed"), c_reg = col("Dedicated Logic Registers"), c_bits = col("Block Memory Bits"), c_m10k = col("M10Ks"), c_dsp = col("DSP Blocks");
  if (rows.empty() || c_alm < 0 || c_m10k < 0) {
    std::fprintf(stderr, "fit_report: entity table not found or columns missing\n");
    return 1;
  }
  size_t ri = 0;
  while (ri < rows.size() && rows[ri].name != root) ++ri;
  if (ri == rows.size()) {
    std::fprintf(stderr, "fit_report: entity %s not found\n", root.c_str());
    return 1;
  }
  const int base = rows[ri].depth, step = 3;
  auto val = [&](const Row &r, int c) { return c >= 0 && c < (int)r.v.size() ? r.v[c] : 0.0; };
  std::printf("| Khối (module:instance) | Số instance | ALM | Thanh ghi | M10K | Bit RAM | DSP |\n|---|---|---|---|---|---|---|\n");
  auto print = [&](const std::string &label, int n, double a, double rg, double m, double b, double d) {
    std::printf("| %s | %d | %.1f | %.0f | %.0f | %.0f | %.0f |\n", label.c_str(), n, a, rg, m, b, d);
  };
  const Row &R = rows[ri];
  print(R.name, 1, val(R, c_alm), val(R, c_reg), val(R, c_m10k), val(R, c_bits), val(R, c_dsp));
  std::vector<std::string> order;
  std::map<std::string, std::vector<double>> sum;
  std::map<std::string, int> cnt;
  std::vector<std::string> parent(maxd + 1);
  for (size_t i = ri + 1; i < rows.size() && rows[i].depth > base; ++i) {
    const int lvl = (rows[i].depth - base) / step;
    if (lvl < 1 || lvl > maxd) continue;
    parent[lvl] = group_key(rows[i].name);
    std::string key;
    for (int l = 1; l <= lvl; ++l) key += (l > 1 ? " / " : "") + parent[l];
    if (!sum.count(key)) {
      order.push_back(key);
      sum[key] = std::vector<double>(5, 0.0);
    }
    auto &s = sum[key];
    s[0] += val(rows[i], c_alm);
    s[1] += val(rows[i], c_reg);
    s[2] += val(rows[i], c_m10k);
    s[3] += val(rows[i], c_bits);
    s[4] += val(rows[i], c_dsp);
    ++cnt[key];
  }
  {
    std::vector<double> own = {val(R, c_alm), val(R, c_reg), val(R, c_m10k), val(R, c_bits), val(R, c_dsp)};
    for (const auto &k : order)
      if (k.find(" / ") == std::string::npos)
        for (int j = 0; j < 5; ++j) own[j] -= sum[k][j];
    print("phần riêng của " + R.name + " (CSR, giải mã lệnh, điều khiển, nối dây)", 1, own[0], own[1], own[2], own[3], own[4]);
  }
  for (const auto &k : order) {
    const auto &s = sum[k];
    const size_t lv = std::count(k.begin(), k.end(), '/');
    print(std::string(lv * 2, ' ') + (lv ? "↳ " : "") + k.substr(k.rfind("/ ") == std::string::npos ? 0 : k.rfind("/ ") + 2), cnt[k], s[0], s[1], s[2], s[3], s[4]);
  }
  const Row &top = rows[0];
  std::printf("\nCả thiết kế (%s): ALM %.1f, thanh ghi %.0f, M10K %.0f, bit RAM %.0f, DSP %.0f\n", top.name.c_str(), val(top, c_alm), val(top, c_reg), val(top, c_m10k), val(top, c_bits),
              val(top, c_dsp));
  double cap_alm = 0, cap_m10k = 0, cap_dsp = 0;
  {
    std::ifstream s0(argv[2]);
    std::string l;
    auto cap = [](const std::string &x) {
      const size_t p = x.find("/ ");
      if (p == std::string::npos) return 0.0;
      std::string d;
      for (size_t i = p + 2; i < x.size() && (std::isdigit((unsigned char)x[i]) || x[i] == ','); ++i)
        if (x[i] != ',') d += x[i];
      return std::atof(d.c_str());
    };
    while (std::getline(s0, l)) {
      if (l.find("Logic utilization") != std::string::npos) cap_alm = cap(l);
      if (l.find("Total RAM Blocks") != std::string::npos) cap_m10k = cap(l);
      if (l.find("Total DSP") != std::string::npos) cap_dsp = cap(l);
    }
  }
  std::printf("%s so với chip 5CSXFC6D6F31C6: ALM %.1f%% (%.1f / %.0f), M10K %.1f%% (%.0f / %.0f), DSP %.1f%% (%.0f / %.0f)\n", R.name.c_str(), 100 * val(R, c_alm) / cap_alm,
              val(R, c_alm), cap_alm, 100 * val(R, c_m10k) / cap_m10k, val(R, c_m10k), cap_m10k, 100 * val(R, c_dsp) / cap_dsp, val(R, c_dsp), cap_dsp);
  std::ifstream sm(argv[2]);
  std::printf("\nTóm tắt Fitter (%s):\n", argv[2]);
  while (std::getline(sm, line))
    if (line.find("Logic utilization") != std::string::npos || line.find("Total registers") != std::string::npos || line.find("Total block memory") != std::string::npos ||
        line.find("Total RAM Blocks") != std::string::npos || line.find("Total DSP") != std::string::npos || line.find("Device") == 0)
      std::printf("  %s\n", line.c_str());
  return 0;
}
