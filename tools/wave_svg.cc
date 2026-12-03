#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct Change {
  long long t;
  unsigned long long v;
  bool x;
};

struct Sig {
  std::string path, label;
  char kind = 'b';
  int width = 1;
  std::vector<Change> ch;
};

static std::string opc_name(unsigned long long v) {
  switch (v) {
    case 0: return "NOP";
    case 1: return "HALT";
    case 2: return "WAIT";
    case 16: return "DMA_LD";
    case 17: return "DMA_ST";
    case 32: return "CONV";
    case 33: return "DWCONV";
    case 34: return "ELTWISE";
    case 35: return "POOLMAX";
  }
  char b[24];
  std::snprintf(b, sizeof b, "0x%02llx", v);
  return b;
}

static std::string state_name(unsigned long long v) {
  static const char *n[] = {"IDLE", "SETUP", "LOAD0", "RUN", "DRAIN", "FIN"};
  return v < 6 ? n[v] : std::to_string(v);
}

static std::string seq_name(unsigned long long v) {
  static const char *n[] = {"IDLE", "START", "RUN", "HALT", "ERR"};
  return v < 5 ? n[v] : std::to_string(v);
}

static std::string text_of(const Sig &s, unsigned long long v) {
  char b[32];
  switch (s.kind) {
    case 'o': return opc_name(v);
    case 's': return state_name(v);
    case 'q': return seq_name(v);
    case 'u': return std::to_string(v);
  }
  std::snprintf(b, sizeof b, "%llx", v);
  return b;
}

static std::string esc(const std::string &s) {
  std::string o;
  for (char c : s) {
    if (c == '<') o += "&lt;";
    else if (c == '>') o += "&gt;";
    else if (c == '&') o += "&amp;";
    else o += c;
  }
  return o;
}

int main(int argc, char **argv) {
  if (argc < 7) {
    std::fprintf(stderr, "usage: wave_svg <in.vcd> <out.svg> <t0 ns> <t1 ns> <title> <path=label:kind>... [@mark=path]\n");
    return 2;
  }
  const long long t0 = std::atoll(argv[3]) * 1000, t1 = std::atoll(argv[4]) * 1000;
  const std::string title = argv[5];
  std::vector<Sig> sigs;
  std::vector<std::string> marks;
  for (int i = 6; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("@mark=", 0) == 0) {
      marks.push_back(a.substr(6));
      continue;
    }
    Sig s;
    const size_t eq = a.find('='), co = a.rfind(':');
    s.path = a.substr(0, eq);
    s.label = eq == std::string::npos ? s.path : a.substr(eq + 1, co - eq - 1);
    s.kind = co == std::string::npos ? 'b' : a[co + 1];
    sigs.push_back(s);
  }
  std::vector<Sig> msig(marks.size());
  for (size_t i = 0; i < marks.size(); ++i) msig[i].path = marks[i];
  std::ifstream in(argv[1]);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", argv[1]);
    return 1;
  }
  std::map<std::string, std::vector<Sig *>> by_id;
  std::vector<std::string> scope;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::string k;
    ss >> k;
    if (k == "$scope") {
      std::string ty, nm;
      ss >> ty >> nm;
      scope.push_back(nm);
    } else if (k == "$upscope") {
      if (!scope.empty()) scope.pop_back();
    } else if (k == "$var") {
      std::string ty, id, nm;
      int w;
      ss >> ty >> w >> id >> nm;
      std::string full;
      for (auto &p : scope) full += p + ".";
      full += nm;
      for (auto &s : sigs)
        if (s.path == full) {
          s.width = w;
          by_id[id].push_back(&s);
        }
      for (auto &s : msig)
        if (s.path == full) by_id[id].push_back(&s);
    } else if (k == "$enddefinitions") {
      break;
    }
  }
  for (auto &s : sigs)
    if (!s.width || std::none_of(by_id.begin(), by_id.end(), [&](auto &e) {
          for (auto *p : e.second)
            if (p == &s) return true;
          return false;
        })) {
      std::fprintf(stderr, "signal not found: %s\n", s.path.c_str());
      return 1;
    }
  long long now = 0;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    if (line[0] == '#') {
      now = std::atoll(line.c_str() + 1);
      if (now > t1) break;
      continue;
    }
    std::string val, id;
    if (line[0] == 'b' || line[0] == 'B') {
      const size_t sp = line.find(' ');
      val = line.substr(1, sp - 1);
      id = line.substr(sp + 1);
    } else if (line[0] == '0' || line[0] == '1' || line[0] == 'x' || line[0] == 'z') {
      val = line.substr(0, 1);
      id = line.substr(1);
    } else {
      continue;
    }
    auto it = by_id.find(id);
    if (it == by_id.end()) continue;
    unsigned long long v = 0;
    bool x = false;
    for (char c : val) {
      v = v << 1 | (c == '1');
      x = x || c == 'x' || c == 'z';
    }
    for (Sig *s : it->second) {
      if (!s->ch.empty() && s->ch.back().t == now) s->ch.back() = {now, v, x};
      else s->ch.push_back({now, v, x});
    }
  }
  const int lw = 190, pw = 1180, rh = 26, top = 56;
  const int H = top + rh * (int)sigs.size() + 40;
  const int W = lw + pw + 20;
  auto X = [&](long long t) { return lw + (double)(t - t0) * pw / (double)(t1 - t0); };
  std::ofstream o(argv[2]);
  o << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << W << "\" height=\"" << H << "\" font-family=\"DejaVu Sans Mono, monospace\" font-size=\"11\">\n";
  o << "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n";
  o << "<text x=\"10\" y=\"20\" font-size=\"14\" font-family=\"DejaVu Sans, sans-serif\" font-weight=\"bold\">" << esc(title) << "</text>\n";
  const double span_ns = (t1 - t0) / 1000.0;
  double step = 1;
  while (span_ns / step > 12) step *= (std::to_string((long long)step)[0] == '2') ? 2.5 : 2;
  for (double tn = std::ceil(t0 / 1000.0 / step) * step; tn * 1000 <= t1; tn += step) {
    const double x = X((long long)(tn * 1000));
    o << "<line x1=\"" << x << "\" y1=\"" << top - 8 << "\" x2=\"" << x << "\" y2=\"" << H - 30 << "\" stroke=\"#e4e4e4\"/>\n";
    char b[32];
    if (step >= 1000) std::snprintf(b, sizeof b, "%.0f us", tn / 1000);
    else if (step >= 100) std::snprintf(b, sizeof b, "%.1f us", tn / 1000);
    else std::snprintf(b, sizeof b, "%.0f ns", tn);
    o << "<text x=\"" << x + 2 << "\" y=\"" << top - 12 << "\" fill=\"#666\">" << b << "</text>\n";
  }
  for (auto &m : msig)
    for (size_t i = 1; i < m.ch.size(); ++i)
      if (m.ch[i].v && !m.ch[i - 1].v && m.ch[i].t >= t0 && m.ch[i].t <= t1) {
        const double x = X(m.ch[i].t);
        o << "<line x1=\"" << x << "\" y1=\"" << top - 6 << "\" x2=\"" << x << "\" y2=\"" << H - 30 << "\" stroke=\"#c0392b\" stroke-dasharray=\"3,3\"/>\n";
      }
  for (size_t r = 0; r < sigs.size(); ++r) {
    const Sig &s = sigs[r];
    const double y0 = top + rh * (double)r, yh = y0 + 5, yl = y0 + rh - 5, ym = (yh + yl) / 2;
    if (r % 2) o << "<rect x=\"0\" y=\"" << y0 << "\" width=\"" << W << "\" height=\"" << rh << "\" fill=\"#f6f8fb\"/>\n";
    o << "<text x=\"" << lw - 8 << "\" y=\"" << ym + 4 << "\" text-anchor=\"end\">" << esc(s.label) << "</text>\n";
    std::vector<Change> seg;
    unsigned long long cur = 0;
    bool curx = true;
    for (auto &c : s.ch) {
      if (c.t <= t0) {
        cur = c.v;
        curx = c.x;
      } else if (c.t <= t1) {
        seg.push_back(c);
      }
    }
    seg.insert(seg.begin(), {t0, cur, curx});
    seg.push_back({t1, 0, false});
    if (s.width == 1) {
      std::ostringstream pts;
      for (size_t i = 0; i + 1 < seg.size(); ++i) {
        const double y = seg[i].v ? yh : yl;
        pts << X(seg[i].t) << "," << y << " " << X(seg[i + 1].t) << "," << y << " ";
      }
      o << "<polyline fill=\"none\" stroke=\"#1f6fb2\" stroke-width=\"1.2\" points=\"" << pts.str() << "\"/>\n";
      std::ostringstream fill;
      for (size_t i = 0; i + 1 < seg.size(); ++i)
        if (seg[i].v) {
          const double a = X(seg[i].t), b = X(seg[i + 1].t);
          fill << "<rect x=\"" << a << "\" y=\"" << yh << "\" width=\"" << std::max(0.6, b - a) << "\" height=\"" << yl - yh << "\" fill=\"#1f6fb2\" fill-opacity=\"0.18\"/>";
        }
      o << fill.str() << "\n";
    } else {
      for (size_t i = 0; i + 1 < seg.size(); ++i) {
        const double a = X(seg[i].t), b = X(seg[i + 1].t);
        const double d = std::min(3.0, (b - a) / 2);
        const bool zero = !seg[i].x && seg[i].v == 0 && (s.kind == 'x' || s.kind == 'u');
        const char *col = seg[i].x ? "#c0392b" : (s.kind == 'o' ? "#fde9d9" : s.kind == 's' || s.kind == 'q' ? "#e2f0d9" : "#eef3fb");
        o << "<polygon points=\"" << a << "," << ym << " " << a + d << "," << yh << " " << b - d << "," << yh << " " << b << "," << ym << " " << b - d << "," << yl << " " << a + d << "," << yl
          << "\" fill=\"" << (zero ? "#ffffff" : col) << "\" stroke=\"#555566\" stroke-width=\"0.8\"/>";
        const std::string t = seg[i].x ? "x" : text_of(s, seg[i].v);
        if ((b - a) > 7.0 * t.size() + 6) o << "<text x=\"" << (a + b) / 2 << "\" y=\"" << ym + 4 << "\" text-anchor=\"middle\">" << esc(t) << "</text>";
        o << "\n";
      }
    }
  }
  o << "<text x=\"" << lw << "\" y=\"" << H - 10 << "\" fill=\"#666\" font-family=\"DejaVu Sans, sans-serif\">Nguồn: " << esc(argv[1])
    << " (Verilator, lớp CONV_2D số 2 của person_detect, 100 MHz). Vạch đỏ đứt: cạnh lên c_start (bắt đầu một lệnh tính).</text>\n";
  o << "</svg>\n";
  std::printf("wave_svg: %s, %zu signals, %.0f..%.0f ns\n", argv[2], sigs.size(), t0 / 1000.0, t1 / 1000.0);
  return 0;
}
