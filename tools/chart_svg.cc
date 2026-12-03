#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct Panel {
  std::string title;
  std::vector<std::string> cats;
  std::vector<std::vector<double>> val;
};

struct Chart {
  std::string title, unit, note;
  std::vector<std::string> series;
  std::vector<Panel> panels;
  int decimals = 1;
  int color0 = 0;
};

static const char *kColor[] = {"#257de0", "#f47230", "#00b894", "#f2a600"};

static std::string esc(const std::string &s) {
  std::string o;
  for (char c : s) {
    if (c == '&') o += "&amp;";
    else if (c == '<') o += "&lt;";
    else if (c == '>') o += "&gt;";
    else o += c;
  }
  return o;
}

static size_t u8len(const std::string &s) {
  size_t n = 0;
  for (unsigned char c : s)
    if ((c & 0xC0) != 0x80) ++n;
  return n;
}

static double nice_step(double mx) {
  if (mx <= 0) return 1;
  const double raw = mx / 5;
  const double p = std::pow(10, std::floor(std::log10(raw)));
  const double f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p;
}

static std::string fmt(double v, int d) {
  char b[64];
  std::snprintf(b, sizeof b, "%.*f", d, v);
  return b;
}

static bool write_svg(const Chart &c, const std::string &out) {
  size_t maxlab = 8;
  for (const auto &p : c.panels)
    for (const auto &s : p.cats) maxlab = std::max(maxlab, u8len(s));
  const int W = 960, lab = std::min<int>(330, 12 + (int)maxlab * 7), plotx = lab + 10, plotw = W - plotx - 90;
  const int ns = (int)c.series.size(), bh = 13, gap = 2, rowh = ns * bh + (ns - 1) * gap + 10;
  std::ostringstream body;
  int y = 58;
  if (ns > 1) {
    int lx = plotx;
    for (int s = 0; s < ns; ++s) {
      body << "<rect x='" << lx << "' y='" << y - 10 << "' width='12' height='12' rx='2' fill='" << kColor[(s + c.color0) % 4] << "'/>";
      body << "<text x='" << lx + 17 << "' y='" << y << "' class='t'>" << esc(c.series[s]) << "</text>";
      lx += 30 + (int)u8len(c.series[s]) * 7;
    }
    y += 16;
  }
  for (const auto &p : c.panels) {
    double mx = 0;
    for (const auto &r : p.val)
      for (double v : r) mx = std::max(mx, v);
    const double step = nice_step(mx);
    const double top = std::max(step, std::ceil(mx / step) * step);
    if (!p.title.empty()) {
      y += 14;
      body << "<text x='12' y='" << y << "' class='h'>" << esc(p.title) << "</text>";
      y += 8;
    }
    const int y0 = y + 6, h = (int)p.cats.size() * rowh;
    for (double t = 0; t <= top + step / 2; t += step) {
      const double x = plotx + plotw * t / top;
      body << "<line x1='" << x << "' y1='" << y0 << "' x2='" << x << "' y2='" << y0 + h << "' class='g'/>";
      body << "<text x='" << x << "' y='" << y0 + h + 14 << "' class='a' text-anchor='middle'>" << fmt(t, step < 1 ? (step < 0.1 ? 2 : 1) : 0) << "</text>";
    }
    for (size_t i = 0; i < p.cats.size(); ++i) {
      const int ry = y0 + (int)i * rowh + 5;
      body << "<text x='" << lab << "' y='" << ry + (ns * bh + (ns - 1) * gap) / 2 + 4 << "' class='t' text-anchor='end'>" << esc(p.cats[i]) << "</text>";
      for (int s = 0; s < ns; ++s) {
        const double v = p.val[s][i];
        const double w = std::max(0.0, plotw * v / top);
        const int by = ry + s * (bh + gap);
        body << "<path d='M" << plotx << "," << by << " h" << std::max(0.0, w - 4) << " q4,0 4,4 v" << bh - 8 << " q0,4 -4,4 h" << -std::max(0.0, w - 4) << " z' fill='"
             << kColor[(s + c.color0) % 4] << "'><title>" << esc(p.cats[i]) << " / " << esc(c.series[s]) << ": " << fmt(v, c.decimals) << " " << esc(c.unit) << "</title></path>";
        body << "<text x='" << plotx + w + 4 << "' y='" << by + bh - 2 << "' class='v'>" << fmt(v, c.decimals) << "</text>";
      }
    }
    body << "<line x1='" << plotx << "' y1='" << y0 << "' x2='" << plotx << "' y2='" << y0 + h << "' class='b'/>";
    y = y0 + h + 22;
  }
  y += 10;
  body << "<text x='" << plotx + plotw / 2 << "' y='" << y << "' class='a' text-anchor='middle'>" << esc(c.unit) << "</text>";
  y += 8;
  std::istringstream ns_(c.note);
  std::string line;
  while (std::getline(ns_, line)) {
    y += 15;
    body << "<text x='12' y='" << y << "' class='n'>" << esc(line) << "</text>";
  }
  const int H = y + 14;
  std::ofstream f(out);
  if (!f) return false;
  f << "<svg xmlns='http://www.w3.org/2000/svg' width='" << W << "' height='" << H << "' viewBox='0 0 " << W << " " << H << "' font-family='DejaVu Sans, Arial, sans-serif'>"
    << "<style>.t{font-size:12px;fill:#191919}.h{font-size:13px;font-weight:bold;fill:#191919}.a{font-size:11px;fill:#666666}.v{font-size:11px;fill:#191919}"
    << ".n{font-size:11px;fill:#666666}.g{stroke:#e6e6e6;stroke-width:1}.b{stroke:#666666;stroke-width:1}</style>"
    << "<rect width='100%' height='100%' fill='#ffffff'/>"
    << "<text x='12' y='26' font-size='16' font-weight='bold' fill='#191919'>" << esc(c.title) << "</text>" << body.str() << "</svg>\n";
  std::printf("chart_svg: %s (%zu panel, %d series)\n", out.c_str(), c.panels.size(), ns);
  return true;
}

static std::vector<std::string> read_lines(const std::string &p) {
  std::ifstream f(p);
  std::vector<std::string> v;
  std::string s;
  while (std::getline(f, s)) {
    if (!s.empty() && s.back() == '\r') s.pop_back();
    v.push_back(s);
  }
  return v;
}

static std::string trim(const std::string &s) {
  const size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

static std::vector<std::string> split(const std::string &s, char d) {
  std::vector<std::string> v;
  std::string cur;
  for (char c : s) {
    if (c == d) {
      v.push_back(trim(cur));
      cur.clear();
    } else cur += c;
  }
  v.push_back(trim(cur));
  return v;
}

static std::string model_label(const std::string &p) {
  if (p.find("mobilenet") != std::string::npos || p.find("mbv2") != std::string::npos) return "MobileNetV2";
  if (p.find("yolo") != std::string::npos) return "YOLOv3-tiny";
  if (p.find("person") != std::string::npos) return "person_detect";
  return p;
}

static std::string block_label(const std::string &n) {
  if (n.find("npu_ram_sdp") != std::string::npos) return "RAM trên chip (10 khối npu_ram_sdp)";
  if (n.find("u_compute") != std::string::npos) return "npu_compute (mảng 256 MAC)";
  if (n.find("u_ppu") != std::string::npos) return "npu_ppu (requant, kích hoạt)";
  if (n.find("u_rd") != std::string::npos) return "npu_rd (DMA đọc)";
  if (n.find("u_wr") != std::string::npos) return "npu_wr (DMA ghi)";
  if (n.find("phần riêng") != std::string::npos) return "npu_top riêng (CSR, giải mã, điều khiển)";
  return n;
}

static int mode_resources(const std::string &in, const std::string &out) {
  std::vector<std::string> order;
  std::map<std::string, std::vector<double>> acc;
  for (const auto &l : read_lines(in)) {
    if (l.size() < 3 || l[0] != '|' || l.find("↳") != std::string::npos || l.find("---") != std::string::npos) continue;
    auto f = split(l, '|');
    if (f.size() < 8 || f[1].find("npu_top:npu_0") == 0 || f[1].find("Khối") == 0) continue;
    const std::string k = block_label(f[1]);
    if (!acc.count(k)) {
      order.push_back(k);
      acc[k] = {0, 0, 0};
    }
    acc[k][0] += std::atof(f[3].c_str());
    acc[k][1] += std::atof(f[5].c_str());
    acc[k][2] += std::atof(f[7].c_str());
  }
  Chart c;
  c.title = "Tài nguyên FPGA của NPU theo khối (% của chip 5CSXFC6D6F31C6)";
  c.unit = "% tài nguyên của cả chip";
  c.series = {"ALM (41910)", "M10K (553)", "DSP (112)"};
  c.note = "Nguồn: báo cáo Fitter Quartus 18.1, logs/quartus/resources.md (make resources).";
  Panel p;
  p.val.assign(3, {});
  const double tot[3] = {41910, 553, 112};
  for (const auto &k : order) {
    p.cats.push_back(k);
    for (int s = 0; s < 3; ++s) p.val[s].push_back(100.0 * acc[k][s] / tot[s]);
  }
  c.panels.push_back(p);
  return write_svg(c, out) ? 0 : 1;
}

static int mode_power(const std::string &in, const std::string &out) {
  std::vector<std::string> order;
  std::map<std::string, double> acc;
  double total = 0, own = 0;
  for (const auto &l : read_lines(in)) {
    auto f = split(l, '|');
    if (f.size() < 3 || f[1].find("npu_") != 0) continue;
    if (f[1].find("npu_top") == 0) {
      total = std::atof(f[2].c_str());
      const size_t b = f[2].find('(');
      if (b != std::string::npos) own = std::atof(f[2].c_str() + b + 1);
      continue;
    }
    const std::string k = block_label(f[1]);
    if (!acc.count(k)) {
      order.push_back(k);
      acc[k] = 0;
    }
    acc[k] += std::atof(f[2].c_str());
  }
  if (total > 0) {
    order.push_back("npu_top riêng (CSR, giải mã, điều khiển)");
    acc[order.back()] = own;
  }
  Chart c;
  char tt[160];
  std::snprintf(tt, sizeof tt, "Công suất ước lượng theo khối của NPU (Quartus Power Analyzer), tổng NPU %.2f mW", total);
  c.title = tt;
  c.unit = "mW (ước lượng của công cụ, không đo trên board)";
  c.series = {"công suất nhiệt tổng của khối"};
  c.decimals = 1;
  c.note = "Nguồn: logs/quartus/power_npu.txt (make power). quartus_pow, vectorless, toggle rate đầu vào mặc định 12,5%;\nQuartus tự đánh giá độ tin cậy \"Low\". Không phải số đo trên board.";
  Panel p;
  p.val.assign(1, {});
  for (const auto &k : order) {
    p.cats.push_back(k);
    p.val[0].push_back(acc[k]);
  }
  c.panels.push_back(p);
  return write_svg(c, out) ? 0 : 1;
}

static double stat_median(const std::string &l) {
  const size_t a = l.find("median");
  return a == std::string::npos ? -1 : std::atof(l.c_str() + a + 6);
}

static int mode_latency(const std::string &out, int argc, char **argv) {
  Chart c;
  c.title = "Độ trễ một lần suy luận trên board (trung vị)";
  c.unit = "ms (nhỏ hơn là tốt hơn)";
  c.series = {"CPU XNNPACK 2 luồng", "NPU cả pipeline", "NPU lõi (bộ đếm chu kỳ)"};
  c.decimals = 2;
  c.note = "Nguồn: logs/danh_gia/rigor_<model>.txt (make eval-rigor). Mỗi panel có trục riêng.";
  for (int i = 0; i < argc; ++i) {
    double v[3] = {-1, -1, -1};
    for (const auto &l : read_lines(argv[i])) {
      if (l.find("(c) CPU XNNPACK QS8, block 1") != std::string::npos) v[0] = stat_median(l);
      if (l.find("(b) NPU full") != std::string::npos) v[1] = stat_median(l);
      if (l.find("(a) NPU core") != std::string::npos) v[2] = stat_median(l);
    }
    if (v[0] < 0 || v[1] < 0 || v[2] < 0) {
      std::fprintf(stderr, "chart_svg: %s thieu dong thong ke\n", argv[i]);
      return 1;
    }
    Panel p;
    p.title = model_label(argv[i]);
    p.cats = {"trung vị"};
    p.val = {{v[0]}, {v[1]}, {v[2]}};
    c.panels.push_back(p);
  }
  return write_svg(c, out) ? 0 : 1;
}

static int mode_layers(const std::string &in, const std::string &out) {
  const auto L = read_lines(in);
  size_t start = std::string::npos;
  for (size_t i = 0; i < L.size(); ++i)
    if (L[i].rfind("#   layer", 0) == 0) start = i;
  if (start == std::string::npos) {
    std::fprintf(stderr, "chart_svg: %s khong co bang layer\n", in.c_str());
    return 1;
  }
  Chart c;
  c.title = "Thời gian từng lớp: " + model_label(in);
  c.unit = "µs (nhỏ hơn là tốt hơn)";
  c.series = {"CPU XNNPACK 2 luồng", "NPU (chu kỳ / 100 MHz)"};
  c.decimals = 0;
  c.note = "Nguồn: " + in.substr(in.rfind('/') + 1) + " (make eval-layers). NPU chạy mỗi lớp như một chương trình riêng; CPU đo bằng profiler TFLite.";
  Panel p;
  p.val.assign(2, {});
  for (size_t i = start + 1; i < L.size() && !L[i].empty() && std::isdigit((unsigned char)L[i][0]); ++i) {
    std::istringstream s(L[i]);
    std::string idx, name;
    double mac, cyc, us, ut, mb, cpu;
    s >> idx >> name >> mac >> cyc >> us >> ut >> mb >> cpu;
    std::string n = name;
    if (n == "DEPTHWISE_CONV_2D") n = "DW";
    else if (n == "CONV_2D") n = "CONV";
    else if (n == "CONV_2D+LEAKY_RELU") n = "CONV+LeakyReLU";
    else if (n == "MAX_POOL_2D") n = "MAXPOOL";
    else if (n == "RESIZE_NEAREST_NEIGHBOR") n = "RESIZE";
    p.cats.push_back(idx + " " + n);
    p.val[0].push_back(cpu);
    p.val[1].push_back(us);
  }
  bool paired = false;
  for (double v : p.val[0]) paired = paired || v > 0;
  if (!paired) {
    p.val.erase(p.val.begin());
    c.series = {"NPU (chu kỳ / 100 MHz)"};
    c.color0 = 1;
    c.title = "Thời gian từng lớp trên NPU (chu kỳ / 100 MHz): " + model_label(in);
    c.note += "\nCPU không ghép 1:1 được với lớp NPU (NPU gộp CONV + LeakyReLU); so theo nhóm op ở tài liệu §9.2.";
  }
  c.panels.push_back(p);
  return write_svg(c, out) ? 0 : 1;
}

static int mode_accuracy(const std::string &in, const std::string &out) {
  Chart c;
  c.title = "Độ chính xác MobileNetV2 trên ảnh mẫu ImageNet có nhãn";
  c.unit = "% ảnh đúng";
  c.series = {"top-1", "top-5"};
  c.decimals = 1;
  Panel p;
  p.val.assign(2, {});
  int n = 0;
  for (const auto &l : read_lines(in)) {
    if (l.find("accuracy against truth labels (") != std::string::npos) n = std::atoi(l.c_str() + l.find('(') + 1);
    const size_t a = l.find("top-1 "), b = l.find("top-5 ");
    if (a == std::string::npos || b == std::string::npos || l.find('%') == std::string::npos) continue;
    const size_t p1 = l.find('(', a), p5 = l.find('(', b);
    p.cats.push_back(trim(l.substr(0, a)));
    p.val[0].push_back(std::atof(l.c_str() + p1 + 1));
    p.val[1].push_back(std::atof(l.c_str() + p5 + 1));
  }
  if (p.cats.empty()) {
    std::fprintf(stderr, "chart_svg: %s khong co dong top-1\n", in.c_str());
    return 1;
  }
  c.note = "Nguồn: " + in.substr(in.rfind('/') + 1) + " (make eval-images), " + std::to_string(n) + " ảnh có nhãn (ảnh mẫu, mỗi lớp ImageNet một ảnh, lấy 1/4).\nKhông phải tập validation ILSVRC 2012; không so được với top-1 0,697 do ML-zoo công bố.";
  c.panels.push_back(p);
  return write_svg(c, out) ? 0 : 1;
}

static int mode_throughput(const std::string &in, const std::string &out) {
  Chart c;
  c.title = "Thông lượng trên board (lô 16 ảnh)";
  c.unit = "ảnh/giây (lớn hơn là tốt hơn)";
  c.series = {"CPU 2 worker XNNPACK", "NPU 2 ngữ cảnh pipeline"};
  c.decimals = 2;
  c.note = "Nguồn: " + in.substr(in.rfind('/') + 1) + " (make demo-record). Mỗi panel có trục riêng.";
  bool tab = false;
  for (const auto &l : read_lines(in)) {
    if (l.rfind("model ", 0) == 0 && l.find("CPU ms") != std::string::npos) {
      tab = true;
      c.panels.clear();
      continue;
    }
    if (!tab) continue;
    std::istringstream s(l);
    std::string name, sp, match, tx;
    double cms, nms, cips, nips;
    if (!(s >> name >> cms >> nms >> sp >> match >> cips >> nips)) continue;
    Panel p;
    p.title = name;
    p.cats = {"thông lượng"};
    p.val = {{cips}, {nips}};
    c.panels.push_back(p);
  }
  if (c.panels.empty()) {
    std::fprintf(stderr, "chart_svg: %s khong co bang tong ket\n", in.c_str());
    return 1;
  }
  return write_svg(c, out) ? 0 : 1;
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: chart_svg resources <resources.md> <out.svg>\n"
                         "       chart_svg power <power_npu.txt> <out.svg>\n"
                         "       chart_svg latency <out.svg> <rigor_log>...\n"
                         "       chart_svg layers <layer_prof_log> <out.svg>\n"
                         "       chart_svg accuracy <img_eval_log> <out.svg>\n"
                         "       chart_svg throughput <demo_output> <out.svg>\n");
    return 2;
  }
  const std::string m = argv[1];
  if (m == "resources") return mode_resources(argv[2], argv[3]);
  if (m == "power") return mode_power(argv[2], argv[3]);
  if (m == "latency") return mode_latency(argv[2], argc - 3, argv + 3);
  if (m == "layers") return mode_layers(argv[2], argv[3]);
  if (m == "accuracy") return mode_accuracy(argv[2], argv[3]);
  if (m == "throughput") return mode_throughput(argv[2], argv[3]);
  std::fprintf(stderr, "chart_svg: mode khong biet: %s\n", m.c_str());
  return 2;
}
