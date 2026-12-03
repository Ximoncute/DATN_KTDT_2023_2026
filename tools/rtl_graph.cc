#include <cstdio>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct Inst {
  std::string parent, module, path;
};

static std::string strip_index(const std::string &s) { return std::regex_replace(s, std::regex("\\[[0-9]+\\]"), ""); }

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: rtl_graph <fit.rpt or -> <file.sv>...\n");
    return 2;
  }
  std::map<std::string, int> fit_count;
  if (std::string(argv[1]) != "-") {
    std::ifstream f(argv[1]);
    std::string l;
    bool on = false;
    const std::regex row("^;(\\s*)\\|([A-Za-z0-9_]+):([^|]+)\\|");
    std::vector<std::pair<size_t, std::string>> st;
    while (std::getline(f, l)) {
      if (l.find("; Fitter Resource Utilization by Entity") == 0) on = true;
      if (!on) continue;
      if (l.find("; Fitter RAM Summary") == 0) break;
      std::smatch m;
      if (!std::regex_search(l, m, row)) continue;
      const size_t d = m[1].length();
      while (!st.empty() && st.back().first >= d) st.pop_back();
      const std::string parent = st.empty() ? "" : st.back().second;
      ++fit_count[parent + ">" + m[2].str() + ":" + strip_index(m[3].str())];
      st.push_back({d, m[2].str()});
    }
  }
  const std::regex re_mod("^\\s*module\\s+(\\w+)");
  const std::regex re_inst("^\\s*(npu_\\w+)\\s*(#\\s*\\(.*\\))?\\s+(\\w+)\\s*\\(");
  const std::regex re_tok("\\b(begin|end)\\b(\\s*:\\s*(\\w+))?");
  std::vector<Inst> insts;
  std::set<std::string> modules;
  for (int i = 2; i < argc; ++i) {
    std::ifstream f(argv[i]);
    std::string l, cur;
    std::vector<std::string> stack;
    while (std::getline(f, l)) {
      std::smatch m;
      if (std::regex_search(l, m, re_mod)) {
        cur = m[1];
        modules.insert(cur);
        stack.clear();
        continue;
      }
      if (std::regex_search(l, m, re_inst) && !cur.empty() && m[1] != cur) {
        std::string path;
        for (const auto &s : stack)
          if (!s.empty()) path += s + ".";
        insts.push_back({cur, m[1], path + m[3].str()});
      }
      for (auto it = std::sregex_iterator(l.begin(), l.end(), re_tok); it != std::sregex_iterator(); ++it) {
        if ((*it)[1] == "begin")
          stack.push_back((*it)[3].matched ? (*it)[3].str() : "");
        else if (!stack.empty())
          stack.pop_back();
      }
    }
  }
  std::printf("digraph npu_rtl {\n  rankdir=LR;\n  node [shape=box, style=\"rounded,filled\", fillcolor=\"#eef3fb\", fontname=\"Helvetica\", fontsize=11];\n  edge [color=\"#555566\"];\n");
  std::printf("  label=\"Phân cấp RTL thật của NPU (rtl/*.sv); số instance lấy từ báo cáo Fitter\";\n  labelloc=t; fontname=\"Helvetica\";\n");
  std::set<std::string> roots = modules;
  for (const auto &x : insts) roots.erase(x.module);
  for (const auto &r : roots) std::printf("  \"%s\" [label=\"%s\", fillcolor=\"#d6e4f5\"];\n", r.c_str(), r.c_str());
  int k = 0;
  std::map<std::string, int> uses;
  for (const auto &x : insts) ++uses[x.module];
  for (const auto &x : insts) {
    const std::string pnode = x.parent;
    const std::string id = uses[x.module] == 1 ? "\"" + x.module + "\"" : "n" + std::to_string(k++);
    const std::string key = x.parent + ">" + x.module + ":" + strip_index(x.path);
    std::string extra;
    if (fit_count.count(key) && fit_count[key] > 1) extra = "\\n× " + std::to_string(fit_count[key]);
    std::printf("  %s [label=\"%s\\n%s%s\"];\n  \"%s\" -> %s;\n", id.c_str(), x.module.c_str(), x.path.c_str(), extra.c_str(), pnode.c_str(), id.c_str());
  }
  std::printf("}\n");
  return 0;
}
