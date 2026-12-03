#include <cstdio>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct Entry {
  std::string id, file, key, title;
  int first = 0, last = 0;
  int line_no = 0;
};

static std::string trim(const std::string &s) {
  size_t a = s.find_first_not_of(" \t\r");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r");
  return s.substr(a, b - a + 1);
}

static std::vector<std::string> split_bar(const std::string &s) {
  std::vector<std::string> out;
  size_t start = 0;
  for (;;) {
    size_t p = s.find(" | ", start);
    if (p == std::string::npos) {
      out.push_back(trim(s.substr(start)));
      return out;
    }
    out.push_back(trim(s.substr(start, p - start)));
    start = p + 3;
  }
}

static std::string lang_of(const std::string &f) {
  auto ends = [&](const char *e) {
    const std::string x(e);
    return f.size() >= x.size() && f.compare(f.size() - x.size(), x.size(), x) == 0;
  };
  if (ends(".sv") || ends(".svh")) return "verilog";
  if (ends(".cc") || ends(".h") || ends(".def")) return "cpp";
  if (ends(".tcl")) return "tcl";
  if (ends("Makefile")) return "makefile";
  return "";
}

static std::string expand_tabs(const std::string &s) {
  std::string o;
  for (char c : s) {
    if (c == '\t') {
      do o += ' ';
      while (o.size() % 4);
    } else if (c != '\r') {
      o += c;
    }
  }
  return o;
}

static bool read_lines(const std::string &path, std::vector<std::string> &lines) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::string l;
  while (std::getline(in, l)) lines.push_back(l);
  return true;
}

static std::string md_cell(const std::string &s) {
  std::string o;
  for (char c : s) {
    if (c == '|') o += "\\|";
    else o += c;
  }
  return o;
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: snippet <repo root> <doan_ma.list> <out dir>\n");
    return 2;
  }
  const std::string root = argv[1], list = argv[2], outdir = argv[3];
  std::vector<std::string> ml;
  if (!read_lines(list, ml)) {
    std::fprintf(stderr, "snippet: cannot read %s\n", list.c_str());
    return 1;
  }
  std::vector<Entry> es;
  std::set<std::string> ids;
  int errors = 0;
  for (size_t i = 0; i < ml.size(); ++i) {
    const std::string line = trim(ml[i]);
    if (line.empty()) continue;
    const auto f = split_bar(line);
    if (f.size() != 6) {
      std::fprintf(stderr, "%s:%zu: expected 6 fields, got %zu\n", list.c_str(), i + 1, f.size());
      ++errors;
      continue;
    }
    Entry e;
    e.id = f[0];
    e.file = f[1];
    e.first = std::atoi(f[2].c_str());
    e.last = std::atoi(f[3].c_str());
    e.key = f[4];
    e.title = f[5];
    e.line_no = (int)i + 1;
    if (!ids.insert(e.id).second) {
      std::fprintf(stderr, "%s:%zu: duplicate id %s\n", list.c_str(), i + 1, e.id.c_str());
      ++errors;
    }
    es.push_back(e);
  }
  std::ostringstream table;
  table << "| Đoạn mã | Nội dung | Tệp | Dòng |\n|---|---|---|---|\n";
  for (const auto &e : es) {
    std::vector<std::string> src;
    if (!read_lines(root + "/" + e.file, src)) {
      std::fprintf(stderr, "%s:%d: id %s: cannot read %s\n", list.c_str(), e.line_no, e.id.c_str(), e.file.c_str());
      ++errors;
      continue;
    }
    if (e.first < 1 || e.last < e.first || e.last > (int)src.size()) {
      std::fprintf(stderr, "%s:%d: id %s: bad range %d-%d, %s has %zu lines\n", list.c_str(), e.line_no, e.id.c_str(), e.first, e.last, e.file.c_str(), src.size());
      ++errors;
      continue;
    }
    if (src[e.first - 1].find(e.key) == std::string::npos) {
      std::fprintf(stderr, "%s:%d: id %s: line %d of %s does not contain \"%s\"; it is: %s\n", list.c_str(), e.line_no, e.id.c_str(), e.first, e.file.c_str(),
                   e.key.c_str(), trim(src[e.first - 1]).c_str());
      ++errors;
      continue;
    }
    std::ostringstream o;
    o << "::: {custom-style=\"Code Caption\"}\nĐoạn mã " << e.id << ": " << e.title << "\n:::\n\n";
    o << "::: {custom-style=\"Code Source\"}\nNguồn: `" << e.file << "`, dòng " << e.first << " đến " << e.last << "\n:::\n\n";
    o << "```" << lang_of(e.file) << "\n";
    for (int n = e.first; n <= e.last; ++n) {
      char num[16];
      std::snprintf(num, sizeof(num), "%4d  ", n);
      o << num << expand_tabs(src[n - 1]) << "\n";
    }
    o << "```\n";
    std::ofstream out(outdir + "/" + e.id + ".md", std::ios::binary);
    out << o.str();
    if (!out) {
      std::fprintf(stderr, "snippet: cannot write %s/%s.md\n", outdir.c_str(), e.id.c_str());
      ++errors;
      continue;
    }
    table << "| " << e.id << " | " << md_cell(e.title) << " | `" << e.file << "` | " << e.first << "–" << e.last << " |\n";
  }
  if (errors) {
    std::fprintf(stderr, "snippet: %d error(s)\n", errors);
    return 1;
  }
  std::ofstream t(outdir + "/bang.md", std::ios::binary);
  t << table.str();
  std::printf("snippet: %zu đoạn mã -> %s\n", es.size(), outdir.c_str());
  return t ? 0 : 1;
}
