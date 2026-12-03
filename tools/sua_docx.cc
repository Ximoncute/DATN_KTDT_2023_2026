#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::string scale_grids(const std::string &s, long width, long &tables) {
  const std::string open = "<w:tblGrid>", close = "</w:tblGrid>", key = "<w:gridCol w:w=\"";
  std::string out;
  size_t pos = 0;
  for (;;) {
    size_t a = s.find(open, pos);
    if (a == std::string::npos) break;
    size_t b = s.find(close, a);
    if (b == std::string::npos) break;
    out += s.substr(pos, a - pos);
    std::vector<long> cols;
    size_t p = a;
    while ((p = s.find(key, p)) != std::string::npos && p < b) {
      p += key.size();
      cols.push_back(std::stol(s.substr(p, s.find('"', p) - p)));
    }
    long sum = 0;
    for (long c : cols) sum += c;
    out += open;
    long used = 0;
    for (size_t i = 0; i < cols.size(); ++i) {
      long w = sum > 0 ? cols[i] * width / sum : width / long(cols.size());
      if (i + 1 == cols.size()) w = width - used;
      used += w;
      out += "<w:gridCol w:w=\"" + std::to_string(w) + "\"/>";
    }
    out += close;
    pos = b + close.size();
    ++tables;
  }
  out += s.substr(pos);
  return out;
}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: sua_docx <word/document.xml>\n";
    return 2;
  }
  std::ifstream in(argv[1], std::ios::binary);
  if (!in) {
    std::cerr << "cannot read " << argv[1] << "\n";
    return 2;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string s = ss.str();
  const std::string open = "<w:tbl>", close = "</w:tbl>";
  const std::string from[] = {"<w:pStyle w:val=\"Compact\" />", "<w:pStyle w:val=\"Compact\"/>"};
  const std::string to = "<w:pStyle w:val=\"TableText\"/>";
  std::string out;
  out.reserve(s.size());
  int depth = 0;
  long changed = 0;
  size_t i = 0;
  while (i < s.size()) {
    if (s.compare(i, open.size(), open) == 0) {
      ++depth;
      out += open;
      i += open.size();
      continue;
    }
    if (s.compare(i, close.size(), close) == 0) {
      if (depth == 0) {
        std::cerr << "unbalanced </w:tbl>\n";
        return 1;
      }
      --depth;
      out += close;
      i += close.size();
      continue;
    }
    bool hit = false;
    if (depth > 0)
      for (const auto &f : from)
        if (s.compare(i, f.size(), f) == 0) {
          out += to;
          i += f.size();
          ++changed;
          hit = true;
          break;
        }
    if (!hit) out += s[i++];
  }
  if (depth != 0) {
    std::cerr << "unbalanced <w:tbl>\n";
    return 1;
  }
  long tables = 0;
  const std::string fixed = scale_grids(out, 9071, tables);
  std::ofstream o(argv[1], std::ios::binary);
  o << fixed;
  if (!o) return 1;
  std::cout << "sua_docx: " << changed << " table paragraphs set to Table Text, " << tables << " table grids scaled to 9071 twips\n";
  return 0;
}
