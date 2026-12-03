#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct Item {
  int level;
  std::string text;
};

static std::string trim(const std::string &s) {
  size_t a = s.find_first_not_of(" \t\r");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r");
  return s.substr(a, b - a + 1);
}

static bool starts(const std::string &s, const std::string &p) { return s.compare(0, p.size(), p) == 0; }

static bool read_lines(const std::string &path, std::vector<std::string> &out) {
  std::ifstream f(path);
  if (!f) return false;
  std::string l;
  while (std::getline(f, l)) {
    if (!l.empty() && l.back() == '\r') l.pop_back();
    out.push_back(l);
  }
  return true;
}

static std::string plain(const std::string &s) {
  std::string r;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '`') continue;
    if (s[i] == '*' && i + 1 < s.size() && s[i + 1] == '*') {
      ++i;
      continue;
    }
    if (s[i] == '\\' && i + 1 < s.size()) {
      r += s[++i];
      continue;
    }
    r += s[i];
  }
  return trim(r);
}

static std::string xml(const std::string &s) {
  std::string r;
  for (char c : s) {
    if (c == '&') r += "&amp;";
    else if (c == '<') r += "&lt;";
    else if (c == '>') r += "&gt;";
    else if (c == '"') r += "&quot;";
    else r += c;
  }
  return r;
}

static std::string marker_arg(const std::string &line, const std::string &name) {
  std::string t = trim(line);
  std::string head = "{{" + name;
  if (!starts(t, head) || t.size() < head.size() + 2 || t.compare(t.size() - 2, 2, "}}") != 0) return "";
  std::string inner = t.substr(2, t.size() - 4);
  if (inner == name) return "-";
  if (inner.size() > name.size() && inner[name.size()] == ' ') return trim(inner.substr(name.size() + 1));
  return "";
}

static std::string field(const std::string &instr, const std::vector<Item> &items, bool toc) {
  std::ostringstream o;
  o << "```{=openxml}\n";
  auto style = [&](int level) { return toc ? "TOC" + std::to_string(level) : std::string("TableofFigures"); };
  const std::string begin = "<w:r><w:fldChar w:fldCharType=\"begin\" w:dirty=\"true\"/></w:r><w:r><w:instrText xml:space=\"preserve\"> " +
                            xml(instr) + " </w:instrText></w:r><w:r><w:fldChar w:fldCharType=\"separate\"/></w:r>";
  const std::string end = "<w:r><w:fldChar w:fldCharType=\"end\"/></w:r>";
  if (items.empty()) {
    o << "<w:p><w:pPr><w:pStyle w:val=\"" << style(1) << "\"/></w:pPr>" << begin << end << "</w:p>\n";
  }
  for (size_t i = 0; i < items.size(); ++i) {
    o << "<w:p><w:pPr><w:pStyle w:val=\"" << style(items[i].level) << "\"/></w:pPr>";
    if (i == 0) o << begin;
    o << "<w:r><w:t xml:space=\"preserve\">" << xml(items[i].text) << "</w:t></w:r>";
    if (i + 1 == items.size()) o << end;
    o << "</w:p>\n";
  }
  o << "```\n";
  return o.str();
}

static std::string title(const std::string &t) { return "::: {custom-style=\"Tieu De Phu\"}\n" + t + "\n:::\n"; }

int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "usage: ghep <snippet dir> <out.md> <in.md>...\n";
    return 2;
  }
  const std::string snip = argv[1], outp = argv[2];
  std::vector<std::vector<std::string>> files;
  std::vector<std::string> names;
  for (int i = 3; i < argc; ++i) {
    files.emplace_back();
    names.push_back(argv[i]);
    if (!read_lines(argv[i], files.back())) {
      std::cerr << "cannot read " << argv[i] << "\n";
      return 2;
    }
  }
  std::vector<Item> heads, figs, tabs, codes;
  int bad = 0;
  for (size_t fi = 0; fi < files.size(); ++fi) {
    bool fence = false;
    for (size_t li = 0; li < files[fi].size(); ++li) {
      const std::string &l = files[fi][li];
      if (starts(l, "```")) {
        fence = !fence;
        continue;
      }
      if (fence) continue;
      if (starts(l, "#")) {
        size_t n = l.find_first_not_of('#');
        if (n != std::string::npos && n <= 3 && l[n] == ' ') heads.push_back({int(n), plain(l.substr(n + 1))});
      } else if (starts(l, "![")) {
        size_t e = l.find("](");
        if (e != std::string::npos) figs.push_back({1, plain(l.substr(2, e - 2))});
      } else if (starts(l, "**Bảng ")) {
        size_t e = l.find("**", 2);
        if (e != std::string::npos) tabs.push_back({1, plain(l.substr(2, e - 2))});
      } else {
        std::string id = marker_arg(l, "doan_ma");
        if (!id.empty() && id != "-") {
          std::vector<std::string> sl;
          if (!read_lines(snip + "/" + id + ".md", sl)) {
            std::cerr << names[fi] << ":" << li + 1 << ": missing snippet " << id << "\n";
            ++bad;
            continue;
          }
          for (const auto &x : sl)
            if (starts(x, "Đoạn mã ")) {
              codes.push_back({1, plain(x)});
              break;
            }
        }
      }
    }
  }
  if (bad) return 1;
  std::ostringstream o;
  int n_snip = 0, n_tab = 0;
  for (size_t fi = 0; fi < files.size(); ++fi) {
    bool fence = false;
    for (const auto &l : files[fi]) {
      if (starts(l, "```")) fence = !fence;
      if (fence || starts(l, "```")) {
        o << l << "\n";
        continue;
      }
      std::string id = marker_arg(l, "doan_ma");
      if (!id.empty() && id != "-") {
        std::vector<std::string> sl;
        read_lines(snip + "/" + id + ".md", sl);
        for (const auto &x : sl) o << x << "\n";
        ++n_snip;
        continue;
      }
      if (marker_arg(l, "bang_doan_ma") == "-") {
        std::vector<std::string> sl;
        if (!read_lines(snip + "/bang.md", sl)) {
          std::cerr << "missing " << snip << "/bang.md\n";
          return 1;
        }
        for (const auto &x : sl) o << x << "\n";
        continue;
      }
      if (marker_arg(l, "muc_luc") == "-") {
        o << title("MỤC LỤC") << "\n" << field("TOC \\o \"1-3\" \\h \\z \\u", heads, true);
        continue;
      }
      if (marker_arg(l, "danh_muc_hinh") == "-") {
        o << title("DANH MỤC HÌNH VẼ") << "\n" << field("TOC \\h \\z \\t \"Image Caption,1\"", figs, false);
        continue;
      }
      if (marker_arg(l, "danh_muc_bang") == "-") {
        o << title("DANH MỤC BẢNG") << "\n" << field("TOC \\h \\z \\t \"Table Caption,1\"", tabs, false);
        continue;
      }
      if (marker_arg(l, "danh_muc_ma") == "-") {
        o << title("DANH MỤC ĐOẠN MÃ") << "\n" << field("TOC \\h \\z \\t \"Code Caption,1\"", codes, false);
        continue;
      }
      if (starts(l, "**Bảng ")) {
        o << "::: {custom-style=\"Table Caption\"}\n" << l << "\n:::\n";
        ++n_tab;
        continue;
      }
      o << l << "\n";
    }
    o << "\n";
  }
  std::ofstream out(outp);
  out << o.str();
  if (!out) {
    std::cerr << "cannot write " << outp << "\n";
    return 1;
  }
  std::cout << "ghep: " << files.size() << " files, " << heads.size() << " headings, " << figs.size() << " figures, " << n_tab
            << " tables, " << n_snip << " snippets\n";
  return 0;
}
