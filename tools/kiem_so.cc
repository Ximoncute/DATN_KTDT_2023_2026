#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static std::string trim(const std::string &s) {
  size_t a = s.find_first_not_of(" \t\r");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r");
  return s.substr(a, b - a + 1);
}

static std::vector<std::string> split_sep(const std::string &s, const std::string &sep) {
  std::vector<std::string> out;
  size_t start = 0;
  for (;;) {
    size_t p = s.find(sep, start);
    if (p == std::string::npos) {
      out.push_back(trim(s.substr(start)));
      return out;
    }
    out.push_back(trim(s.substr(start, p - start)));
    start = p + sep.size();
  }
}

static bool read_file(const std::string &path, std::string &out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

static std::string md_cell(const std::string &s) {
  std::string r;
  for (char c : s) {
    if (c == '|') r += "\\|";
    else r += c;
  }
  return r;
}

int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "usage: kiem_so <root> <logs> <list> <out.md>\n";
    return 2;
  }
  const std::string root = argv[1], logs = argv[2], list = argv[3], outp = argv[4];
  std::ifstream in(list);
  if (!in) {
    std::cerr << "cannot open " << list << "\n";
    return 2;
  }
  std::map<std::string, std::string> cache;
  auto load = [&](const std::string &rel, std::string *&text) -> bool {
    std::string path;
    if (rel.rfind("logs/", 0) == 0) path = logs + "/" + rel.substr(5);
    else path = root + "/" + rel;
    auto it = cache.find(path);
    if (it == cache.end()) {
      std::string t;
      if (!read_file(path, t)) return false;
      it = cache.emplace(path, t).first;
    }
    text = &it->second;
    return true;
  };
  std::ostringstream body;
  std::string line, section;
  int line_no = 0, total = 0, bad = 0;
  while (std::getline(in, line)) {
    ++line_no;
    std::string t = trim(line);
    if (t.empty()) continue;
    if (t[0] == '#') {
      section = trim(t.substr(1));
      body << "\n## " << section << "\n\n";
      body << "| Tệp báo cáo | Chuỗi trong báo cáo | Nguồn | Chuỗi trong nguồn | Ghi chú | Kết quả |\n";
      body << "|---|---|---|---|---|---|\n";
      continue;
    }
    auto f = split_sep(t, " @@ ");
    if (f.size() != 4 && f.size() != 5) {
      std::cerr << list << ":" << line_no << ": need 4 or 5 fields\n";
      return 2;
    }
    const std::string note = f.size() == 5 ? f[4] : "";
    ++total;
    std::string verdict;
    std::string *rep = nullptr, *src = nullptr;
    if (!load("baocao/" + f[0], rep)) verdict = "không mở được tệp báo cáo";
    else if (rep->find(f[1]) == std::string::npos) verdict = "không thấy trong báo cáo";
    else if (!load(f[2], src)) verdict = "không mở được nguồn";
    else if (src->find(f[3]) == std::string::npos) verdict = "không thấy trong nguồn";
    else verdict = "khớp";
    if (verdict != "khớp") {
      ++bad;
      std::cerr << list << ":" << line_no << ": " << verdict << ": " << f[1] << "\n";
    }
    body << "| `" << f[0] << "` | " << md_cell(f[1]) << " | `" << f[2] << "` | `" << md_cell(f[3]) << "` | "
         << md_cell(note) << " | " << verdict << " |\n";
  }
  std::ofstream out(outp);
  out << "# NGUỒN SỐ LIỆU\n\n";
  out << "Tệp này do `make kiem-so-lieu` sinh từ `baocao/nguon_so_lieu.list`. Mỗi dòng ghép một chuỗi số trong báo cáo với chuỗi tương ứng trong log hoặc tệp nguồn; công cụ `tools/kiem_so.cc` kiểm cả hai chuỗi có mặt nguyên văn. Log nằm ở `../logs/` ngoài repo. Dòng có ghi chú \"tính\" là số suy ra từ số trong nguồn bằng phép tính ghi ở cột ghi chú.\n\n";
  out << "Tổng: " << total << " dòng, " << (total - bad) << " khớp, " << bad << " không khớp.\n";
  out << body.str();
  std::cout << "kiem_so: " << total << " entries, " << bad << " mismatches\n";
  return bad ? 1 : 0;
}
