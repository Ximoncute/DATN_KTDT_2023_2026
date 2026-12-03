#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

enum class Syntax { CLike, Hash, None };

static Syntax syntax_of(const fs::path &path) {
  static const std::set<std::string> clike = {".sv", ".svh", ".v", ".vh", ".cc", ".cpp", ".c", ".h", ".hpp", ".def", ".vlt"};
  static const std::set<std::string> hash = {".sh", ".mk", ".tcl", ".sdc", ".qsf", ".qpf"};
  const std::string name = path.filename().string();
  const std::string ext = path.extension().string();
  if (name == "Makefile" || name.rfind("Makefile.", 0) == 0) return Syntax::Hash;
  if (clike.count(ext)) return Syntax::CLike;
  if (hash.count(ext)) return Syntax::Hash;
  return Syntax::None;
}

struct Finding {
  std::string file;
  int line;
  std::string what;
};

static void scan_clike(const std::string &file, const std::string &text, bool verilog, std::vector<Finding> &out) {
  int line = 1;
  bool in_string = false;
  bool in_char = false;
  for (size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    const char n = i + 1 < text.size() ? text[i + 1] : '\0';
    if (c == '\n') {
      ++line;
      in_char = false;
      continue;
    }
    if (in_string) {
      if (c == '\\') ++i;
      else if (c == '"') in_string = false;
      continue;
    }
    if (in_char) {
      if (c == '\\') ++i;
      else if (c == '\'') in_char = false;
      continue;
    }
    if (c == '"') {
      in_string = true;
      continue;
    }
    if (!verilog && c == '\'') {
      in_char = true;
      continue;
    }
    if (c == '/' && n == '/') out.push_back({file, line, "//"});
    if (c == '/' && n == '*') out.push_back({file, line, "/*"});
    if (verilog && c == '(' && n == '*') out.push_back({file, line, "(*"});
    if (c == '-' && n == '-') {
      const char after = i + 2 < text.size() ? text[i + 2] : '\n';
      if (after == ' ' || after == '\t' || after == '\n') out.push_back({file, line, "--"});
    }
  }
}

static void scan_hash(const std::string &file, const std::string &text, std::vector<Finding> &out) {
  std::istringstream stream(text);
  std::string row;
  int line = 0;
  while (std::getline(stream, row)) {
    ++line;
    bool single = false;
    bool dbl = false;
    for (size_t i = 0; i < row.size(); ++i) {
      const char c = row[i];
      if (c == '\\') {
        ++i;
        continue;
      }
      if (c == '\'' && !dbl) single = !single;
      else if (c == '"' && !single) dbl = !dbl;
      else if (c == '#' && !single && !dbl) {
        out.push_back({file, line, "#"});
        break;
      }
    }
    const size_t dash = row.find("-- ");
    if (dash != std::string::npos && (dash == 0 || row[dash - 1] == ' ' || row[dash - 1] == '\t')) out.push_back({file, line, "--"});
  }
}

int main(int argc, char **argv) {
  std::vector<std::string> roots;
  for (int i = 1; i < argc; ++i) roots.push_back(argv[i]);
  if (roots.empty()) roots.push_back(".");
  const std::set<std::string> skip_dirs = {".git", "third_party", "models", "obj_dir"};
  std::vector<Finding> findings;
  int scanned = 0;
  for (const auto &root : roots) {
    if (!fs::exists(root)) continue;
    std::vector<fs::path> files;
    if (fs::is_regular_file(root)) files.push_back(root);
    else {
      for (auto it = fs::recursive_directory_iterator(root); it != fs::recursive_directory_iterator(); ++it) {
        if (it->is_directory() && skip_dirs.count(it->path().filename().string())) {
          it.disable_recursion_pending();
          continue;
        }
        if (it->is_regular_file()) files.push_back(it->path());
      }
    }
    for (const auto &path : files) {
      const Syntax syntax = syntax_of(path);
      if (syntax == Syntax::None) continue;
      std::ifstream in(path, std::ios::binary);
      std::stringstream buffer;
      buffer << in.rdbuf();
      const std::string text = buffer.str();
      const std::string ext = path.extension().string();
      const bool verilog = ext == ".sv" || ext == ".svh" || ext == ".v" || ext == ".vh" || ext == ".vlt";
      if (syntax == Syntax::CLike) scan_clike(path.string(), text, verilog, findings);
      else scan_hash(path.string(), text, findings);
      ++scanned;
    }
  }
  for (const auto &f : findings) std::cerr << f.file << ":" << f.line << ": comment marker " << f.what << "\n";
  std::cout << "check-nocomment: " << scanned << " files, " << findings.size() << " findings\n";
  return findings.empty() ? 0 : 1;
}
