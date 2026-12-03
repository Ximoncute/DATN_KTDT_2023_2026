#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct ConstDef {
  std::string name;
  int64_t value;
};

struct FieldDef {
  std::string group;
  std::string name;
  int word;
  int lsb;
  int width;
  int is_signed;
};

static const std::vector<ConstDef> consts = {
#define NPU_CONST(n, v) {#n, (int64_t)(v)},
#define NPU_OPCODE(n, v)
#define NPU_CSR(n, v)
#define NPU_FIELD(g, n, w, l, b, s)
#include "npu_isa.def"
#undef NPU_CONST
#undef NPU_OPCODE
#undef NPU_CSR
#undef NPU_FIELD
};

static const std::vector<ConstDef> opcodes = {
#define NPU_CONST(n, v)
#define NPU_OPCODE(n, v) {#n, (int64_t)(v)},
#define NPU_CSR(n, v)
#define NPU_FIELD(g, n, w, l, b, s)
#include "npu_isa.def"
#undef NPU_CONST
#undef NPU_OPCODE
#undef NPU_CSR
#undef NPU_FIELD
};

static const std::vector<ConstDef> csrs = {
#define NPU_CONST(n, v)
#define NPU_OPCODE(n, v)
#define NPU_CSR(n, v) {#n, (int64_t)(v)},
#define NPU_FIELD(g, n, w, l, b, s)
#include "npu_isa.def"
#undef NPU_CONST
#undef NPU_OPCODE
#undef NPU_CSR
#undef NPU_FIELD
};

static const std::vector<FieldDef> fields = {
#define NPU_CONST(n, v)
#define NPU_OPCODE(n, v)
#define NPU_CSR(n, v)
#define NPU_FIELD(g, n, w, l, b, s) {#g, #n, w, l, b, s},
#include "npu_isa.def"
#undef NPU_CONST
#undef NPU_OPCODE
#undef NPU_CSR
#undef NPU_FIELD
};

static std::string emit_header() {
  std::ostringstream o;
  o << "#pragma once\n#include <cstdint>\n#include <stdexcept>\n#include <string>\n\nnamespace npu_isa {\n\n";
  for (const auto &c : consts) o << "constexpr uint32_t " << c.name << " = " << c.value << "u;\n";
  o << "\n";
  for (const auto &c : opcodes) o << "constexpr uint32_t OPC_" << c.name << " = " << c.value << "u;\n";
  o << "\n";
  for (const auto &c : csrs) o << "constexpr uint32_t CSR_" << c.name << " = " << c.value << "u;\n";
  o << "\nstruct Instr {\n  uint32_t w[16] = {};\n};\n\n";
  o << "inline const char *opcode_name(uint32_t opc) {\n  switch (opc) {\n";
  for (const auto &c : opcodes) o << "    case OPC_" << c.name << ": return \"" << c.name << "\";\n";
  o << "    default: return \"?\";\n  }\n}\n\n";
  o << "inline uint32_t raw_field(const Instr &i, int word, int lsb, int width) {\n"
       "  uint64_t v = i.w[word] >> lsb;\n"
       "  return width == 32 ? (uint32_t)v : (uint32_t)(v & ((1ull << width) - 1));\n}\n\n";
  o << "inline void put_field(Instr &i, int word, int lsb, int width, int is_signed, int64_t v, const char *name) {\n"
       "  int64_t lo = is_signed ? -(int64_t(1) << (width - 1)) : 0;\n"
       "  int64_t hi = is_signed ? (int64_t(1) << (width - 1)) - 1 : (int64_t(1) << width) - 1;\n"
       "  if (v < lo || v > hi) throw std::runtime_error(std::string(\"isa field out of range: \") + name + \" = \" + std::to_string(v));\n"
       "  uint64_t mask = width == 32 ? 0xffffffffull : ((1ull << width) - 1);\n"
       "  uint64_t bits = (uint64_t)v & mask;\n"
       "  i.w[word] = (uint32_t)((i.w[word] & ~(uint32_t)(mask << lsb)) | (uint32_t)(bits << lsb));\n}\n\n";
  for (const auto &f : fields) {
    const std::string id = f.group + "_" + f.name;
    if (f.is_signed) {
      o << "inline int32_t get_" << id << "(const Instr &i) {\n  uint32_t r = raw_field(i, " << f.word << ", " << f.lsb << ", " << f.width
        << ");\n  return " << (f.width == 32 ? "(int32_t)r" : "(int32_t)(r << " + std::to_string(32 - f.width) + ") >> " + std::to_string(32 - f.width))
        << ";\n}\n";
    } else {
      o << "inline uint32_t get_" << id << "(const Instr &i) {\n  return raw_field(i, " << f.word << ", " << f.lsb << ", " << f.width << ");\n}\n";
    }
    o << "inline void set_" << id << "(Instr &i, int64_t v) {\n  put_field(i, " << f.word << ", " << f.lsb << ", " << f.width << ", " << f.is_signed
      << ", v, \"" << id << "\");\n}\n";
  }
  o << "\n}\n";
  return o.str();
}

static std::string emit_svh() {
  std::ostringstream o;
  o << "package npu_isa_pkg;\n\n";
  for (const auto &c : consts) o << "  localparam logic [31:0] " << c.name << " = 32'd" << c.value << ";\n";
  o << "\n";
  for (const auto &c : opcodes) o << "  localparam logic [7:0] OPC_" << c.name << " = 8'd" << c.value << ";\n";
  o << "\n";
  for (const auto &c : csrs) o << "  localparam logic [7:0] CSR_" << c.name << " = 8'd" << c.value << ";\n";
  o << "\n";
  for (const auto &f : fields) {
    const std::string id = f.group + "_" + f.name;
    const int base = f.word * 32 + f.lsb;
    const int msb = base + f.width - 1;
    o << "  function automatic logic [31:0] " << id << "(input logic [511:0] ins);\n    " << id << " = ";
    if (f.width == 32) o << "ins[" << msb << ":" << base << "]";
    else if (f.is_signed) o << "{{" << (32 - f.width) << "{ins[" << msb << "]}}, ins[" << msb << ":" << base << "]}";
    else o << "{" << (32 - f.width) << "'d0, ins[" << msb << ":" << base << "]}";
    o << ";\n  endfunction\n";
  }
  o << "\nendpackage\n";
  return o.str();
}

static bool write_if_changed(const std::string &path, const std::string &text) {
  std::ifstream in(path, std::ios::binary);
  if (in) {
    std::stringstream old;
    old << in.rdbuf();
    if (old.str() == text) return true;
  }
  std::ofstream out(path, std::ios::binary);
  out << text;
  return bool(out);
}

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: gen_isa <out.h> <out.svh>\n";
    return 2;
  }
  for (size_t i = 0; i < fields.size(); ++i) {
    const auto &f = fields[i];
    if (f.word < 0 || f.word > 15 || f.lsb < 0 || f.width < 1 || f.lsb + f.width > 32) {
      std::cerr << "bad field " << f.group << "_" << f.name << "\n";
      return 1;
    }
    for (size_t j = 0; j < i; ++j) {
      const auto &g = fields[j];
      if (g.group != f.group || g.word != f.word) continue;
      if (f.lsb < g.lsb + g.width && g.lsb < f.lsb + f.width) {
        std::cerr << "overlapping fields " << f.group << "_" << f.name << " and " << g.name << "\n";
        return 1;
      }
    }
  }
  if (!write_if_changed(argv[1], emit_header()) || !write_if_changed(argv[2], emit_svh())) return 1;
  return 0;
}
