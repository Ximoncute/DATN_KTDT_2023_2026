#include <windows.h>
#include <tlhelp32.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "sha256.h"

using namespace npu;

static HANDLE g_port = INVALID_HANDLE_VALUE;
static FILE *g_log = nullptr;
static std::string g_rx;
static double g_deadline = 1e300;
static std::string g_what;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool expired() { return now_s() > g_deadline; }

static BOOL WINAPI on_ctrl(DWORD ev) {
  if ((ev == CTRL_C_EVENT || ev == CTRL_BREAK_EVENT || ev == CTRL_CLOSE_EVENT) && g_port != INVALID_HANDLE_VALUE) {
    DWORD w = 0;
    WriteFile(g_port, "\x03\r", 2, &w, nullptr);
    std::fprintf(stderr, "uartctl: interrupted, sent Ctrl-C to the board\n");
  }
  return FALSE;
}

static void logw(const char *tag, const std::string &s) {
  if (!g_log) return;
  std::fprintf(g_log, "%s", tag);
  std::fwrite(s.data(), 1, s.size(), g_log);
  std::fflush(g_log);
}

static int list_other_uartctl() {
  int n = 0;
  const DWORD self = GetCurrentProcessId();
  HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
  if (snap == INVALID_HANDLE_VALUE) return 0;
  PROCESSENTRY32 pe;
  pe.dwSize = sizeof(pe);
  for (BOOL ok = Process32First(snap, &pe); ok; ok = Process32Next(snap, &pe)) {
    if (pe.th32ProcessID == self || _stricmp(pe.szExeFile, "uartctl.exe") != 0) continue;
    std::fprintf(stderr, "uartctl:   uartctl.exe khac dang chay: pid %lu\n", pe.th32ProcessID);
    ++n;
  }
  CloseHandle(snap);
  return n;
}

static bool open_port(const std::string &name, int baud) {
  const std::string path = "\\\\.\\" + name;
  DWORD e = 0;
  const double t0 = now_s();
  const char *wait_env = std::getenv("UARTCTL_PORT_WAIT");
  const double wait_s = wait_env && std::atof(wait_env) > 0 ? std::atof(wait_env) : 5;
  for (;;) {
    g_port = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (g_port != INVALID_HANDLE_VALUE) break;
    e = GetLastError();
    if (e != ERROR_ACCESS_DENIED || now_s() - t0 > wait_s) break;
    Sleep(250);
  }
  if (g_port == INVALID_HANDLE_VALUE) {
    if (e == ERROR_ACCESS_DENIED) {
      std::fprintf(stderr, "uartctl: LOI: %s dang bi chuong trinh khac giu sau %.0f s cho (PuTTY, Tera Term, Serial Monitor, hoac mot uartctl khac).\n", name.c_str(), wait_s);
      if (list_other_uartctl())
        std::fprintf(stderr, "uartctl: neu lenh make truoc do da bi ngat va khong con chay, giai phong cong bang 'make board-unlock'. Khong tu dung tien trinh khac vi co the no dang chay hop le.\n");
      else
        std::fprintf(stderr, "uartctl: dong chuong trinh terminal dang mo %s roi chay lai.\n", name.c_str());
    }
    else if (e == ERROR_FILE_NOT_FOUND)
      std::fprintf(stderr, "uartctl: LOI: khong co cong %s. Kiem tra cap mini-USB UART da cam va so cong trong Device Manager.\n", name.c_str());
    else
      std::fprintf(stderr, "uartctl: LOI: khong mo duoc %s (Windows error %lu)\n", name.c_str(), e);
    return false;
  }
  SetupComm(g_port, 1 << 16, 1 << 16);
  DCB dcb;
  std::memset(&dcb, 0, sizeof(dcb));
  dcb.DCBlength = sizeof(dcb);
  GetCommState(g_port, &dcb);
  dcb.BaudRate = (DWORD)baud;
  dcb.ByteSize = 8;
  dcb.Parity = NOPARITY;
  dcb.StopBits = ONESTOPBIT;
  dcb.fBinary = TRUE;
  dcb.fParity = FALSE;
  dcb.fOutxCtsFlow = FALSE;
  dcb.fOutxDsrFlow = FALSE;
  dcb.fDtrControl = DTR_CONTROL_ENABLE;
  dcb.fRtsControl = RTS_CONTROL_ENABLE;
  dcb.fOutX = TRUE;
  dcb.XonChar = 0x11;
  dcb.XoffChar = 0x13;
  dcb.XonLim = 1024;
  dcb.XoffLim = 1024;
  dcb.fInX = FALSE;
  dcb.fNull = FALSE;
  dcb.fAbortOnError = FALSE;
  if (!SetCommState(g_port, &dcb)) {
    std::fprintf(stderr, "uartctl: SetCommState failed (error %lu)\n", GetLastError());
    return false;
  }
  COMMTIMEOUTS to;
  to.ReadIntervalTimeout = MAXDWORD;
  to.ReadTotalTimeoutMultiplier = MAXDWORD;
  to.ReadTotalTimeoutConstant = 20;
  to.WriteTotalTimeoutMultiplier = 0;
  to.WriteTotalTimeoutConstant = 5000;
  SetCommTimeouts(g_port, &to);
  PurgeComm(g_port, PURGE_RXCLEAR | PURGE_TXCLEAR);
  return true;
}

static size_t pump() {
  char buf[4096];
  DWORD got = 0;
  if (!ReadFile(g_port, buf, sizeof(buf), &got, nullptr)) {
    DWORD errs;
    ClearCommError(g_port, &errs, nullptr);
    return 0;
  }
  if (got) {
    g_rx.append(buf, got);
    logw("", std::string(buf, got));
  }
  return got;
}

static void send_raw(const std::string &s) {
  logw("", "");
  size_t off = 0;
  while (off < s.size() && !expired()) {
    DWORD wrote = 0;
    const DWORD n = (DWORD)std::min<size_t>(s.size() - off, 4096);
    if (!WriteFile(g_port, s.data() + off, n, &wrote, nullptr)) {
      DWORD errs;
      ClearCommError(g_port, &errs, nullptr);
    }
    off += wrote;
    DWORD errs;
    COMSTAT st;
    ClearCommError(g_port, &errs, &st);
    if (st.cbInQue) pump();
  }
}

static void drain(double quiet_s) {
  double last = now_s();
  if (quiet_s <= 0) {
    DWORD errs;
    COMSTAT st;
    ClearCommError(g_port, &errs, &st);
    if (st.cbInQue) pump();
  }
  const double start = now_s();
  while (now_s() - last < quiet_s && !expired()) {
    if (pump()) last = now_s();
    if (now_s() - start > quiet_s + 10.0) {
      std::fprintf(stderr, "uartctl: LOI: board gui du lieu lien tuc khong ngung (%.0f s), khong phai dau nhac shell; kiem tra nguon/reset board\n", now_s() - start);
      break;
    }
  }
  g_rx.clear();
}

static bool wait_any(const std::vector<std::string> &pats, double timeout_s, int &which, size_t from = 0) {
  const double t0 = now_s();
  while (now_s() - t0 < timeout_s && !expired()) {
    for (size_t i = 0; i < pats.size(); ++i)
      if (g_rx.find(pats[i], from) != std::string::npos) {
        which = (int)i;
        return true;
      }
    pump();
  }
  for (size_t i = 0; i < pats.size(); ++i)
    if (g_rx.find(pats[i], from) != std::string::npos) {
      which = (int)i;
      return true;
    }
  return false;
}

static const char *kEndTag = "__END:";

static bool run_cmd(const std::string &cmd, double timeout_s, std::string &out, int &code, double quiet = 0.15, const std::string &payload = "") {
  drain(quiet);
  send_raw(cmd + " ; echo \"__E\"\"ND:$?:__\"\r");
  if (!payload.empty()) send_raw(payload);
  int which;
  if (!wait_any({kEndTag}, timeout_s, which)) {
    out = g_rx;
    return false;
  }
  const double t0 = now_s();
  while (g_rx.find(":__", g_rx.find(kEndTag)) == std::string::npos && now_s() - t0 < 5) pump();
  const size_t p = g_rx.find(kEndTag);
  code = std::atoi(g_rx.c_str() + p + std::strlen(kEndTag));
  out = g_rx.substr(0, p);
  std::string clean;
  for (char c : out)
    if (c != '\r') clean += c;
  out = clean;
  return true;
}

static const char *kKillLeft = "for p in $(ps -o pid,args 2>/dev/null | awk '$2 ~ /^[.]\\// {print $1}'); do kill -9 $p 2>/dev/null; done; true";

static void cleanup_board() {
  const double keep = g_deadline;
  g_deadline = now_s() + 30;
  send_raw("\x03\r");
  drain(0.5);
  std::string out;
  int code = -1;
  if (run_cmd(kKillLeft, 10, out, code) && run_cmd("echo re\"\"ady", 5, out, code) && out.find("ready") != std::string::npos)
    std::fprintf(stderr, "uartctl: board shell responsive again, leftover ./ processes killed\n");
  else
    std::fprintf(stderr, "uartctl: board does not answer after Ctrl-C; power-cycle the board if this persists\n");
  g_deadline = keep;
}

static bool ensure_shell() {
  std::string out;
  int code = -1;
  if (run_cmd("echo re\"\"ady", 2.0, out, code) && out.find("ready") != std::string::npos) return true;
  std::fprintf(stderr, "uartctl: board busy with an earlier command (interrupted run?), sending Ctrl-C\n");
  send_raw("\x03\r");
  drain(0.5);
  if (run_cmd("echo re\"\"ady", 5.0, out, code) && out.find("ready") != std::string::npos) {
    run_cmd(kKillLeft, 10, out, code);
    return true;
  }
  std::fprintf(stderr, "uartctl: LOI: board khong tra loi. Chay 'make board-login'; neu van loi, tat/bat nguon board.\n");
  return false;
}

static bool login(double timeout_s) {
  drain(0.3);
  {
    std::string out;
    int code = -1;
    send_raw("\x03\r");
    drain(0.3);
    if (run_cmd("echo re\"\"ady", 3.0, out, code) && out.find("ready") != std::string::npos) return true;
  }
  const double t0 = now_s();
  while (now_s() - t0 < timeout_s && !expired()) {
    g_rx.clear();
    send_raw("\r");
    int which;
    if (wait_any({"login:", "# ", "Password:", "=> ", "SOCFPGA"}, 3.0, which)) {
      if (which == 0) {
        g_rx.clear();
        send_raw("root\r");
        if (!wait_any({"# ", "Password:"}, 20.0, which)) continue;
        if (which == 1) {
          std::fprintf(stderr, "uartctl: password prompt after root, sending empty password and retrying\n");
          g_rx.clear();
          send_raw("\r");
          drain(4.0);
          continue;
        }
      } else if (which == 2) {
        std::fprintf(stderr, "uartctl: password prompt, sending empty password and retrying\n");
        g_rx.clear();
        send_raw("\r");
        drain(4.0);
        continue;
      } else if (which >= 3) {
        std::fprintf(stderr, "uartctl: board is at the U-Boot prompt\n");
        return false;
      }
      send_raw("stty -echo; set +o emacs; set +o vi; PS1=''; export PS1\r");
      drain(0.8);
      std::string out;
      int code = -1;
      if (run_cmd("echo re\"\"ady", 10.0, out, code) && out.find("ready") != std::string::npos) return true;
    }
  }
  std::fprintf(stderr, "uartctl: no shell prompt\n");
  return false;
}

static bool uboot(double timeout_s) {
  const double t0 = now_s();
  g_rx.clear();
  while (now_s() - t0 < timeout_s && !expired()) {
    send_raw(" ");
    const double t1 = now_s();
    while (now_s() - t1 < 0.05) pump();
    size_t p = std::string::npos;
    for (const char *pat : {"SOCFPGA_CYCLONE5 #", "=> ", "SOCFPGA_CYCLONE5_#"})
      if ((p = g_rx.find(pat)) != std::string::npos) break;
    if (p != std::string::npos) {
      send_raw("\r");
      drain(0.5);
      return true;
    }
  }
  return false;
}

static int boottime(const std::string &port, int boot_baud, double timeout_s) {
  if (!ensure_shell()) return 125;
  struct Ev {
    const char *name;
    const char *pat;
    double t;
    size_t pos;
  };
  std::vector<Ev> ev = {{"U-Boot SPL banner", "U-Boot SPL", -1, 0},
                        {"U-Boot banner", "\nU-Boot 20", -1, 0},
                        {"U-Boot: Starting kernel", "Starting kernel", -1, 0},
                        {"kernel: Booting Linux", "Booting Linux", -1, 0},
                        {"kernel: Freeing unused kernel memory (init starts)", "Freeing unused kernel memory", -1, 0},
                        {"login prompt", "login:", -1, 0}};
  drain(0.2);
  g_rx.clear();
  send_raw("sync; reboot\r");
  const double t0 = now_s();
  logw("", "\n[uartctl boottime: reboot sent]\n");
  Sleep(200);
  CloseHandle(g_port);
  g_port = INVALID_HANDLE_VALUE;
  if (!open_port(port, boot_baud)) return 1;
  g_rx.clear();
  size_t done = 0;
  while (now_s() - t0 < timeout_s && !expired() && done < ev.size()) {
    pump();
    const double t = now_s();
    for (auto &e : ev)
      if (e.t < 0) {
        const size_t p = g_rx.find(e.pat);
        if (p != std::string::npos) {
          e.t = t - t0;
          e.pos = p;
          ++done;
        }
      }
  }
  std::string last_ts;
  const size_t lp = ev.back().t >= 0 ? ev.back().pos : g_rx.size();
  for (size_t p = g_rx.rfind("\n[", lp); p != std::string::npos && p > 0; p = g_rx.rfind("\n[", p - 1)) {
    const size_t q = g_rx.find(']', p);
    if (q == std::string::npos || q - p >= 20) continue;
    const std::string s = g_rx.substr(p + 2, q - p - 2);
    const size_t a = s.find_first_not_of(' ');
    if (a == std::string::npos || s.find_first_not_of("0123456789.", a) != std::string::npos || s.find('.') == std::string::npos) continue;
    last_ts = s.substr(a);
    break;
  }
  std::printf("boottime: host clock steady_clock (Windows QueryPerformanceCounter), t = 0 when reboot was sent, boot console read at %d baud\n", boot_baud);
  for (auto &e : ev) {
    if (e.t >= 0) std::printf("  %-52s %8.3f s\n", e.name, e.t);
    else std::printf("  %-52s   not seen\n", e.name);
  }
  if (!last_ts.empty()) std::printf("  last kernel printk timestamp before login prompt: [%s] s (kernel clock, starts at kernel entry)\n", last_ts.c_str());
  const bool ok = ev.back().t >= 0;
  if (ok && ev[0].t >= 0 && ev[2].t >= 0 && ev[3].t >= 0) {
    std::printf("  phases: shutdown+reset (reboot -> SPL) %.3f s | U-Boot SPL + U-Boot (SPL -> Starting kernel) %.3f s | kernel (Starting kernel -> init) %.3f s | userspace (init -> login) %.3f s\n",
                ev[0].t, ev[2].t - ev[0].t, (ev[4].t >= 0 ? ev[4].t : ev[5].t) - ev[2].t, ev[4].t >= 0 ? ev[5].t - ev[4].t : 0.0);
    std::printf("  power-on equivalent (SPL banner -> login prompt) %.3f s; total from reboot command %.3f s\n", ev[5].t - ev[0].t, ev[5].t);
  }
  return ok ? 0 : 1;
}

static bool read_file(const std::string &path, std::vector<uint8_t> &data) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  return true;
}

static bool put_file(const std::string &local, const std::string &remote, size_t chunk) {
  std::vector<uint8_t> data;
  if (!read_file(local, data)) {
    std::fprintf(stderr, "uartctl: cannot read %s\n", local.c_str());
    return false;
  }
  const std::string full = Sha256::of(data.data(), data.size());
  std::string out;
  int code;
  if (run_cmd("sha256sum '" + remote + "' 2>/dev/null", 120, out, code) && code == 0 && out.find(full) != std::string::npos) {
    std::printf("put %s: already on board, sha256 %s\n", remote.c_str(), full.c_str());
    return true;
  }
  if (!run_cmd("rm -f '" + remote + ".part' /tmp/.uc", 10, out, code)) return false;
  const double t0 = now_s();
  size_t retries = 0;
  for (size_t off = 0; off < data.size() || (off == 0 && data.empty());) {
    if (expired()) return false;
    const size_t n = std::min(chunk, data.size() - off);
    const std::string b64 = base64_encode(data.data() + off, n);
    const std::string h = Sha256::of(data.data() + off, n);
    std::string lines;
    for (size_t i = 0; i < b64.size(); i += 76) lines += b64.substr(i, 76) + "\r";
    lines += "\x04";
    const std::string cmd = "cat > /tmp/.ub ; base64 -d /tmp/.ub > /tmp/.uc && sha256sum /tmp/.uc | grep -q " + h + " && cat /tmp/.uc >> '" + remote + ".part' && echo CH\"\"OK";
    bool ok = run_cmd(cmd, 60, out, code, 0.0, lines) && code == 0 && out.find("CHOK") != std::string::npos;
    if (!ok) {
      if (++retries > 20) {
        std::fprintf(stderr, "uartctl: too many chunk retries at offset %zu\n", off);
        return false;
      }
      send_raw("\x03\r");
      drain(0.5);
      continue;
    }
    off += n;
    if (data.empty()) break;
    if ((off / chunk) % 4 == 0 || off == data.size())
      std::fprintf(stderr, "\r  %s: %zu/%zu bytes, %.1f KB/s, retries %zu   ", remote.c_str(), off, data.size(), off / 1024.0 / (now_s() - t0), retries);
  }
  std::fprintf(stderr, "\n");
  if (!run_cmd("mv '" + remote + ".part' '" + remote + "' && sha256sum '" + remote + "'", 60, out, code) || code != 0 || out.find(full) == std::string::npos) {
    std::fprintf(stderr, "uartctl: full-file sha256 mismatch for %s\n", remote.c_str());
    return false;
  }
  std::printf("put %s -> %s ok, %zu bytes, sha256 %s, %.1f s, %zu chunk retries\n", local.c_str(), remote.c_str(), data.size(), full.c_str(), now_s() - t0, retries);
  return true;
}

static bool get_file(const std::string &remote, const std::string &local) {
  std::string out;
  int code;
  if (!run_cmd("stat -c %s '" + remote + "' && sha256sum '" + remote + "'", 60, out, code) || code != 0) {
    std::fprintf(stderr, "uartctl: cannot stat %s\n", remote.c_str());
    return false;
  }
  const size_t size = (size_t)std::strtoull(out.c_str() + out.find_first_of("0123456789"), nullptr, 10);
  const size_t hp = out.find_first_of("0123456789abcdef", out.find('\n'));
  const std::string want = hp == std::string::npos ? "" : out.substr(hp, 64);
  const size_t chunk = 49152;
  std::vector<uint8_t> data;
  size_t retries = 0;
  for (size_t i = 0; i * chunk < size || (size == 0 && i == 0);) {
    if (expired()) return false;
    if (size == 0) break;
    const std::string cmd = "dd if='" + remote + "' bs=" + std::to_string(chunk) + " skip=" + std::to_string(i) + " count=1 2>/dev/null > /tmp/.gc; base64 /tmp/.gc; echo @@H\"\"S@@; sha256sum /tmp/.gc";
    bool ok = run_cmd(cmd, 120, out, code, 0.0) && code == 0;
    std::vector<uint8_t> part;
    if (ok) {
      const size_t m = out.find("@@HS@@");
      ok = m != std::string::npos && base64_decode(out.substr(0, m), part) && out.find(Sha256::of(part.data(), part.size()), m) != std::string::npos;
    }
    if (!ok) {
      std::string head = out.substr(0, 80);
      for (auto &ch : head)
        if ((unsigned char)ch < 32) ch = '.';
      std::fprintf(stderr, "uartctl: get chunk %zu rejected (code %d, out %zu bytes: %s)\n", i, code, out.size(), head.c_str());
      if (++retries > 20) return false;
      continue;
    }
    data.insert(data.end(), part.begin(), part.end());
    ++i;
  }
  if (Sha256::of(data.data(), data.size()) != want) {
    std::fprintf(stderr, "uartctl: get %s full hash mismatch\n", remote.c_str());
    return false;
  }
  std::ofstream o(local, std::ios::binary);
  o.write((const char *)data.data(), (std::streamsize)data.size());
  std::printf("get %s -> %s ok, %zu bytes, sha256 %s, %zu chunk retries\n", remote.c_str(), local.c_str(), data.size(), want.c_str(), retries);
  return true;
}

static int usage() {
  std::fprintf(stderr,
               "usage: uartctl <COMx> <baud> <logfile> <command>\n"
               "  listen <seconds>\n  login [timeout]\n  boottime [timeout] [boot baud]\n  uboot [timeout]\n  run <timeout> <command line>\n  ubrun <timeout> <expect> <line>\n"
               "  put <local> <remote> [chunk]\n  get <remote> <local>\n  setbaud <new>\n  sha <local>\n"
               "every command stops after a deadline (run: its timeout + 30 s, put/get: 3600 s); UARTCTL_DEADLINE=<s> overrides\n");
  return 2;
}

int main(int argc, char **argv) {
  if (argc >= 3 && std::string(argv[1]) == "sha") {
    std::vector<uint8_t> d;
    if (!read_file(argv[2], d)) return 1;
    std::printf("%s\n", Sha256::of(d.data(), d.size()).c_str());
    return 0;
  }
  if (argc < 5) return usage();
  const std::string port = argv[1];
  const int baud = std::atoi(argv[2]);
  g_log = std::fopen(argv[3], "ab");
  const std::string cmd = argv[4];
  if (!open_port(port, baud)) return 1;
  SetConsoleCtrlHandler(on_ctrl, TRUE);
  const double arg5 = argc > 5 ? std::atof(argv[5]) : 0;
  double limit = 3600;
  if (cmd == "listen" || cmd == "ubrun") limit = (arg5 > 0 ? arg5 : 3) + 10;
  if (cmd == "login" || cmd == "uboot") limit = (arg5 > 0 ? arg5 : 120) + 30;
  if (cmd == "run") limit = (arg5 > 0 ? arg5 : 600) + 30;
  if (cmd == "setbaud") limit = 60;
  if (cmd == "boottime") limit = (arg5 > 0 ? arg5 : 180) + 30;
  if (const char *e = std::getenv("UARTCTL_DEADLINE"))
    if (std::atof(e) > 0) limit = std::atof(e);
  g_deadline = now_s() + limit;
  g_what = cmd;
  for (int i = 5; i < argc; ++i) g_what += std::string(" ") + argv[i];
  int rc = 0;
  if (cmd == "listen") {
    const double t = argc > 5 ? std::atof(argv[5]) : 3;
    const double t0 = now_s();
    while (now_s() - t0 < t) pump();
    std::fwrite(g_rx.data(), 1, g_rx.size(), stdout);
  } else if (cmd == "login") {
    rc = login(argc > 5 ? std::atof(argv[5]) : 60) ? 0 : 1;
    if (!rc) std::printf("login ok\n");
  } else if (cmd == "uboot") {
    rc = uboot(argc > 5 ? std::atof(argv[5]) : 120) ? 0 : 1;
    std::printf("%s\n", rc ? "uboot prompt not seen" : "uboot prompt ok");
  } else if (cmd == "run" && argc > 6) {
    std::string line = argv[6];
    for (int i = 7; i < argc; ++i) line += std::string(" ") + argv[i];
    std::string out;
    int code = -1;
    const double t = arg5 > 0 ? arg5 : 600;
    if (!ensure_shell()) {
      rc = 125;
    } else if (!run_cmd("( " + line + " )", t, out, code)) {
      std::fwrite(out.data(), 1, out.size(), stdout);
      std::fprintf(stderr, "\nuartctl: LOI: het thoi gian %.0f s cho lenh tren board: %s\n", t, line.c_str());
      cleanup_board();
      rc = 124;
    } else {
      std::fwrite(out.data(), 1, out.size(), stdout);
      rc = code;
    }
  } else if (cmd == "ubrun" && argc > 7) {
    drain(0.2);
    std::string line = argv[7];
    for (int i = 8; i < argc; ++i) line += std::string(" ") + argv[i];
    send_raw(line + "\r");
    int which;
    const bool ok = wait_any({argv[6]}, std::atof(argv[5]), which, 0);
    std::string clean;
    for (char c : g_rx)
      if (c != '\r') clean += c;
    std::fwrite(clean.data(), 1, clean.size(), stdout);
    rc = ok ? 0 : 124;
  } else if (cmd == "put" && argc > 6) {
    rc = ensure_shell() && put_file(argv[5], argv[6], argc > 7 ? (size_t)std::atoi(argv[7]) : 49152) ? 0 : 1;
  } else if (cmd == "get" && argc > 6) {
    rc = ensure_shell() && get_file(argv[5], argv[6]) ? 0 : 1;
  } else if (cmd == "boottime") {
    rc = boottime(port, argc > 6 ? std::atoi(argv[6]) : 115200, arg5 > 0 ? arg5 : 180);
  } else if (cmd == "setbaud" && argc > 5) {
    drain(0.2);
    const int nb = std::atoi(argv[5]);
    send_raw(std::string("stty ") + argv[5] + "; read -t 8 x; [ \"$x\" = ok ] || stty " + std::to_string(baud) + "\r");
    Sleep(300);
    CloseHandle(g_port);
    if (!open_port(port, nb)) return 1;
    Sleep(300);
    send_raw("ok\r");
    Sleep(300);
    std::string out;
    int code = -1;
    rc = 1;
    for (int i = 0; i < 3 && rc; ++i)
      if (run_cmd("echo baud\"\"ok", 3, out, code) && out.find("baudok") != std::string::npos) rc = 0;
    std::printf("%s %s\n", rc ? "baud change failed, board reverts after 8 s to" : "board console now", rc ? std::to_string(baud).c_str() : argv[5]);
  } else {
    rc = usage();
  }
  if (rc && expired()) {
    std::fprintf(stderr, "uartctl: LOI: '%s' vuot qua gioi han %.0f s (dat UARTCTL_DEADLINE=<giay> de doi), da dung\n", g_what.c_str(), limit);
    if (cmd != "run") cleanup_board();
    if (rc != 124) rc = 124;
  }
  if (g_log) std::fclose(g_log);
  CloseHandle(g_port);
  return rc;
}
