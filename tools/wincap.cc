#include <windows.h>
#include <gdiplus.h>

#include <cstdio>
#include <cwctype>
#include <string>

static std::wstring lower(std::wstring s) {
  for (auto &c : s) c = (wchar_t)std::towlower(c);
  return s;
}

static std::wstring widen(const char *s) {
  const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
  std::wstring w(n > 0 ? n - 1 : 0, L'\0');
  if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s, -1, &w[0], n);
  return w;
}

struct Find {
  std::wstring key;
  HWND hit = nullptr;
  std::wstring title;
};

static BOOL CALLBACK enum_cb(HWND h, LPARAM lp) {
  Find &f = *reinterpret_cast<Find *>(lp);
  if (!IsWindowVisible(h) || GetWindow(h, GW_OWNER)) return TRUE;
  wchar_t buf[512];
  const int n = GetWindowTextW(h, buf, 512);
  if (n <= 0) return TRUE;
  std::wstring t(buf, n);
  if (lower(t).find(f.key) == std::wstring::npos) return TRUE;
  f.hit = h;
  f.title = t;
  return FALSE;
}

static bool png_encoder(CLSID &clsid) {
  UINT num = 0, size = 0;
  Gdiplus::GetImageEncodersSize(&num, &size);
  if (!size) return false;
  std::string mem(size, '\0');
  auto *info = reinterpret_cast<Gdiplus::ImageCodecInfo *>(&mem[0]);
  Gdiplus::GetImageEncoders(num, size, info);
  for (UINT i = 0; i < num; ++i)
    if (std::wstring(info[i].MimeType) == L"image/png") {
      clsid = info[i].Clsid;
      return true;
    }
  return false;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: wincap <title substring> <out.png> [wait ms]\n");
    return 2;
  }
  SetProcessDPIAware();
  Find f;
  f.key = lower(widen(argv[1]));
  EnumWindows(enum_cb, reinterpret_cast<LPARAM>(&f));
  if (!f.hit) {
    std::fprintf(stderr, "wincap: khong tim thay cua so co tieu de chua \"%s\"\n", argv[1]);
    return 1;
  }
  ShowWindow(f.hit, SW_RESTORE);
  ShowWindow(f.hit, SW_MAXIMIZE);
  keybd_event(VK_MENU, 0, 0, 0);
  SetForegroundWindow(f.hit);
  keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0);
  BringWindowToTop(f.hit);
  Sleep(argc > 3 ? std::atoi(argv[3]) : 2000);
  RECT r;
  GetWindowRect(f.hit, &r);
  HMONITOR mon = MonitorFromWindow(f.hit, MONITOR_DEFAULTTONEAREST);
  MONITORINFO mi{};
  mi.cbSize = sizeof(mi);
  GetMonitorInfo(mon, &mi);
  if (r.left < mi.rcWork.left) r.left = mi.rcWork.left;
  if (r.top < mi.rcWork.top) r.top = mi.rcWork.top;
  if (r.right > mi.rcWork.right) r.right = mi.rcWork.right;
  if (r.bottom > mi.rcWork.bottom) r.bottom = mi.rcWork.bottom;
  const int w = r.right - r.left, h = r.bottom - r.top;
  if (w <= 0 || h <= 0) {
    std::fprintf(stderr, "wincap: kich thuoc cua so khong hop le\n");
    return 1;
  }
  HDC scr = GetDC(nullptr);
  HDC dc = CreateCompatibleDC(scr);
  HBITMAP bmp = CreateCompatibleBitmap(scr, w, h);
  HGDIOBJ old = SelectObject(dc, bmp);
  BitBlt(dc, 0, 0, w, h, scr, r.left, r.top, SRCCOPY | CAPTUREBLT);
  SelectObject(dc, old);
  Gdiplus::GdiplusStartupInput gin;
  ULONG_PTR tok = 0;
  Gdiplus::GdiplusStartup(&tok, &gin, nullptr);
  int rc = 1;
  {
    Gdiplus::Bitmap img(bmp, nullptr);
    CLSID clsid;
    const std::wstring out = widen(argv[2]);
    if (png_encoder(clsid) && img.Save(out.c_str(), &clsid, nullptr) == Gdiplus::Ok) rc = 0;
  }
  Gdiplus::GdiplusShutdown(tok);
  DeleteObject(bmp);
  DeleteDC(dc);
  ReleaseDC(nullptr, scr);
  if (rc) {
    std::fprintf(stderr, "wincap: luu PNG that bai\n");
    return rc;
  }
  std::printf("wincap: %dx%d tu cua so \"%ls\"\n", w, h, f.title.c_str());
  return 0;
}
