$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Drawing
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class Win {
  [StructLayout(LayoutKind.Sequential)] public struct Rect { public int L, T, R, B; }
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr w);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr w, out Rect r);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr w, IntPtr dc, uint flags);
  [DllImport("dwmapi.dll")] public static extern int DwmGetWindowAttribute(IntPtr w, int attr, out Rect r, int size);
}
'@
[void][Win]::SetProcessDPIAware()
$w = [IntPtr][long]$env:KUROOBI_WINDOW
if ([Win]::IsIconic($w)) { throw 'the window is minimized' }
$r = New-Object Win+Rect
$f = New-Object Win+Rect
if (-not [Win]::GetWindowRect($w, [ref]$r)) { throw 'no such window' }
$all = New-Object System.Drawing.Bitmap ($r.R - $r.L), ($r.B - $r.T)
$g = [System.Drawing.Graphics]::FromImage($all)
$dc = $g.GetHdc()
# 2 is PW_RENDERFULLCONTENT, without which a web view comes out black.
$ok = [Win]::PrintWindow($w, $dc, 2)
$g.ReleaseHdc($dc)
if (-not $ok) { throw 'PrintWindow failed' }
# 9 is DWMWA_EXTENDED_FRAME_BOUNDS: the window without its invisible resize borders.
if ([Win]::DwmGetWindowAttribute($w, 9, [ref]$f, 16) -ne 0) { $f = $r }
$crop = New-Object System.Drawing.Rectangle ($f.L - $r.L), ($f.T - $r.T), ($f.R - $f.L), ($f.B - $f.T)
$all.Clone($crop, $all.PixelFormat).Save($env:KUROOBI_SHOT, [System.Drawing.Imaging.ImageFormat]::Png)
