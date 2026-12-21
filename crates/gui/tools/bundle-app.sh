#!/bin/bash
# Builds the app handed out for one platform, without the weights and the developers' features, and zips it.
# With --pgo it is optimized with the profile of tools/pgo.rs, run on the weights in <weights dir>.
#   usage: crates/gui/tools/bundle-app.sh <variant> [--pgo <weights dir>] [out dir]
#   variants: macos-arm64, macos-x64, windows-x64, windows-x64-avx512, windows-arm64
set -euo pipefail
cd "$(dirname "$0")/../../.."

usage="usage: bundle-app.sh <macos-arm64|macos-x64|windows-x64|windows-x64-avx512|windows-arm64> [--pgo <weights dir>] [out dir]"
variant=${1:?$usage}
shift
weights=
if [ "${1:-}" = --pgo ]; then
  weights=${2:?$usage}
  shift 2
fi
out=${1:-target/bundle/$variant}
cpu=
case $variant in
  macos-arm64) triple=aarch64-apple-darwin ;;
  macos-x64) triple=x86_64-apple-darwin ;;
  windows-x64) triple=x86_64-pc-windows-msvc ;;
  windows-x64-avx512) triple=x86_64-pc-windows-msvc cpu=x86-64-v4 ;;
  windows-arm64) triple=aarch64-pc-windows-msvc ;;
  *) echo "$usage" >&2; exit 1 ;;
esac
exe=
case $triple in *windows*) exe=.exe ;; esac

# The paths as rustc sees them: on Windows, not Git Bash's /c/... but C:\...
native() { if command -v cygpath >/dev/null; then cygpath -w "$1"; else echo "$1"; fi; }
root=$(native "$PWD")
cargo_home=$(native "${CARGO_HOME:-$HOME/.cargo}")
home=$(native "$HOME")
# Joined to the target's own flags in .cargo/config.toml, which a RUSTFLAGS variable would replace.
# TOML literal strings, so a Windows path's backslashes stay as they are.
flags="'--remap-path-prefix=$root=kuroobi','--remap-path-prefix=$cargo_home=cargo','--remap-path-prefix=$home=home'"
build() { # <target dir> <extra flags> <cargo arguments>...
  local dir=$1 extra=$2
  shift 2
  cargo build --release --color never -p gui --target "$triple" --no-default-features --target-dir "$dir" \
    --config "target.$triple.rustflags=[$flags$extra]" "$@"
}
tools=$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin
profdata() { "$tools/llvm-profdata$exe" "$@"; }

(cd crates/gui && node tools/licenses.mjs && npm run build:release)

mkdir -p target/pgo
use=
if [ -n "$weights" ]; then
  raw=target/pgo/$variant/raw
  rm -rf "$raw"
  mkdir -p "$raw"
  # Profiled at the target's own level: the runners have no AVX-512, and only the functions whose code
  # differs at x86-64-v4 (the vector kernels) go without the profile.
  link=
  # The MSVC linker for ARM64 pads the profile's names apart, and every profile then reads as "symbol name is empty".
  [ "$triple" = aarch64-pc-windows-msvc ] && link=",'-Clinker=$(native "$tools/rust-lld.exe")','-Clinker-flavor=lld-link'"
  build target/pgo/gen ",'-Cprofile-generate=$(native "$PWD/$raw")'$link" --bin kuroobi-pgo --features tauri/custom-protocol,pgo
  "target/pgo/gen/$triple/release/kuroobi-pgo$exe" "$weights" problems/calib1030.obf
  profile=target/pgo/$variant.profdata
  profdata merge -o "$profile" "$raw"/*.profraw
  use=",'-Cprofile-use=$(native "$PWD/$profile")','-Cllvm-args=-pgo-warn-missing-function'"
fi
log=target/pgo/$variant-build.log
[ -n "$cpu" ] && use="$use,'-Ctarget-cpu=$cpu'"
build target/handout "$use" --bin kuroobi-gui --features tauri/custom-protocol > "$log" 2>&1 \
  || { grep -v 'no profile data available' "$log" >&2; exit 1; }
bin=target/handout/$triple/release/kuroobi-gui$exe

# The profile counts only if the engine in the app has the names it was taken under: built with other
# features, the crate gets another name and every function in it goes without.
if [ -n "$use" ]; then
  crate=$(grep -oE 'Cs[0-9A-Za-z]+_7kuroobi' "$log" | sort -u)
  profdata show --all-functions "$profile" > "target/pgo/$variant-functions.txt"
  if [ "$(printf '%s\n' "$crate" | wc -l)" -ne 1 ] || ! grep -q "$crate" "target/pgo/$variant-functions.txt"; then
    echo "the profile does not name the engine built into the app (${crate:-no name})" >&2
    exit 1
  fi
  echo "functions without the profile, by crate:"
  sed -nE 's/^warning: ([a-z_0-9]+)\.[^:]*: no profile data available.*/\1/p' "$log" | sort | uniq -c
  echo "profile mismatches: $(grep -c 'control flow change\|hash mismatch\|out of date' "$log" || true)"
fi

# Code reads as text now and then, so a name is looked for only where it is long or joined to another
# word: on x86_64 the book's `KUROOBI_BOOK_` is compared eight bytes at a time and the next opcode reads
# as "H", and the bytes 67 67 73 of an instruction read as "ggs".
names='KUROOBI_[A-Z_]{2,}|\b([a-z]+[_-])+ggs[a-z_]*|\bggs_[a-z_]+|\b([a-z]+_)*(flipsight|skatgame|kuroobi_js|no-control)[a-z_]*|[a-z_.]*\.sock'
left=$( { LC_ALL=C grep -aboE "$names" "$bin" | grep -v ':KUROOBI_BOOK_'
  for p in "$root" "$cargo_home" "$home" "$PWD" "$HOME"; do LC_ALL=C grep -aboF "$p" "$bin" | head -1; done; } || true)
js=$(grep -oE '`(ggs|fs)_[a-z_]+`|js_log|control_(info|reply)|env_overrides|(theme|lang)_override' crates/gui/ui-release/assets/*.js | sort | uniq -c || true)
if [ -n "$left$js" ]; then
  printf 'what only developers use is in the app (byte offset:text):\n%s\n%s\n' "$left" "$js" >&2
  exit 1
fi

conf=crates/gui/tauri.conf.json
field() { node -p "require('./$conf').$1"; }
name=$(field productName)
version=$(field version)
identifier=$(field identifier)
mkdir -p "$out"
zip=$out/$name-$variant.zip
rm -f "$zip"

case $triple in
  *apple*)
    app=$out/$name.app
    rm -rf "$app"
    mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
    cp "$bin" "$app/Contents/MacOS/$name"
    cp crates/gui/icons/icon.icns "$app/Contents/Resources/icon.icns"
    cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>$name</string>
  <key>CFBundleDisplayName</key><string>$name</string>
  <key>CFBundleIdentifier</key><string>$identifier</string>
  <key>CFBundleExecutable</key><string>$name</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>10.13</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.board-games</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
    codesign --force --deep --sign - "$app"
    ditto -c -k --keepParent "$app" "$zip"
    echo "$app"
    ;;
  *)
    dir=$out/$name
    rm -rf "$dir"
    mkdir -p "$dir"
    cp "$bin" "$dir/$name.exe"
    (cd "$out" && powershell -NoProfile -Command "Compress-Archive -Path '$name' -DestinationPath '$name-$variant.zip'")
    echo "$dir/$name.exe"
    ;;
esac
echo "$zip"
