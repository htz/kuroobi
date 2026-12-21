#!/bin/bash
# Builds Kuroobi.app for one Mac architecture, without the weights and the developers' features, and zips it.
#   usage: crates/gui/tools/bundle-app.sh <arm64|x86_64> [out dir]
set -euo pipefail
cd "$(dirname "$0")/../../.."

arch=${1:?usage: bundle-app.sh <arm64|x86_64> [out dir]}
out=${2:-target/bundle/$arch}
case $arch in
  arm64) triple=aarch64-apple-darwin ;;
  x86_64) triple=x86_64-apple-darwin ;;
  *) echo "unknown architecture: $arch (arm64 or x86_64)" >&2; exit 1 ;;
esac
(cd crates/gui && node tools/licenses.mjs && npm run build:release)
# Joined to the target's own flags in .cargo/config.toml, which a RUSTFLAGS variable would replace.
remap="\"--remap-path-prefix=$PWD=kuroobi\",\"--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo\",\"--remap-path-prefix=$HOME=home\""
cargo build --release -p gui --target "$triple" --no-default-features --features tauri/custom-protocol \
  --target-dir target/handout --config "target.$triple.rustflags=[$remap]"
bin=target/handout/$triple/release/kuroobi-gui

# Two letters or more: on x86_64 the book's `KUROOBI_BOOK_` is compared in code, eight bytes at a time, the next opcode reads as "H".
left=$(strings -a "$bin" | grep -v KUROOBI_BOOK_ \
  | grep -oE "$HOME|KUROOBI_[A-Z_]{2,}|\b([a-z]+_)*(ggs|flipsight|skatgame|kuroobi_js|no-control)[a-z_]*|[a-z_.]*\.sock" | sort | uniq -c || true)
js=$(grep -oE '`(ggs|fs)_[a-z_]+`|js_log|control_(info|reply)|env_overrides|(theme|lang)_override' crates/gui/ui-release/assets/*.js | sort | uniq -c || true)
if [ -n "$left$js" ]; then
  printf 'what only developers use is in the app:\n%s\n%s\n' "$left" "$js" >&2
  exit 1
fi

conf=crates/gui/tauri.conf.json
field() { python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$conf" "$1"; }
name=$(field productName)
version=$(field version)
identifier=$(field identifier)

app=$out/$name.app
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$bin" "$app/Contents/MacOS/kuroobi-gui"
cp crates/gui/icons/icon.icns "$app/Contents/Resources/icon.icns"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>$name</string>
  <key>CFBundleDisplayName</key><string>$name</string>
  <key>CFBundleIdentifier</key><string>$identifier</string>
  <key>CFBundleExecutable</key><string>kuroobi-gui</string>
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

zip=$out/$name-$arch.zip
rm -f "$zip"
ditto -c -k --keepParent "$app" "$zip"
echo "$app"
echo "$zip"
