#!/bin/sh
# Builds kuroobi_ai.wasm, single-threaded and threaded (wasm32-wasip1-threads, for a cross-origin isolated page),
# into public/engine/ under their hashes (the names the site asks for) and, unless --wasm,
# stages web/model/eval.bin, endgame.bin and book.bin there as the deployed model is laid out, for `npm run dev` and `npm run preview`.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
out=$here/public/engine
hash12() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -c1-12; }

cargo build --manifest-path "$here/../Cargo.toml" -p web --release --target wasm32-unknown-unknown
cargo build --manifest-path "$here/../Cargo.toml" -p web --release --target wasm32-wasip1-threads
rm -rf "$out"
mkdir -p "$out"
# astro.config.mjs hashes these copies; the site asks for the hashed names.
cp "$here/../target/wasm32-unknown-unknown/release/kuroobi_ai.wasm" "$out/kuroobi_ai.wasm"
cp "$out/kuroobi_ai.wasm" "$out/kuroobi_ai-$(hash12 "$out/kuroobi_ai.wasm").wasm"
cp "$here/../target/wasm32-wasip1-threads/release/kuroobi_ai.wasm" "$out/kuroobi_ai_mt.wasm"
cp "$out/kuroobi_ai_mt.wasm" "$out/kuroobi_ai-mt-$(hash12 "$out/kuroobi_ai_mt.wasm").wasm"

[ "${1:-}" = --wasm ] && exit 0
# Prints `"url":"/engine/<name>-<hash>.bin","bytes":<size>,"sent":<brotli size>` for model/<name>.bin, copied in
# under that name; without brotli, "sent" is left out and the page shows the size itself.
stage() {
  f=$here/model/$1.bin
  [ -s "$f" ] || { echo "no $f" >&2; exit 1; }
  n=$1-$(hash12 "$f").bin
  cp "$f" "$out/$n"
  printf '"url":"/engine/%s","bytes":%s' "$n" "$(wc -c < "$f" | tr -d ' ')"
  if command -v brotli > /dev/null; then printf ',"sent":%s' "$(brotli -q 11 -c "$f" | wc -c | tr -d ' ')"; fi
}
net=$(stage eval)
order=$(stage endgame)
book=$(stage book)
printf '{%s,"order":{%s},"book":{%s}}\n' "$net" "$order" "$book" > "$out/model.json"
