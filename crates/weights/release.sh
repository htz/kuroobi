#!/bin/sh
# Releases <weights dir>/{eval,endgame}.zst as the next version of this build's weights format: release.sh <weights dir>
set -eu
dir=$(cd "$1" && pwd)
cd "$(dirname "$0")/../.."
repo=htz/kuroobi
format=$(sed -n 's/^pub const FORMAT: u32 = \([0-9]*\);$/\1/p' src/weights_file.rs)
[ -n "$format" ] || { echo "no FORMAT in src/weights_file.rs" >&2; exit 1; }

last=$(gh api "repos/$repo/git/matching-refs/tags/weights-v$format." --jq '.[].ref' | sed 's/.*\.//' | sort -n | tail -1)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
id=$(cargo run --release -q -p weights --bin weights_release -- "$dir" $((${last:-0} + 1)) "$(date +%Y-%m-%d)" "$stage/out")

cat "$stage/out/manifest.json"
printf 'Release %s on %s? [y/N] ' "$id" "$repo"
read -r answer
[ "$answer" = y ] || exit 1
# Everything goes up in one call, so the tag never stands without its files; --latest=false leaves that to the app.
gh release create "$id" "$stage"/out/* --repo "$repo" --target "$(git rev-parse HEAD)" --latest=false \
  --title "Weights ${id#weights-v}" --notes "For builds that read weights $format.x."
