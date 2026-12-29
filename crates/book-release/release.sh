#!/bin/sh
# Releases <book.zst> as the next version of this build's book format: release.sh <book.zst>
set -eu
book=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$(dirname "$0")/../.."
repo=htz/kuroobi-book
format=$(sed -n 's/^pub const FORMAT: u32 = \([0-9]*\);$/\1/p' src/book.rs)
[ -n "$format" ] || { echo "no FORMAT in src/book.rs" >&2; exit 1; }

last=$(gh api "repos/$repo/git/matching-refs/tags/v$format." --jq '.[].ref' | sed 's/.*\.//' | sort -n | tail -1)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
id=$(cargo run --release -q -p book-release --bin book_release -- "$book" $((${last:-0} + 1)) "$(date +%Y-%m-%d)" "$stage/out")

cat "$stage/out/manifest.json"
printf 'Release %s on %s? [y/N] ' "$id" "$repo"
read -r answer
[ "$answer" = y ] || exit 1
# Everything goes up in one call, so the tag never stands without its files.
gh release create "$id" "$stage"/out/* --repo "$repo" \
  --title "Book ${id#v}" --notes "For builds that read book $format.x."
