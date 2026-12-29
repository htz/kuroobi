#!/bin/bash
# Writes the notes of the release <tag>: what changed in the app since the tag before it, then the files.
#   usage: crates/gui/tools/release-notes.sh <tag>
set -euo pipefail
cd "$(dirname "$0")/../../.."

tag=${1:?usage: release-notes.sh <tag>}
prev=$(git describe --tags --abbrev=0 --match 'v*' "$tag^" 2>/dev/null || true)

# What the app is built from: the engine, the GUI and the crates only it uses.
paths=(src crates/gui crates/play crates/weights crates/book-release)
section() { # <title> <prefix>
  local lines
  lines=$(git log --no-merges --reverse --format=%s "$prev..$tag" -- "${paths[@]}" \
    | sed -nE "s/^$2(\([^)]*\))?!?: *(.*)/- \2/p" \
    | awk '{ print toupper(substr($0, 1, 3)) substr($0, 4) }')
  [ -n "$lines" ] && printf '### %s\n\n%s\n\n' "$1" "$lines"
  return 0
}

if [ -n "$prev" ]; then
  printf '## Changes since %s\n\n' "$prev"
  changes=$(section New feat; section Fixed fix; section Faster perf)
  if [ -n "$changes" ]; then printf '%s\n\n' "$changes"; else printf 'No change to the app itself.\n\n'; fi
else
  printf 'The first release.\n\n'
fi

cat <<'FILES'
## Files

| File | For |
|---|---|
| `Kuroobi-macos-arm64.zip` | Mac with Apple silicon |
| `Kuroobi-windows-x64.zip` | Windows on Intel or AMD |
| `Kuroobi-windows-x64-avx512.zip` | Windows on Intel or AMD with AVX-512 (faster; does not start without it) |
| `Kuroobi-windows-arm64.zip` | Windows on ARM |

The app downloads its weights on first start.

## Opening it the first time

The app is not signed, so the system stops it the first time it is opened:

- **macOS**: close the warning, then in System Settings → Privacy & Security, click **Open Anyway** beside "Kuroobi.app" and confirm.
- **Windows**: on "Windows protected your PC", click **More info**, then **Run anyway**.
FILES
