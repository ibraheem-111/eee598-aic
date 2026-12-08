#!/usr/bin/env bash
# Side-by-side clips of two policies on the same boards (from video/make_clip.py), the shorter one held on its last
# frame, plus one reel of all boards.
#   video/side_by_side.sh <label> <policy A> <policy B> [boards...]   (default: every board both have)
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
LABEL="${1:?label}"; A="${2:?policy A}"; B="${3:?policy B}"; shift 3
MEDIA="${RUNS:-$RUNS_DIR}/videos/$LABEL/mp4"; OUT="$MEDIA/side_${A}_vs_${B}"; mkdir -p "$OUT"
boards=("$@")
[ ${#boards[@]} -gt 0 ] || boards=($(ls "$MEDIA"/"${A}"_b*.mp4 | sed -E 's/.*_b([0-9]+)\.mp4/\1/'))
list="$OUT/reel.txt"; : > "$list"
for b in "${boards[@]}"; do
  b=$(printf %02d "$((10#$b))"); fa="$MEDIA/${A}_b$b.mp4"; fb="$MEDIA/${B}_b$b.mp4"
  [ -f "$fa" ] && [ -f "$fb" ] || { echo "board $b: missing a clip, skipped"; continue; }
  dur=$(for f in "$fa" "$fb"; do ffprobe -v error -show_entries format=duration -of csv=p=0 "$f"; done | sort -n | tail -n1)
  ffmpeg -loglevel error -y -i "$fa" -i "$fb" -filter_complex \
    "[0:v]tpad=stop_mode=clone:stop_duration=60[a];[1:v]tpad=stop_mode=clone:stop_duration=60[b];[a][b]hstack=inputs=2:shortest=0[v]" \
    -map "[v]" -t "$dur" \
    -c:v libx264 -crf 22 -preset medium -pix_fmt yuv420p "$OUT/b$b.mp4" && { echo "file 'b$b.mp4'" >> "$list"; echo "board $b done"; } || echo "board $b FAILED"
done
ffmpeg -loglevel error -y -f concat -safe 0 -i "$list" -c copy "$OUT/reel.mp4" && echo "reel: $OUT/reel.mp4"
