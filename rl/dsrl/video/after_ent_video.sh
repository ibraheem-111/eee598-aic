#!/usr/bin/env bash
# Board-6 videos for the deck (2026-11-22), queued on the GPU lock so it starts only after the fixed-entropy run and
# its eval have released the GPU. Base xvla-aic-v4 once on eval board 6; recommended-reward DSRL seed 2
# (dsrl-xvla-b1.5-rec-s2: correct-port insertion on board 6 in 2 of its 3 eval runs) three times on board 6, because
# each recording is a new run and may not insert. Gives up if it would start after Sunday 10:30 (deck at 12:00).
#   setsid nohup sg docker -c "flock $GPU_LOCK video/after_ent_video.sh" > logs/video_b6.log 2>&1 &
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
HERE="$(cd "$(dirname "$0")/.." && pwd)"
say() { echo "$(date '+%F %T') $*"; }
[ "$(date +%s)" -lt "$(date -d '2026-11-22 10:30' +%s)" ] || { say "too late, videos skipped"; exit 0; }
grep -qE "ent all done|HARD STOP" "$LOGS_DIR/dsrl_b1.5_rec_ent.log" || say "warning: ent run log has no end line"
say "record base on board 6"
"$HERE/video/record_video.sh" board6 xvla-aic-v4 "$HERE/eval/video_b6_x1.yaml" > "$LOGS_DIR/video_b6_base.log" 2>&1; say "  exit $?"
say "record rec-reward seed 2 on board 6, 3 runs"
"$HERE/video/record_video.sh" board6 dsrl-xvla-b1.5-rec-s2 "$HERE/eval/video_b6_x3.yaml" > "$LOGS_DIR/video_b6_rec.log" 2>&1; say "  exit $?"
for p in xvla-aic-v4 dsrl-xvla-b1.5-rec-s2; do
  say "$p scoring:"; grep -A3 -E "^trial_[0-9]+:" "$RUNS_DIR/videos/board6/$p/results/scoring.yaml" 2>/dev/null | grep -E "trial_|score:" | head -12
done
say "2026-11-22 06:05: the single base recording went to the wrong port (-11), unlike its 3 eval runs on board 6 (no insertion, ~4.8 cm); base re-recorded 3 times as board6_base3 (record_video.sh board6_base3 xvla-aic-v4 eval/video_b6_x3.yaml)"
ls -la "$RUNS_DIR/videos/board6/mp4/" 2>/dev/null
say "video job done"
