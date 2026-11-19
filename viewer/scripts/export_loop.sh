#!/usr/bin/env bash
# Resumable export driver: reruns export_video.mjs in bounded chunks until it finishes (exit 0 = clean, 2 = console errors).
# Usage: scripts/export_loop.sh <log> <export_video.mjs args...>   (survives interruption: just rerun the same command)
set -u
log="$1"; shift
cd "$(dirname "$0")/.."
for i in $(seq 1 500); do
  node scripts/export_video.mjs "$@" >>"$log" 2>&1
  rc=$?
  echo "[loop] pass $i exit $rc $(date -Is)" >>"$log"
  if [ $rc -eq 0 ] || [ $rc -eq 2 ]; then exit $rc; fi
  sleep 2
done
exit 1
