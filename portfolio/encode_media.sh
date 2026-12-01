#!/bin/zsh
set -euo pipefail

DIR="/Users/muadhsambul/Downloads/cuas-sim-portfolio"
FRAMES="$DIR/frames"
MEDIA="$DIR/media"
mkdir -p "$MEDIA"

# Clips to encode. GIFs are generated only for the strongest loops.
CLIPS=(cuas-fob-base-orbit cuas-fob-strike cuas-fob-fire-orbit cuas-marl-split cuas-marl-bunker-strike cuas-marl-engineering cuas-studio-ui)
GIFS=(cuas-fob-base-orbit cuas-fob-strike cuas-marl-bunker-strike cuas-marl-split)

for name in "${CLIPS[@]}"; do
  src="$FRAMES/$name"
  [[ -d "$src" ]] || { echo "missing $src"; continue; }
  echo "encoding $name"
  ffmpeg -hide_banner -loglevel error -y -framerate 30 -i "$src/f_%04d.png" \
    -c:v libx264 -preset slow -crf 17 -pix_fmt yuv420p -movflags +faststart \
    -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
    "$MEDIA/$name.mp4"

  # 16:9 thumbnail from the first frame.
  ffmpeg -hide_banner -loglevel error -y -i "$MEDIA/$name.mp4" \
    -vf "select=eq(n\,0),scale=1280:-2" -frames:v 1 -q:v 3 \
    "$MEDIA/$name-poster.jpg"

  if (( ${GIFS[(Ie)$name]} )); then
    echo "gif $name"
    local ss=0 gif_t=4
    case "$name" in
      cuas-marl-split) ss=3; gif_t=3 ;;
      cuas-marl-bunker-strike) ss=0; gif_t=3 ;;
    esac
    ffmpeg -hide_banner -loglevel error -y -ss "$ss" -t "$gif_t" -i "$MEDIA/$name.mp4" \
      -vf "fps=12,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=192:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
      -loop 0 "$MEDIA/$name.gif"
  fi
done

echo
ls -lh "$MEDIA"
