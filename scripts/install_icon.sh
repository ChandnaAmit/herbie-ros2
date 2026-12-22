#!/usr/bin/env bash
# Puts the Herbie Field Run entry in the app launcher (Super+Space) and on ~/Desktop.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")   # fills in @REPO@: a desktop file needs a full path
for d in ~/Desktop ~/.local/share/applications; do
  mkdir -p "$d"
  sed "s|@REPO@|$REPO|" "$HERE/herbie_field.desktop" > "$d/herbie_field.desktop"
  chmod +x "$d/herbie_field.desktop"
done
# GNOME asks before running a desktop file it does not trust.
gio set ~/Desktop/herbie_field.desktop metadata::trusted true 2>/dev/null || true
echo "Installed herbie_field.desktop"
