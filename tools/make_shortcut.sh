#!/usr/bin/env bash
#
# Put a clickable launcher on the desktop.
#
#   bash tools/make_shortcut.sh
#
# A USB drive is FAT32, which has no executable bit, so the desktop will not
# run START.sh by clicking it no matter what the file says. The shortcut
# itself therefore has to live on the machine's own disk, where the bit
# survives; it points back at whichever drive this script was run from.
#
# Re-run it if the drive next mounts somewhere else -- the path is written in
# at the time this runs, and a shortcut to a path that no longer exists fails
# silently, which is the worst way to discover it minutes before presenting.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
mkdir -p "$DESK"
FILE="$DESK/ICT Help Desk prototype.desktop"

cat > "$FILE" <<EOF
[Desktop Entry]
Type=Application
Name=ICT Help Desk prototype
Comment=Moi University — MSc research prototype
Exec=bash -c 'cd "$HERE" && bash "$HERE/START.sh"; echo; echo "Press Enter to close."; read _'
Path=$HERE
Terminal=true
Icon=utilities-terminal
Categories=Education;
EOF

chmod +x "$FILE"
# GNOME will not launch a desktop file it has not been told to trust, and says
# nothing useful when it refuses.
gio set "$FILE" metadata::trusted true 2>/dev/null || true

printf '\n  Shortcut created\n    %s\n  pointing at\n    %s\n\n' "$FILE" "$HERE"
printf '  Double-click it to start. If the desktop asks whether to trust it, say yes.\n'
printf '  Run this again if the drive mounts at a different path.\n\n'
