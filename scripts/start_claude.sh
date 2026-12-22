#!/usr/bin/env bash
# The Claude button on the Corebrum top bar (waybar custom/claude) runs this in
# a terminal: Herbie's environment, the workspace, then the last Claude session.
source ~/herbie_setup/env.sh
cd ~/herbie_ws || exit 1
claude --continue
# Keep the window open as a shell when Claude exits.
exec bash
