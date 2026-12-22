#!/usr/bin/env bash
# The Shutdown button on the Corebrum top bar (waybar custom/shutdown).
# Corebrum's power menu asks "Power off? / Cancel" before it powers off.
exec /usr/local/bin/corebrum-power-menu launch poweroff
