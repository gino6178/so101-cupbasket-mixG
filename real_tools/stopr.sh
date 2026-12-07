#!/bin/bash
# stopr.sh: stop the real-look generation (drivers, recorders, sims, converters). No shutdown.
pkill -f '[r]ealgen'; pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; sleep 6; pkill -f '[c]onvreal'; pkill -f '[c]onvert_to_lerobot'; sudo shutdown -c 2>/dev/null; echo STOPPED
