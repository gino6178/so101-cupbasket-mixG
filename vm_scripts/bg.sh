#!/bin/bash
# bg.sh <log> <cmd...>: detach fully
L=$1; shift
setsid nohup "$@" > "$L" 2>&1 < /dev/null &
echo "BG pid $!"
