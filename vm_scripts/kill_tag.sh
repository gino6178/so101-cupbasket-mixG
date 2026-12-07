#!/bin/bash
# kill_tag.sh <tag>: stop the training whose --run_name is <tag> (launcher, uv, python, forked workers)
for p in $(pgrep -f "[r]un_name $1( |$)"); do pkill -TERM -P $p 2>/dev/null; kill -TERM $p 2>/dev/null; done
sleep 3
for p in $(pgrep -f "[r]un_name $1( |$)"); do kill -KILL $p 2>/dev/null; done
pgrep -fc "[r]un_name $1( |$)"
