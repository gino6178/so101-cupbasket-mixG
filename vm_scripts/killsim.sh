#!/bin/bash
# killsim.sh <tag>...: stop the Isaac teacher/policy sim runs with these v4rec tags (whole process tree + their evcat launcher)
kt() { for c in $(pgrep -P $1); do kt $c; done; kill -TERM $1 2>/dev/null; }
for t in "$@"; do
  for p in $(pgrep -f "[v]4go.sh v4rec $t "); do
    pp=$(ps -o ppid= -p $p | tr -d ' '); gp=$(ps -o ppid= -p $pp | tr -d ' ')
    for q in $pp $gp; do ps -o args= -p $q | grep -q 'evcat_t.sh' && kill -TERM $q 2>/dev/null; done
    kt $p
  done
done
sleep 5
for t in "$@"; do pgrep -f "v4rec $t " > /dev/null && for p in $(pgrep -f "[v]4rec $t "); do kill -KILL $p 2>/dev/null; done; done
sleep 2; for t in "$@"; do echo "$t left: $(pgrep -fc "[v]4rec $t ")"; done
