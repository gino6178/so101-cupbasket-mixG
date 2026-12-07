#!/bin/bash
# prof.sh <run_name>: 30 s py-spy profile of that training process, top frames by inclusive share
P=$(pgrep -f "[r]un_name $1" | xargs -n1 sh -c 'cat /proc/$0/cmdline | tr "\0" " " | grep -q python && echo $0' | head -1)
echo "pid $P ptrace_scope $(cat /proc/sys/kernel/yama/ptrace_scope)"
sudo -n ~/pyspy/bin/py-spy record -p $P -d 30 -r 50 -f raw -o /tmp/prof_$1.txt --nonblocking 2>&1 | tail -2
python3 - "$1" <<'PY'
import collections, sys
c = collections.Counter(); tot = 0
for line in open(f"/tmp/prof_{sys.argv[1]}.txt"):
    st, _, n = line.rstrip().rpartition(" "); n = int(n); tot += n
    seen = set()
    for fr in st.split(";"):
        k = fr[:140]
        if k in seen: continue
        seen.add(k); c[k] += n
print("total", tot)
for k, v in c.most_common(50): print(f"{100*v/tot:5.1f}% {k}")
PY
