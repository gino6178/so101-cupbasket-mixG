#!/bin/bash
# Join the release parts into deploy_<name>.tar, check md5, unpack to ./5999
# Usage: bash join.sh [mixS|mixH|mixG]   (run in the folder holding deploy_<name>.tar.part00..06 and deploy_<name>.md5;
#        with no argument it uses the deploy_*.md5 found here)
set -e
N=${1:-$(ls deploy_*.md5 | head -1 | sed 's/^deploy_//; s/\.md5$//')}
cat deploy_$N.tar.part0? > deploy_$N.tar
want=$(head -1 deploy_$N.md5 | cut -d' ' -f1)
got=$(md5sum deploy_$N.tar | cut -d' ' -f1)
[ "$want" = "$got" ] || { echo "MD5 mismatch: $got (expected $want)"; exit 1; }
echo "md5 OK $got"
tar -xf deploy_$N.tar
echo "unpacked: $(pwd)/5999"
