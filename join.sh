#!/bin/bash
# Join the release parts into deploy_mixG.tar, check md5, unpack to ./5999
# Usage: bash join.sh   (run in the folder holding deploy_mixG.tar.part00..06 and deploy_mixG.md5)
set -e
cat deploy_mixG.tar.part0? > deploy_mixG.tar
want=$(head -1 deploy_mixG.md5 | cut -d' ' -f1)
got=$(md5sum deploy_mixG.tar | cut -d' ' -f1)
[ "$want" = "$got" ] || { echo "MD5 mismatch: $got (expected $want)"; exit 1; }
echo "md5 OK $got"
tar -xf deploy_mixG.tar
echo "unpacked: $(pwd)/5999"
