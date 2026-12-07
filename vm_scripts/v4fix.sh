#!/bin/bash
# set up ~/v4w on our VM: copy of our IsaacLabTutorial (venv retargeted) + handoff repo; never touches ~/IsaacLabTutorial
W=/home/USER/v4w; mkdir -p $W && cd $W
[ -d IsaacLabTutorial ] || cp -a ~/IsaacLabTutorial .
rm -rf repo && mkdir repo && tar -xf ~/v4repo.tar -C repo
rm -rf bimanual && cp -a repo/sim/bimanual bimanual && cp repo/sim/wx_run.sh bimanual/
ln -sfn $W/repo so101; ln -sfn $W/repo/third_party/so101_carry carry
cp repo/sim/cb3_geo.env cb3_geo.env
[ -d assets_bg ] || cp -a ~/wx/../assets_bg . 2>/dev/null || echo "no assets_bg"
V=IsaacLabTutorial/.venv
sed -i "s#/home/USER/IsaacLabTutorial#$W/IsaacLabTutorial#g" $V/lib/python3.12/site-packages/*.pth
grep -rlI "/home/USER/IsaacLabTutorial" $V/bin | xargs -r sed -i "s#/home/USER/IsaacLabTutorial#$W/IsaacLabTutorial#g"
grep -rlI "/home/USER/IsaacLabTutorial" $V/bin $V/lib/python3.12/site-packages/*.pth
cat $V/lib/python3.12/site-packages/isaaclab_tutorial.pth
find IsaacLabTutorial/logs -name 'model_*.pt' -path "*bitidy_cup_basket/*dummy*" | tail -1
du -sh $W/IsaacLabTutorial; df -h / | tail -1
