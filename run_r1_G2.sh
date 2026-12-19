#!/bin/bash
# Revision round 1, group G2: semi-synthetic change of the recording conditions AFTER the healthy reference segment.
# Level-2 caches are rebuilt from the level-1 counts with a physically defined perturbation applied to every window that
# starts at 3 s or later (the 12 reference windows of the submitted implementation stay as recorded). REF-EvSet is trained
# on the unperturbed cache (submitted implementation, EVSET_PROTOCOL=v1) and the same models are evaluated on every
# perturbed cache. One GPU job at a time.
cd "$(dirname "$0")"; PY="${PY:-python}"
export EVSET_PROTOCOL=v1
build() { sub=$1; name=$2; shift 2; [ -f cache/g2_${sub}_$name/.done ] && return; echo "### build g2_${sub}_$name $(date +%T)"
  $PY scripts/build_l2.py --subset $sub --win 1.0 --hop 0.25 --name g2_${sub}_$name "$@" > cache/g2_${sub}_${name}_build.log 2>&1
  grep -q "^DONE" cache/g2_${sub}_${name}_build.log && touch cache/g2_${sub}_$name/.done || { echo "BUILD FAILED g2_${sub}_$name"; tail -n 3 cache/g2_${sub}_${name}_build.log; }; }
RL="ctrl thin90 thin70 thin50 thinpos70 noise20 noise100 noise300 flick30 flick60 shift1x shift1y shift2x"
PL="ctrl thin70 thin50 thinpos70 noise100 noise300 flick60 shift1x shift2x"
flags() { case $1 in
  ctrl) echo "";; thin90) echo "--thin_pos 0.9 --thin_neg 0.9";; thin70) echo "--thin_pos 0.7 --thin_neg 0.7";; thin50) echo "--thin_pos 0.5 --thin_neg 0.5";;
  thinpos70) echo "--thin_pos 0.7";; noise20) echo "--noise_hz 20";; noise100) echo "--noise_hz 100";; noise300) echo "--noise_hz 300";;
  flick30) echo "--flicker 0.3";; flick60) echo "--flicker 0.6";; shift1x) echo "--shift_patches 1,0";; shift1y) echo "--shift_patches 0,1";; shift2x) echo "--shift_patches 2,0";; esac; }
for n in $RL; do build rotor $n $(flags $n); done
RE=$(for n in $RL; do printf "g2_rotor_%s," $n; done); RE=${RE%,}
ev() { tag=$1; shift; [ -d outputs/evset/$tag ] && return; echo "### $tag $(date +%T)"; $PY scripts/train_evset.py --tag $tag "$@" 2>&1 | grep --line-buffered -E "^\[|^==|^protocol|Traceback|Error|rror:"; }
for s in 0 1 2; do for k in lovo cs lodo; do
  ev g2v1_${k}_s$s --l2 rotor_l2_w1 --win 1.0 --epochs 30 --mixup 0.4 --no-rcn --kind $k --seed $s --eval_l2 $RE
done; done
echo "ROTOR_DONE $(date +%T)"
for n in $PL; do build pump $n $(flags $n); done
PE=$(for n in $PL; do printf "g2_pump_%s," $n; done); PE=${PE%,}
for s in 0 1 2; do for k in pump_lodo pump_cs; do
  ev g2v1_${k}_s$s --subset pump --l2 pump_l2_w1 --win 1.0 --epochs 20 --mixup 0.4 --no-rcn --kind $k --seed $s --eval_l2 $PE
done; done
echo ALLDONE_G2
