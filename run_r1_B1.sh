#!/bin/bash
# Revision round 1, group B1: seeds 0-9 for REF-EvSet and the three reference-subtracted baselines on every protocol of
# Tables 3 and 4 plus the hold-out-setting protocol, with the other-session reference control. One GPU job at a time.
# Implementation of the first submission (EVSET_PROTOCOL=v1, original caches): the main tables keep the submitted numbers
# (author decision of 2026-12-11). Runs that already exist (seeds 0-2 of group A) are skipped.
cd "$(dirname "$0")"; PY="${PY:-python}"
export EVSET_PROTOCOL=v1
ev() { tag=$1; shift; [ -d outputs/evset/$tag ] && return; echo "### $tag $(date +%T)"; $PY scripts/train_evset.py --tag $tag "$@" 2>&1 | grep --line-buffered -E "^\[|^==|^protocol|Traceback|Error"; }
bl() { tag=$1; shift; [ -d outputs/baselines/$tag ] && return; echo "### $tag $(date +%T)"; $PY scripts/train_sota.py --tag $tag "$@" 2>&1 | grep --line-buffered -E "^\[|^==|swap-ref|Traceback|Error"; }
PUMP="--subset pump --l2 pump_l2_w1 --win 1.0 --epochs 20 --mixup 0.4 --no-rcn --swap_ref setting"
ROT="--l2 rotor_l2_w1 --win 1.0 --epochs 30 --mixup 0.4 --no-rcn --swap_ref speed"
for s in 0 1 2 3 4 5 6 7 8 9; do
  for k in lovo cs lodo; do
    ev r1v1_${k}_s$s $ROT --kind $k --seed $s
    bl r1v1_snn_ref_${k}_s$s  --method snn  --norm ref --kind $k --seed $s --swap_ref speed --snn_readout mem --snn_thr 0.5 --lr 3e-4
    bl r1v1_evit_ref_${k}_s$s --method evit --norm ref --kind $k --seed $s --swap_ref speed
    bl r1v1_cnn_ref_${k}_s$s  --method cnn  --norm ref --kind $k --seed $s --swap_ref speed
  done
  for k in pump_lodo pump_cs pump_lovo pump_hoset; do
    ev r1v1_${k}_s$s $PUMP --kind $k --seed $s
    bl r1v1_cnn_ref_${k}_s$s  --subset pump --method cnn  --norm ref --kind $k --seed $s --swap_ref setting
    bl r1v1_snn_ref_${k}_s$s  --subset pump --method snn  --norm ref --kind $k --seed $s --swap_ref setting --snn_readout mem --snn_thr 0.5 --lr 3e-4
    bl r1v1_evit_ref_${k}_s$s --subset pump --method evit --norm ref --kind $k --seed $s --swap_ref setting
  done
  echo "SEED_DONE $s $(date +%T)"
done
echo ALLDONE_B1
