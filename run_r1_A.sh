#!/bin/bash
# Revision round 1, group A (session / batch confound controls). One GPU job at a time.
# Part 1 uses the implementation of the first submission (EVSET_PROTOCOL=v1, original caches): the reviewers' question is
# about the submitted numbers, so the submitted models are the ones re-evaluated with an other-session reference.
cd "$(dirname "$0")"; PY="${PY:-python}"
until grep -q "^ALLDONE" outputs/r1_ablate.log 2>/dev/null; do sleep 30; done
export EVSET_PROTOCOL=v1
ev() { tag=$1; shift; [ -d outputs/evset/$tag ] && return; echo "### $tag $(date +%T)"; $PY scripts/train_evset.py --tag $tag "$@" 2>&1 | grep --line-buffered -E "^\[|^==|^protocol|Traceback|Error"; }
bl() { tag=$1; shift; [ -d outputs/baselines/$tag ] && return; echo "### $tag $(date +%T)"; $PY scripts/train_sota.py --tag $tag "$@" 2>&1 | grep --line-buffered -E "^\[|^==|swap-ref|Traceback|Error"; }
PUMP="--subset pump --l2 pump_l2_w1 --win 1.0 --epochs 20 --mixup 0.4 --no-rcn --swap_ref setting"
ROT="--l2 rotor_l2_w1 --win 1.0 --epochs 30 --mixup 0.4 --no-rcn --swap_ref speed"
for s in 0 1 2; do
  # A7 hold-out-setting (train on one operating setting, test on the other) and A1 reference swap, REF-EvSet
  for k in pump_hoset pump_cs pump_lodo; do ev r1v1_${k}_s$s $PUMP --kind $k --seed $s; done
  # the same control for the dense baselines with healthy-reference subtraction
  for k in pump_hoset pump_lodo; do
    bl r1v1_cnn_ref_${k}_s$s  --subset pump --method cnn  --norm ref --kind $k --seed $s --swap_ref setting
    bl r1v1_snn_ref_${k}_s$s  --subset pump --method snn  --norm ref --kind $k --seed $s --swap_ref setting --snn_readout mem --snn_thr 0.5 --lr 3e-4
    bl r1v1_evit_ref_${k}_s$s --subset pump --method evit --norm ref --kind $k --seed $s --swap_ref setting
  done
  # A3 Rotor: reference from the healthy recording of the other speed (same viewpoint)
  for k in lovo lodo; do ev r1v1_${k}_s$s $ROT --kind $k --seed $s; done
  for k in lovo lodo; do
    bl r1v1_snn_ref_${k}_s$s  --method snn  --norm ref --kind $k --seed $s --swap_ref speed --snn_readout mem --snn_thr 0.5 --lr 3e-4
    bl r1v1_evit_ref_${k}_s$s --method evit --norm ref --kind $k --seed $s --swap_ref speed
  done
done
echo ALLDONE_A
