#!/bin/bash
# Revision round 1, part 2: the strict protocol (EVSET_PROTOCOL=v2: 9 reference windows inside the first 3 s, source
# evaluation windows only, cross-domain mixup, causal shaft frequency) for REF-EvSet and the +ref baselines, with the
# other-session reference control; then reference at the END of the recording (A4) and the token-validity diagnostic.
cd "$(dirname "$0")"; PY="${PY:-python}"
until grep -q "^ALLDONE_A" outputs/r1_A.log 2>/dev/null; do sleep 30; done
export EVSET_PROTOCOL=v2
ev() { tag=$1; shift; [ -d outputs/evset/$tag ] && return; echo "### $tag $(date +%T)"; $PY scripts/train_evset.py --tag $tag "$@" 2>&1 | grep --line-buffered -E "^\[|^==|^protocol|Traceback|Error"; }
bl() { tag=$1; shift; [ -d outputs/baselines/$tag ] && return; echo "### $tag $(date +%T)"; $PY scripts/train_sota.py --tag $tag "$@" 2>&1 | grep --line-buffered -E "^\[|^==|swap-ref|Traceback|Error"; }
PUMP="--subset pump --l2 pump_l2_w1c --win 1.0 --epochs 20 --mixup 0.4 --no-rcn --swap_ref setting"
ROT="--l2 rotor_l2_w1c --win 1.0 --epochs 30 --mixup 0.4 --no-rcn --swap_ref speed"
for s in 0 1 2; do
  for k in lovo cs lodo; do ev r1v2_${k}_s$s $ROT --kind $k --seed $s; done
  for k in pump_hoset pump_cs pump_lodo pump_lovo; do ev r1v2_${k}_s$s $PUMP --kind $k --seed $s; done
  for k in lovo cs lodo; do
    bl r1v2_snn_ref_${k}_s$s  --method snn  --norm ref --kind $k --seed $s --swap_ref speed --snn_readout mem --snn_thr 0.5 --lr 3e-4
    bl r1v2_evit_ref_${k}_s$s --method evit --norm ref --kind $k --seed $s --swap_ref speed
    bl r1v2_cnn_ref_${k}_s$s  --method cnn  --norm ref --kind $k --seed $s --swap_ref speed
  done
  for k in pump_hoset pump_lodo; do
    bl r1v2_cnn_ref_${k}_s$s  --subset pump --method cnn  --norm ref --kind $k --seed $s --swap_ref setting
    bl r1v2_snn_ref_${k}_s$s  --subset pump --method snn  --norm ref --kind $k --seed $s --swap_ref setting --snn_readout mem --snn_thr 0.5 --lr 3e-4
    bl r1v2_evit_ref_${k}_s$s --subset pump --method evit --norm ref --kind $k --seed $s --swap_ref setting
  done
done
# A4: reference = last 3 s of the recording, evaluation windows before it (is the first-3-s adjacency needed?)
export EVSET_REF_POS=end
for s in 0 1 2; do for k in lovo cs lodo; do
  ev r1v2end_${k}_s$s --l2 rotor_l2_w1c --win 1.0 --epochs 30 --mixup 0.4 --no-rcn --kind $k --seed $s
done; done
export EVSET_REF_POS=start
# P3 diagnostic: tokens below a minimum event count are removed from the set
for s in 0 1 2; do for m in 1 20; do
  ev r1v2_mask${m}_lodo_s$s --l2 rotor_l2_w1c --win 1.0 --epochs 30 --mixup 0.4 --no-rcn --kind lodo --seed $s --min_events $m
done; done
echo ALLDONE_B
