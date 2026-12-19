#!/bin/bash
# attribution of the v1 -> v2 change on Rotor CS + LOVO (seed 0 and 1), one factor at a time
cd "$(dirname "$0")"; PY="${PY:-python}"
C="--l2 rotor_l2_w1c --win 1.0 --epochs 30 --mixup 0.4 --no-rcn"
run() { tag=$1; shift; echo "### $tag $(date +%T)"; "$@" 2>&1 | grep -E "^\[|^==|^protocol|Traceback|Error"; }
for s in 0 1; do for k in cs lovo; do
  run abl_v1_${k}_s$s        env EVSET_PROTOCOL=v1 $PY scripts/train_evset.py $C --kind $k --seed $s --tag abl_v1_${k}_s$s
  run abl_p2all_${k}_s$s     env EVSET_TRAIN_WINDOWS=all $PY scripts/train_evset.py $C --kind $k --seed $s --tag abl_p2all_${k}_s$s --min_events 0 --ref_avg log --mix_pair any
  run abl_p2_${k}_s$s        $PY scripts/train_evset.py $C --kind $k --seed $s --tag abl_p2_${k}_s$s --min_events 0 --ref_avg log --mix_pair any
  run abl_p2mask_${k}_s$s    $PY scripts/train_evset.py $C --kind $k --seed $s --tag abl_p2mask_${k}_s$s --min_events 20 --ref_avg log --mix_pair any
  run abl_p2lin_${k}_s$s     $PY scripts/train_evset.py $C --kind $k --seed $s --tag abl_p2lin_${k}_s$s --min_events 0 --ref_avg lin --mix_pair any
  run abl_p2cross_${k}_s$s   $PY scripts/train_evset.py $C --kind $k --seed $s --tag abl_p2cross_${k}_s$s --min_events 0 --ref_avg log --mix_pair cross
  run abl_v2_${k}_s$s        $PY scripts/train_evset.py $C --kind $k --seed $s --tag abl_v2_${k}_s$s
done; done
echo ALLDONE
