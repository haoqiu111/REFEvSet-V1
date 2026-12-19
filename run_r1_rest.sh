#!/bin/bash
# Revision round 1, remaining experiments, one GPU job at a time, in this order (waits for run_r1_G2.sh to finish first):
#   P4   100-Hz notch (order bins within 2.5 Hz of a multiple of 100 Hz neutralised), Rotor + Pump, with reference swap
#   G2b  lower background-noise levels (the 20 Hz/patch level of G2 already saturates) + validity-mask remedy probe
#   G3   Pump: measured healthy-session difference fields injected into the test windows (REF-EvSet)
#   G2/G3 for the reference-subtracted baselines (same perturbations on the dense count images)
#   B2 + B3  equal budget and nested selection (scripts/r1_b3_driver.py)
# Submitted implementation throughout (EVSET_PROTOCOL=v1). Log: outputs/r1_rest.log
cd "$(dirname "$0")"; PY="${PY:-python}"
export EVSET_PROTOCOL=v1
until grep -q "ALLDONE_G2" outputs/r1_G2.log; do sleep 60; done
echo "START_REST $(date +%T)"
build() { sub=$1; name=$2; shift 2; [ -f cache/g2_${sub}_$name/.done ] && return; echo "### build g2_${sub}_$name $(date +%T)"
  $PY scripts/build_l2.py --subset $sub --win 1.0 --hop 0.25 --name g2_${sub}_$name "$@" > cache/g2_${sub}_${name}_build.log 2>&1
  grep -q "^DONE" cache/g2_${sub}_${name}_build.log && touch cache/g2_${sub}_$name/.done || { echo "BUILD FAILED g2_${sub}_$name"; tail -n 3 cache/g2_${sub}_${name}_build.log; }; }
ev() { tag=$1; shift; [ -f outputs/evset/$tag/.done ] && return; echo "### $tag $(date +%T)"; $PY scripts/train_evset.py --tag $tag "$@" 2>&1 | grep --line-buffered -E "^\[|^==|^protocol|g3 |Traceback|Error|rror:"; [ ${PIPESTATUS[0]} -eq 0 ] && touch outputs/evset/$tag/.done; }
bl() { tag=$1; shift; [ -f outputs/baselines/$tag/.done ] && return; echo "### $tag $(date +%T)"; $PY scripts/train_sota.py --tag $tag "$@" 2>&1 | grep --line-buffered -E "^\[|^==|swap-ref|g2 |g3 |Traceback|Error|rror:"; [ ${PIPESTATUS[0]} -eq 0 ] && touch outputs/baselines/$tag/.done; }
ROT="--l2 rotor_l2_w1 --win 1.0 --epochs 30 --mixup 0.4 --no-rcn"
PUMP="--subset pump --l2 pump_l2_w1 --win 1.0 --epochs 20 --mixup 0.4 --no-rcn"

# ---- P4 Rotor
for s in 0 1 2; do for k in lovo cs lodo; do ev p4v1_${k}_s$s $ROT --kind $k --seed $s --swap_ref speed --notch_hz 100; done; done
echo "P4_ROTOR_DONE $(date +%T)"

# ---- G2b Rotor: lower noise levels; the same with the validity mask (tokens below 20 events removed from the set)
build rotor noise0p2 --noise_hz 0.2; build rotor noise1 --noise_hz 1; build rotor noise5 --noise_hz 5
RE="g2_rotor_ctrl,g2_rotor_noise0p2,g2_rotor_noise1,g2_rotor_noise5"
RM="g2_rotor_ctrl,g2_rotor_noise0p2,g2_rotor_noise1,g2_rotor_noise5,g2_rotor_noise20,g2_rotor_noise100,g2_rotor_thin70,g2_rotor_thin50,g2_rotor_shift1x"
for s in 0 1 2; do for k in lovo cs lodo; do
  ev g2bv1_${k}_s$s $ROT --kind $k --seed $s --eval_l2 $RE
  ev g2bm20_${k}_s$s $ROT --kind $k --seed $s --min_events 20 --eval_l2 $RM
done; done
echo "G2B_ROTOR_DONE $(date +%T)"

# ---- G2 / G3 for the baselines (Rotor: G2 only)
G2R="ctrl,thin90,thin70,thin50,thinpos70,noise0p2,noise1,noise5,noise20,noise100,noise300,flick30,flick60,shift1x,shift1y,shift2x"
G2P="ctrl,thin70,thin50,thinpos70,noise1,noise5,noise20,noise100,noise300,flick60,shift1x,shift2x"
for s in 0 1 2; do for k in lovo cs lodo; do
  bl g2v1_snn_ref_${k}_s$s  --method snn  --norm ref --kind $k --seed $s --snn_readout mem --snn_thr 0.5 --lr 3e-4 --g2 $G2R
  bl g2v1_evit_ref_${k}_s$s --method evit --norm ref --kind $k --seed $s --g2 $G2R
  bl g2v1_cnn_ref_${k}_s$s  --method cnn  --norm ref --kind $k --seed $s --g2 $G2R
done; done
echo "G2_BASE_ROTOR_DONE $(date +%T)"

# ---- Pump: lower noise levels + G3 for REF-EvSet, G2 + G3 for the baselines
build pump noise1 --noise_hz 1; build pump noise5 --noise_hz 5; build pump noise20 --noise_hz 20
PE="g2_pump_ctrl,g2_pump_noise1,g2_pump_noise5,g2_pump_noise20"
for s in 0 1 2; do for k in pump_cs pump_hoset pump_lodo; do
  ev g3v1_${k}_s$s $PUMP --kind $k --seed $s --g3 --eval_l2 $PE
  bl g2v1_cnn_ref_${k}_s$s  --subset pump --method cnn  --norm ref --kind $k --seed $s --g2 $G2P --g3
  bl g2v1_snn_ref_${k}_s$s  --subset pump --method snn  --norm ref --kind $k --seed $s --snn_readout mem --snn_thr 0.5 --lr 3e-4 --g2 $G2P --g3
  bl g2v1_evit_ref_${k}_s$s --subset pump --method evit --norm ref --kind $k --seed $s --g2 $G2P --g3
done; done
echo "G3_PUMP_DONE $(date +%T)"

# ---- P4 Pump
for s in 0 1 2; do for k in pump_cs pump_hoset pump_lodo; do ev p4v1_${k}_s$s $PUMP --kind $k --seed $s --swap_ref setting --notch_hz 100; done; done
echo "P4_PUMP_DONE $(date +%T)"

# ---- B2 + B3
$PY scripts/r1_b3_driver.py > /dev/null 2>&1
echo "ALLDONE_REST $(date +%T)"
