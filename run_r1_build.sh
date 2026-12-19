#!/bin/bash
# revision round 1: level-2 caches with the causal shaft-frequency estimate (no data of later windows is used)
cd "$(dirname "$0")"; PY="${PY:-python}"
$PY scripts/build_l2.py --subset rotor --win 1.0 --hop 0.25 --name rotor_l2_w1c --fr_mode causal > cache/rotor_l2_w1c_build.log 2>&1
$PY scripts/build_l2.py --subset pump  --win 1.0 --hop 0.25 --name pump_l2_w1c  --fr_mode causal > cache/pump_l2_w1c_build.log 2>&1
