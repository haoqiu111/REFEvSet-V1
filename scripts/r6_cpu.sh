#!/bin/sh
# second audit (2026-12-15): CPU recomputations, sequential
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
export PYTHONIOENCODING=utf-8
R2FIX_TAG=r1v2 $PY scripts/r2_review_fixes.py > outputs/r6_cpu_c5.log 2>&1
EVSET_PROTOCOL=v1 $PY scripts/r4_a6_harm.py > outputs/r6_cpu_harm_v1.log 2>&1
EVSET_PROTOCOL=v2 $PY scripts/r4_a6_harm.py > outputs/r6_cpu_harm_v2.log 2>&1
for P in v1 v2; do
  EVSET_PROTOCOL=$P $PY scripts/r5_linear.py --subset pump --kinds pump_hoset --suffix _hoset > outputs/r6_cpu_lin_$P.log 2>&1
  EVSET_PROTOCOL=$P $PY scripts/r6_harm_lr.py pump > outputs/r6_cpu_hlr_pump_$P.log 2>&1
  EVSET_PROTOCOL=$P $PY scripts/r6_harm_lr.py rotor > outputs/r6_cpu_hlr_rotor_$P.log 2>&1
done
echo CPU_DONE
