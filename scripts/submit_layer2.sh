#!/bin/bash
# Layer 2 · Selection robot runs: both versions on all 16 tasks, 50 attempts each, gate off.
# Each version is split into 4 jobs of 4 tasks (long and short tasks mixed) so they run in parallel.
#   bash scripts/submit_layer2.sh            # both versions, floor 0.5, window +-4
#   FLOOR=1.0 bash scripts/submit_layer2.sh  # another floor
# Results: runs/l2a_<group>/ and runs/l2b_<group>/. Compare with the even-spacing runs (baseline,
# pixel gate, codec gate) attempt by attempt.
set -e
cd /scratch/users/ntu/$USER/robomme_policy_learning
FLOOR=${FLOOR:-0.5}
WINDOW=${WINDOW:-4}
GROUPS_=(
  "g1:VideoPlaceOrder+PickXtimes+ButtonUnmask+StopCube"
  "g2:VideoPlaceButton+SwingXtimes+VideoUnmask+PatternLock"
  "g3:VideoRepick+BinFill+ButtonUnmaskSwap+RouteStick"
  "g4:MoveCube+InsertPeg+PickHighlight+VideoUnmaskSwap"
)
for rule in l2a l2b; do
  for g in "${GROUPS_[@]}"; do
    name=${g%%:*}; tasks=${g#*:}
    d=runs/${rule}_${name}
    mkdir -p $d
    echo "$d $(qsub -N ${rule}-${name} -l walltime=10:00:00 \
      -v MEMORY=$rule,L2_FLOOR=$FLOOR,L2_WINDOW=$WINDOW,TASKS=$tasks,SAVE_DIR=$d \
      -o $d/job.log scripts/eval_fsm.pbs)"
  done
done
