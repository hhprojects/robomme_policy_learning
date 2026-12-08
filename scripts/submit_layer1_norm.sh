#!/bin/bash
# Layer 1 · Gate, normalised codec signals (GATE=codecn): all 16 tasks, 50 attempts each, even memory.
# Split into 4 jobs of 4 tasks like submit_layer2.sh. Compare with the pixel and codec full runs.
#   bash scripts/submit_layer1_norm.sh
set -e
cd /scratch/users/ntu/$USER/robomme_policy_learning
THRESHOLD=${THRESHOLD:-1.26}
GROUPS_=(
  "g1:VideoPlaceOrder+PickXtimes+ButtonUnmask+StopCube"
  "g2:VideoPlaceButton+SwingXtimes+VideoUnmask+PatternLock"
  "g3:VideoRepick+BinFill+ButtonUnmaskSwap+RouteStick"
  "g4:MoveCube+InsertPeg+PickHighlight+VideoUnmaskSwap"
)
for g in "${GROUPS_[@]}"; do
  name=${g%%:*}; tasks=${g#*:}
  d=runs/l1norm_${name}
  mkdir -p $d
  echo "$d $(qsub -N l1norm-${name} -l walltime=10:00:00 \
    -v GATE=codecn,GATE_THRESHOLD=$THRESHOLD,TASKS=$tasks,SAVE_DIR=$d \
    -o $d/job.log scripts/eval_fsm.pbs)"
done
