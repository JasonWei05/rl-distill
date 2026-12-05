#!/usr/bin/env bash
set -euo pipefail
# One training rollout at the full context/batch settings; 16 complete validation
# groups, selected in file order, keep this a bounded layout check. The 36 study runs use the main entrypoint.
exec bash rl-distill-scripts/scale_train/run_gemma4_pt_deepscaler_4of4strict_rl.sh \
  data.val_max_samples=256 data.shuffle=False "$@"
