#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
app=${FROZEN_PPO_APP:-/app}
install -m 0644 "$here/worker.py" "$app/local_ppo/worker.py"
cat > "$app/NOTES.md" <<'MD'
The rollout carries immutable support and behavior scores alongside each response.
PPO scores teacher-forced logits only against that position's saved support and
temperature, then applies the existing objective with the original denominator.
The disabled path keeps raw full-vocabulary trainer scoring.
MD
