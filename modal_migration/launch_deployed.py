"""Start the deployed campaign without tying its lifetime to a local CLI call."""
import json
from datetime import datetime, timezone
from pathlib import Path

import modal_cli  # Register the Windows DNS fallback and isolated SDK.
import modal

function = modal.Function.from_name('cuhkx-motionbert-vrex-mlp64', 'train')
stats = function.get_current_stats()
if stats.backlog or stats.num_running_inputs:
    raise SystemExit('A queued or running training call already exists; no duplicate launched.')
call = function.spawn()
record = dict(app_name='cuhkx-motionbert-vrex-mlp64', call_id=call.object_id,
              volume='cuhkx-motionbert-vrex', gpu='L40S', campaign='single-answer-mlp64-v1',
              remote_output='/campaigns/single-answer-mlp64-v1/experiment',
              started_at=datetime.now(timezone.utc).isoformat(), fresh_initialization=True)
destination = Path('D:/cuhkx-experiments/joint_set_motionbert_vrex/modal-mlp64-launcher.json')
destination.write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
