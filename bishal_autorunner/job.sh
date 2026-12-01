set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1
python - <<'PY'
import hashlib
import os
import tempfile
from pathlib import Path
from huggingface_hub import hf_hub_download

root = Path('/home/jovyan/CS654-Track5-Runner/models/final/dqn_3m')
sha = '190e993bdae69c288b6ca5a005607562fb1cc0fb8c86b3d3a62295686d82818e'
dest = root / 'dqn_seed0.zip'
def verify(path):
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != sha:
        raise ValueError('Checkpoint SHA-256 mismatch')
root.mkdir(parents=True, exist_ok=True)
if dest.exists():
    verify(dest)
    print('Existing checkpoint verified and preserved:', dest, dest.stat().st_size)
else:
    with tempfile.TemporaryDirectory(prefix='.track5-download-', dir=root) as tmp:
        path = Path(hf_hub_download(repo_id='adamlizerbram/cs654-final-project',
                    filename='dqn_3m/dqn_seed0.zip',
                    revision='8161faadff398ab3f2ff458560451bdc132e69b3', local_dir=tmp))
        verify(path)
        try:
            os.link(path, dest)
        except FileExistsError:
            verify(dest)
        print('Checkpoint verified:', dest, dest.stat().st_size)
PY
