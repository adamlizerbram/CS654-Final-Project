set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1
python - <<'TRACK5_DOWNLOAD'
import hashlib
import os
import tempfile
from pathlib import Path
from huggingface_hub import hf_hub_download

root = Path('/home/jovyan/CS654-Track5-Runner/models/final')
revision = '59bb874f066003a7602f8c85e8b0e82b2af8027d'
expected = {
    'dqn_seed1.zip': '637dfb29875d50bfcf9859683c1816bcd7ebe653ef80b9e6c68519286adcd693',
    'dqn_seed2.zip': '1697b73070ee45093fc197f3663163b69d7279ee19598c3b6fca4ca3df3c741b',
}

def verify(path, sha):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != sha:
        raise ValueError(f'Checkpoint SHA-256 mismatch: {path.name}')

if not root.is_dir():
    raise FileNotFoundError('Expected existing models/final directory is missing')
print(f'Download source: adamlizerbram/cs654-final-project revision={revision}', flush=True)
with tempfile.TemporaryDirectory(prefix='.track5-dqn-download-', dir=root) as tmp:
    for name, sha in expected.items():
        destination = root / name
        if destination.exists():
            verify(destination, sha)
            print(f'{name}: existing file verified, preserved', flush=True)
            continue
        downloaded = Path(hf_hub_download(repo_id='adamlizerbram/cs654-final-project',
                                          filename=name, revision=revision, local_dir=tmp))
        verify(downloaded, sha)
        try:
            os.link(downloaded, destination)
            print(f'{name}: installed and SHA-256 verified', flush=True)
        except FileExistsError:
            verify(destination, sha)
            print(f'{name}: concurrent existing file verified, preserved', flush=True)
print('PASS: both checkpoints available and verified', flush=True)
TRACK5_DOWNLOAD

stat -c "%n %s bytes" /home/jovyan/CS654-Track5-Runner/models/final/dqn_seed{0,1,2}.zip
sha256sum /home/jovyan/CS654-Track5-Runner/models/final/dqn_seed{0,1,2}.zip
