set -euo pipefail
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
root=/home/jovyan/CS654-Track5-Runner/models/final
echo 'Runner branch:'; git branch --show-current
echo 'Watcher PID 234:'; ps -p 234 -o pid=,args=
echo 'Summary files in runner results:'
find results -maxdepth 1 -type f -name 'summary*.csv' -print
echo 'Checking final output paths:'
for name in episodes shield_events summary; do
  path="bishal_autorunner/status/track5_3m_0439697_final_v1_${name}.csv"
  if test -e "$path"; then echo "EXISTS $path"; else echo "AVAILABLE $path"; fi
done
printf '%s  %s\n' 190e993bdae69c288b6ca5a005607562fb1cc0fb8c86b3d3a62295686d82818e "$root/dqn_3m/dqn_seed0.zip" | sha256sum -c -
printf '%s  %s\n' 95ea832b40e5719984ca7400ce93e36f26c659dca366d482d4151158542a2607 "$root/laya-highway/model.safetensors" | sha256sum -c -
df -h "$root" "${TMPDIR:-/tmp}"
python - <<'PY'
import hashlib
import importlib.metadata
from pathlib import Path
import torch
from huggingface_hub import scan_cache_dir
for pkg in ('torch','stable-baselines3','gymnasium','highway-env','laya','huggingface-hub'):
    try: print('VERSION',pkg,importlib.metadata.version(pkg),flush=True)
    except importlib.metadata.PackageNotFoundError: print('VERSION',pkg,'unavailable',flush=True)
print('CUDA available:',torch.cuda.is_available(),flush=True)
if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
free,total=torch.cuda.mem_get_info(0)
print('CUDA device:',torch.cuda.get_device_name(0),'free_bytes:',free,'total_bytes:',total,flush=True)
repos=[r for r in scan_cache_dir().repos if r.repo_id == 'convaiinnovations/laya' and r.repo_type == 'model']
if len(repos) != 1: raise RuntimeError('Zero-shot cache repository unavailable')
snapshots=[s for s in repos[0].revisions if 'main' in s.refs]
if len(snapshots) != 1: raise RuntimeError('Zero-shot main cache revision unavailable or ambiguous')
path=Path(snapshots[0].snapshot_path).resolve()
if path.parent.name != 'snapshots' or len(path.name) != 40: raise RuntimeError('Invalid cached snapshot revision')
print('Zero-shot cache revision:',path.name,flush=True)
files=sorted(p for p in path.rglob('*') if p.is_file())
if not files: raise RuntimeError('Zero-shot snapshot empty')
for p in files:
    with p.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
    print('ZERO-SHOT SHA256',p.relative_to(path),h,flush=True)
PY
