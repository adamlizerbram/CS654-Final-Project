set -euo pipefail
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
echo 'Read-only checkpoint search: names dqn_seed1.zip and dqn_seed2.zip, home depth <= 7'
find /home/jovyan -maxdepth 7 -type f \( -name dqn_seed1.zip -o -name dqn_seed2.zip \) -print 2>/dev/null || true
echo 'PyTorch and zero-shot cache preflight (no inference, offline)'
python - <<'TRACK5_PREFLIGHT'
import gc
import torch
import laya

print('torch version:', torch.__version__, flush=True)
print('CUDA available:', torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        print(f'CUDA device {i}: {torch.cuda.get_device_name(i)}; free={free}; total={total}', flush=True)
    sample = torch.zeros(1, device='cuda:0')
    print('CUDA tensor allocation: PASS', flush=True)
    del sample
try:
    agent = laya.load('convaiinnovations/laya')
    print('Zero-shot Laya offline load: PASS', flush=True)
    del agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
except Exception as exc:
    print(f'Zero-shot Laya offline load: FAIL ({type(exc).__name__}; details omitted)', flush=True)
TRACK5_PREFLIGHT
