set -euo pipefail
root=/home/jovyan/CS654-Track5-Runner/models
echo 'Checking possible 3M checkpoint files (read-only)'
find "$root" -type f -path '*/dqn_3m/dqn_seed0.zip' -print
target="$root/final/dqn_3m/dqn_seed0.zip"
if test -f "$target"; then
  stat -c '%n %s bytes' "$target"
  sha256sum "$target"
else
  echo "Expected path not present: $target"
fi
if test -f "$root/final/laya-highway/model.safetensors"; then
  sha256sum "$root/final/laya-highway/model.safetensors"
else
  echo 'Fine-tuned Laya weights missing'
fi
df -h "$root" "${TMPDIR:-/tmp}"
python -c 'import torch; print("CUDA available:", torch.cuda.is_available()); print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'
