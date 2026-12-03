#!/usr/bin/env bash
# Set up this project on a remote machine (e.g. a GPU pod on NRP). Safe to re-run.
#
# Not needed on your own laptop: there, `uv sync --frozen` in the cloned repo is
# the whole setup (see the README).
#
# Run on the machine:
#     curl -LsSf https://raw.githubusercontent.com/achinnam09/dsc180-quantization/ac/week8/scripts/setup.sh | bash
#   or, if the repo is already cloned:
#     bash <repo>/scripts/setup.sh [branch]
#
# Options (environment variables):
#     PERSIST=<dir>   where the repo, uv, Python and the Hugging Face cache go
#                     (default: $HOME). Pick storage that survives a pod restart.
#
# What it does:
#   1. Writes $PERSIST/.kivi_env with PATH/HF_HOME/uv settings and sources it
#      from ~/.bashrc, so the ~4 GB model and LongBench data are cached in
#      $PERSIST. In a new shell: `source $PERSIST/.kivi_env`.
#   2. Clones the repo (or fetches) and checks out the branch (default ac/week8).
#   3. Installs uv if missing, runs `uv sync --frozen` (exact versions from uv.lock).
#   4. Checks for a CUDA GPU and bf16 support. Without a GPU it only warns:
#      everything still runs on CPU/MPS, just slowly.

set -euo pipefail

BRANCH="${1:-ac/week8}"
REPO_URL="https://github.com/achinnam09/dsc180-quantization.git"

die() { echo "ERROR: $*" >&2; exit 1; }
step() { echo; echo "=== [$(date '+%H:%M:%S')] $* ==="; }

PERSIST="${PERSIST:-$HOME}"
mkdir -p "$PERSIST"
REPO_DIR="$PERSIST/dsc180-quantization"
ENV_FILE="$PERSIST/.kivi_env"

step "Persistent directory: $PERSIST"
df -h "$PERSIST" | tail -1 || true

step "Environment file $ENV_FILE"
cat > "$ENV_FILE" <<EOF
# Written by scripts/setup.sh
export PERSIST="$PERSIST"
export PATH="$PERSIST/.local/bin:\$PATH"
export HF_HOME="$PERSIST/hf_cache"
export UV_CACHE_DIR="$PERSIST/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PERSIST/.local/share/uv/python"
EOF
# shellcheck disable=SC1090
source "$ENV_FILE"
grep -qsF "source $ENV_FILE" "$HOME/.bashrc" || echo "source $ENV_FILE" >> "$HOME/.bashrc"
cat "$ENV_FILE"

step "Repository ($BRANCH)"
command -v git >/dev/null || die "git not found"
if [ -d "$REPO_DIR/.git" ]; then
    cd "$REPO_DIR"
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
        die "$REPO_DIR has uncommitted changes to tracked files; commit/stash them, then re-run"
    fi
    git fetch origin
    git checkout "$BRANCH"
    git pull --ff-only origin "$BRANCH" || die "could not fast-forward $BRANCH; resolve manually in $REPO_DIR"
else
    git clone --branch "$BRANCH" "$REPO_URL" "$REPO_DIR" || die "clone failed (does branch $BRANCH exist on GitHub?)"
    cd "$REPO_DIR"
fi
git log --oneline -1

step "uv"
if ! command -v uv >/dev/null; then
    command -v curl >/dev/null || die "curl not found; cannot install uv"
    curl -LsSf https://astral.sh/uv/install.sh \
        | env UV_INSTALL_DIR="$PERSIST/.local/bin" UV_NO_MODIFY_PATH=1 sh \
        || die "uv install failed"
fi
uv --version

step "uv sync (first time downloads Python 3.13 + torch: several GB, a few minutes)"
uv sync --frozen || die "uv sync failed"
uv cache prune --ci >/dev/null 2>&1 || true  # drop build leftovers to save disk quota
du -sh .venv "$UV_CACHE_DIR" 2>/dev/null || true

step "GPU check"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi
uv run python - <<'EOF'
import torch
print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
if not torch.cuda.is_available():
    print("WARNING: no CUDA GPU found. Everything still runs on CPU/MPS, but the full "
          "LongBench subset will be very slow; use a small N (see the README).")
else:
    name = torch.cuda.get_device_name(0)
    print("GPU:", name, "| bf16 supported:", torch.cuda.is_bf16_supported())
    if not torch.cuda.is_bf16_supported():
        print("WARNING: this GPU has no native bf16 (pre-Ampere). The model loads in bf16, "
              "so it will run slowly. Prefer an Ampere or newer GPU (e.g. A10, A100, L40).")
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    print("bf16 matmul OK:", (x @ x).shape)
EOF

step "Done"
echo "Repo: $REPO_DIR"
echo "In each new shell:  source $ENV_FILE && cd $REPO_DIR"
echo "Then start the GPU run:"
echo "  mkdir -p logs && nohup bash scripts/run_kivi_tests.sh > logs/kivi_tests_\$(date +%m%d_%H%M).log 2>&1 &"
