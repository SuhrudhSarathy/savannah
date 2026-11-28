#!/usr/bin/env bash
# Brings up a fresh GPU server for savannah training, end to end:
#
#   system packages -> uv -> clone savannah + franka_sim -> Python deps ->
#   W&B / Hugging Face logins -> MuJoCo rendering check -> sanity checks ->
#   (optionally) start the experiments in a tmux session
#
# Standalone: copy this file and a .env (see infra/.env.example) into one
# directory on the server, then:
#
#   bash bootstrap.sh            # set everything up
#   bash bootstrap.sh --train    # ...and start configs/experiments.yaml in tmux
#
# Safe to re-run: existing checkouts are updated, logins refreshed.
#
# .env (KEY=value lines; required: HF_TOKEN, WANDB_API_KEY). Optional keys,
# with defaults:
#   WORKDIR=$HOME                where savannah/ and franka_sim/ are cloned
#   SAVANNAH_REPO / SAVANNAH_REF     https://github.com/SuhrudhSarathy/savannah.git / main
#   FRANKA_SIM_REPO / FRANKA_SIM_REF https://github.com/SuhrudhSarathy/franka_sim.git / main
#   EXPERIMENTS=configs/experiments.yaml
#   START_TRAINING=false         same as --train
#   SKIP_CHECKS=false            skip the GPU / sim-eval / dry-run checks
#   AUTO_DESTROY=false, VAST_INSTANCE_ID, VAST_API_KEY
#                                destroy the vast.ai instance after training
#                                (see infra/run_multi_train.sh)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DINOV3_MODEL="facebook/dinov3-vits16-pretrain-lvd1689m"

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
info() { printf '    %s\n' "$*"; }
warn() { printf '\033[1;33m    WARNING: %s\033[0m\n' "$*"; }
die() {
    printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2
    exit 1
}

usage() { sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; }

TRAIN_FLAG=false
for arg in "$@"; do
    case "$arg" in
        --train) TRAIN_FLAG=true ;;
        -h | --help)
            usage
            exit 0
            ;;
        *) die "Unknown argument: $arg (see --help)" ;;
    esac
done

# --------------------------------------------------------------------------
log "Loading .env"
# --------------------------------------------------------------------------
ENV_FILE="${ENV_FILE:-$SCRIPT_DIR/.env}"
[ -f "$ENV_FILE" ] || die "No .env at $ENV_FILE (put it next to this script, or set ENV_FILE=...)"
# Tolerate Windows line endings from copy-pasting.
CLEAN_ENV="$(mktemp)"
trap 'rm -f "$CLEAN_ENV"' EXIT
tr -d '\r' <"$ENV_FILE" >"$CLEAN_ENV"
set -a
# shellcheck disable=SC1090
source "$CLEAN_ENV"
set +a

[ -n "${HF_TOKEN:-}" ] || die "HF_TOKEN is missing from $ENV_FILE"
[ -n "${WANDB_API_KEY:-}" ] || die "WANDB_API_KEY is missing from $ENV_FILE"

WORKDIR="${WORKDIR:-$HOME}"
SAVANNAH_REPO="${SAVANNAH_REPO:-https://github.com/SuhrudhSarathy/savannah.git}"
SAVANNAH_REF="${SAVANNAH_REF:-main}"
FRANKA_SIM_REPO="${FRANKA_SIM_REPO:-https://github.com/SuhrudhSarathy/franka_sim.git}"
FRANKA_SIM_REF="${FRANKA_SIM_REF:-main}"
EXPERIMENTS="${EXPERIMENTS:-configs/experiments.yaml}"
START_TRAINING="${START_TRAINING:-false}"
SKIP_CHECKS="${SKIP_CHECKS:-false}"
[ "$TRAIN_FLAG" = true ] && START_TRAINING=true

SAVANNAH_DIR="$WORKDIR/savannah"
FRANKA_SIM_DIR="$WORKDIR/franka_sim"
info "Workdir: $WORKDIR"

if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; fi

# --------------------------------------------------------------------------
log "System packages"
# --------------------------------------------------------------------------
# git/curl: cloning + uv; ffmpeg: torchcodec (lerobot video decoding);
# tmux: training survives SSH disconnects; libegl1/libgl1: MuJoCo GPU
# rendering (MUJOCO_GL=egl); libosmesa6: its CPU fallback.
if command -v apt-get &>/dev/null; then
    export DEBIAN_FRONTEND=noninteractive
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq git curl ca-certificates ffmpeg tmux \
        libegl1 libgl1 libosmesa6 >/dev/null
    info "Installed git, curl, ffmpeg, tmux, EGL/OSMesa libraries"
elif [[ "$OSTYPE" == "darwin"* ]]; then
    command -v brew &>/dev/null || die "Install Homebrew (https://brew.sh) first"
    brew list ffmpeg &>/dev/null || brew install ffmpeg
    brew list tmux &>/dev/null || brew install tmux
else
    warn "No apt-get: install git, curl, ffmpeg (4-7), tmux and EGL/OSMesa yourself"
fi

# --------------------------------------------------------------------------
log "GPU"
# --------------------------------------------------------------------------
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader |
        sed 's/^/    /'
    DRIVER_MAJOR="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)"
    # torch's PyPI Linux wheels bundle CUDA 13, which needs driver >= 580.
    if [ "${DRIVER_MAJOR:-0}" -lt 580 ]; then
        warn "NVIDIA driver $DRIVER_MAJOR < 580: torch's CUDA 13 wheels won't see the GPU"
    fi
else
    warn "nvidia-smi not found: no NVIDIA GPU, training will run on CPU"
fi

# --------------------------------------------------------------------------
log "uv"
# --------------------------------------------------------------------------
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv &>/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
info "$(uv --version)"

# --------------------------------------------------------------------------
log "Repositories"
# --------------------------------------------------------------------------
clone_or_update() {
    local repo="$1" ref="$2" dir="$3"
    if [ -d "$dir/.git" ]; then
        info "Updating $dir ($ref)"
        git -C "$dir" fetch --quiet origin
        git -C "$dir" checkout --quiet "$ref"
        # A branch fast-forwards; a tag or commit is already where it should be.
        if git -C "$dir" symbolic-ref -q HEAD >/dev/null; then
            git -C "$dir" pull --quiet --ff-only origin "$ref" ||
                warn "$dir has local changes or diverged; left as is"
        fi
    else
        info "Cloning $repo ($ref) -> $dir"
        git clone --quiet "$repo" "$dir"
        git -C "$dir" checkout --quiet "$ref"
    fi
    info "$(basename "$dir") at $(git -C "$dir" log --oneline -1)"
}
mkdir -p "$WORKDIR"
clone_or_update "$SAVANNAH_REPO" "$SAVANNAH_REF" "$SAVANNAH_DIR"
clone_or_update "$FRANKA_SIM_REPO" "$FRANKA_SIM_REF" "$FRANKA_SIM_DIR"

cd "$SAVANNAH_DIR"

# --------------------------------------------------------------------------
log "Python dependencies"
# --------------------------------------------------------------------------
# uv fetches the pinned Python (3.12) itself. franka_sim isn't on PyPI and
# must be installed after `uv sync`, which would otherwise remove it.
uv sync --extra sim
uv pip install --quiet -e "$FRANKA_SIM_DIR"
uv run python -c "import savannah, franka_sim, mujoco; print('    savannah + franka_sim OK, mujoco', mujoco.__version__)"

# --------------------------------------------------------------------------
log "Logins"
# --------------------------------------------------------------------------
# `wandb login` stores any key without checking it, so verify it against the
# API: a bad key should fail here, not when training starts.
WANDB_USER="$(uv run python -c "import wandb; print(wandb.Api().viewer.username)" 2>/dev/null)" ||
    die "W&B rejected WANDB_API_KEY"
uv run wandb login --relogin "$WANDB_API_KEY" >/dev/null 2>&1 ||
    die "W&B login failed: check WANDB_API_KEY"
info "W&B: logged in as $WANDB_USER"

uv run hf auth login --token "$HF_TOKEN" >/dev/null 2>&1 ||
    die "Hugging Face login failed: check HF_TOKEN"
info "Hugging Face: logged in as $(uv run hf auth whoami 2>/dev/null | head -1)"

# The DINOv3 backbone is a gated model: the account must have accepted its
# license on the Hub, or DINO runs fail when they start.
if uv run python - "$DINOV3_MODEL" <<'EOF' >/dev/null 2>&1; then
import sys
from huggingface_hub import hf_hub_download

hf_hub_download(sys.argv[1], "config.json")
EOF
    info "Hugging Face: access to $DINOV3_MODEL OK"
else
    warn "No access to the gated $DINOV3_MODEL: request it at https://huggingface.co/$DINOV3_MODEL (needed by dit_cross_attn_with_dino*)"
fi

# --------------------------------------------------------------------------
log "MuJoCo rendering"
# --------------------------------------------------------------------------
# savannah picks MUJOCO_GL=egl on CUDA machines, but EGL fails in containers
# without NVIDIA graphics support (e.g. some vast.ai images). Find a backend
# that actually renders and pin it.
render_ok() {
    MUJOCO_GL="$1" uv run python - <<'EOF' >/dev/null 2>&1
import mujoco

model = mujoco.MjModel.from_xml_string(
    "<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>"
)
with mujoco.Renderer(model, 32, 32) as renderer:
    renderer.update_scene(mujoco.MjData(model))
    assert renderer.render().shape == (32, 32, 3)
EOF
}
MUJOCO_GL_CHOICE=""
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    for backend in egl osmesa; do
        if render_ok "$backend"; then
            MUJOCO_GL_CHOICE="$backend"
            break
        fi
    done
    [ -n "$MUJOCO_GL_CHOICE" ] || die "MuJoCo can't render with EGL or OSMesa; sim eval would fail"
    [ "$MUJOCO_GL_CHOICE" = egl ] || warn "EGL rendering unavailable; using OSMesa (CPU, slower sim eval)"
    export MUJOCO_GL="$MUJOCO_GL_CHOICE"
    # Pin it for later shells too (training launched by hand, eval scripts).
    sed -i '/^export MUJOCO_GL=/d' "$HOME/.bashrc" 2>/dev/null || true
    echo "export MUJOCO_GL=$MUJOCO_GL_CHOICE" >>"$HOME/.bashrc"
    info "MUJOCO_GL=$MUJOCO_GL_CHOICE (added to ~/.bashrc)"
else
    info "Not Linux: MuJoCo's default backend renders offscreen"
fi

# --------------------------------------------------------------------------
if [ "$SKIP_CHECKS" != true ]; then
    log "Sanity checks"
    uv run python -c "import torch; print('    torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
    info "franka_sim live rollouts (both action modes)..."
    uv run pytest -m sim tests/eval/test_sim_eval_franka_sim.py -q 2>&1 | tail -1 | sed 's/^/    /'
    info "Experiments in $EXPERIMENTS:"
    uv run python infra/multi_run.py "$EXPERIMENTS" --dry-run | sed 's/^/    /'
fi

# --------------------------------------------------------------------------
if [ "$START_TRAINING" = true ]; then
    log "Starting training"
    SESSION=savannah
    mkdir -p logs
    LOG_FILE="logs/train_$(date +%Y%m%d_%H%M%S).log"
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        die "tmux session '$SESSION' already exists: attach with 'tmux attach -t $SESSION', or kill it first"
    fi
    # Pass the env explicitly: an already-running tmux server wouldn't
    # inherit it from this shell.
    tmux new-session -d -s "$SESSION" -c "$SAVANNAH_DIR" \
        "env PATH='$PATH' MUJOCO_GL='${MUJOCO_GL:-}' AUTO_DESTROY='${AUTO_DESTROY:-false}' \
        VAST_INSTANCE_ID='${VAST_INSTANCE_ID:-}' VAST_API_KEY='${VAST_API_KEY:-}' \
        bash infra/run_multi_train.sh '$EXPERIMENTS' 2>&1 | tee '$LOG_FILE'; exec bash"
    info "Running in tmux session '$SESSION', logging to $SAVANNAH_DIR/$LOG_FILE"
    info "Watch:  tmux attach -t $SESSION   (detach: Ctrl-b d)"
fi

log "Server ready"
info "Repo:   $SAVANNAH_DIR"
if [ "$START_TRAINING" != true ]; then
    info "Train:  cd $SAVANNAH_DIR && bash $SCRIPT_DIR/$(basename "$0") --train"
    info "        (or: uv run python infra/multi_run.py $EXPERIMENTS)"
fi
