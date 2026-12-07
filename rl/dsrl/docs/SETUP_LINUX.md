# Setting up the lab PC (native Ubuntu)

Target: Ubuntu 24.04 with an NVIDIA GPU (the lab PC has an RTX 5070 Ti; Ibraheem's dev machine is an RTX 5070,
so his README applies directly). This page is the README of `eee598-aic` plus what we learned getting it to run
on a fresh machine (`SETUP_WSL.md`). Tested on the lab PC on 2026-11-16 (numbers in `STATUS.md`); what differed from the steps below is at the end.

On the lab PC these live in `~/excavation/src/EEE598_RL/` with symlinks at the `$HOME` paths below (setup logs
in `~/excavation/src/EEE598_RL/logs`). Paths as used in the docs:

| Path | What |
|---|---|
| `~/eee598-aic-dsrl` | this repo (reward analysis, status, agent guide) |
| `~/eee598-aic` | Ibraheem's repo: simulator scripts, policy server, RL code (private; Chinmay is a collaborator) |
| `~/ws_aic/src/aic` | AIC toolkit @ `e914548` (linked as `~/eee598-aic/external/aic`) |
| `~/lerobot` | LeRobot @ `e0d5021` (linked as `~/eee598-aic/external/lerobot`) |
| `~/dsrl_pi0` | DSRL for π₀ + `dsrl_custom` (optional here) |
| `~/aic_data` | downloaded rollout logs (`scripts/fetch_rollouts.py`) |

## 0. Check what's there

```bash
lsb_release -ds; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
free -h; nproc; df -h ~
for c in docker distrobox pixi uv git; do printf "%s: " $c; command -v $c || echo missing; done
pixi --version          # must be 0.67.2
docker info >/dev/null 2>&1 && echo "docker OK without sudo" || echo "docker needs sudo / group"
```

## 1. System prerequisites (sudo; ask Chinmay before running these)

NVIDIA driver 580 (README), then:
```bash
# Docker Engine (official apt repo, not snap) + NVIDIA Container Toolkit
sudo apt-get update && sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin nvidia-container-toolkit distrobox git unzip mesa-utils
sudo usermod -aG docker $USER && sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
# log out and back in (docker group), then:
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```
No sudo needed:
```bash
curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=v0.67.2 bash      # newer Pixi breaks AIC's build
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 2. Repos and environments

```bash
cat >> ~/.bashrc <<'X'
export DBX_CONTAINER_MANAGER=docker
export PIXI_FROZEN=true     # AIC's pixi.lock @ e914548 is stale vs pixi.toml: a re-solve fails (opencv 5.0 vs lerobot 0.5.1)
X
. ~/.bashrc
git clone https://github.com/Chinmay-Prashanth/eee598-aic-dsrl.git ~/eee598-aic-dsrl
git clone https://github.com/ibraheem-111/eee598-aic.git ~/eee598-aic && cd ~/eee598-aic
# AIC + LeRobot at the pinned commits, linked into external/ (scripts/setup.sh does this too, but also clones Isaac Lab,
# several GB, only needed for teleop). Run setup.sh instead if Isaac Lab is wanted.
grep -E '^(aic|lerobot) ' external.lock | while read -r name url commit path; do path="${path/#\~/$HOME}"
  [ -d "$path/.git" ] || { git clone "$url" "$path" && git -C "$path" checkout -q "$commit"; }
  mkdir -p external; ln -sfn "$path" "external/$name"; done
mkdir -p data outputs
(cd external/aic && pixi install --frozen)
docker pull ghcr.io/intrinsic-dev/aic/aic_eval:latest
distrobox create -r --nvidia -i ghcr.io/intrinsic-dev/aic/aic_eval:latest aic_eval     # asks for sudo once
distrobox enter -r aic_eval -- true                                                    # first init
(cd external/lerobot && uv venv --python 3.12 && uv pip install -e ".[smolvla,xvla]")
uv pip install --python external/lerobot/.venv/bin/python mcap mcap-ros2-support       # needed by the bag-extraction scripts
external/lerobot/.venv/bin/hf download muhammad-ibraheem/xvla-recap-v1 --local-dir outputs/train/xvla-recap-v1
```
If `external.lock` in `eee598-aic` has moved past these commits, use its pins and note it in `STATUS.md`.

## 3. Checks

```bash
cd ~/eee598-aic
external/lerobot/.venv/bin/python -c "import torch; print(torch.cuda.get_device_name(0))"
# simulator alone (Ctrl-C to stop); then in another terminal: nvidia-smi must list component_container
# (eee598-aic notes: without the distrobox NVIDIA init, Gazebo CPU-renders at ~2% real time)
scripts/run_sim.sh gazebo_gui:=false launch_rviz:=false ground_truth:=true start_aic_engine:=false
(cd external/aic && pixi run ros2 topic list | grep image)         # /left_camera/image etc.
```

## 4. Smoke tests (repo scripts, unmodified)

```bash
cd ~/eee598-aic
scripts/record_demos.sh 1 30001          # CheatCode: expect "inserted=True" and total ~90 (WSL: 93.17)
AIC_RL_ZERO_RESIDUAL=1 AIC_RECORD_DIR=$HOME/smoke/xvla \
  scripts/rl_train.sh smoke_xvla outputs/train/xvla-recap-v1 1 1 30002          # X-VLA (WSL: 37.15)
cd ~/eee598-aic-dsrl
python reward_analysis/compare_replica.py \
  --scoring ~/eee598-aic/outputs/rl/smoke_xvla/round_000_s30002/scoring.yaml --episodes ~/smoke/xvla
```
`rl_train.sh` prints "Killed" for the server at the end of a round: that's its own cleanup (`kill -9` on the
process group), not an OOM. "episodes.jsonl: No such file" is expected with `AIC_RL_ZERO_RESIDUAL=1`.

## Known differences from the WSL setup

The WSL-only fixes in `SETUP_WSL.md` (D3D12 Mesa driver, `/dev/dxg`, `10_nvidia.json` → Mesa, rshared mount,
Ogre 1 GUI) should **not** be applied here: native Linux has NVIDIA's own GL/EGL driver, which `run_sim.sh`
expects. The Pixi lock (`PIXI_FROZEN`) and `mcap` fixes apply everywhere.

## What we hit on the lab PC (2026-11-16)

- **Driver**: 595.99 (newer than the README's 580) works; leave it. `nvidia-container-toolkit` 1.20.2, Docker 29.10.
- **ROS 2 Jazzy in `~/.bashrc`** (`source /opt/ros/jazzy/setup.bash`, for other projects) leaks `AMENT_PREFIX_PATH`,
  `PATH` and `LD_LIBRARY_PATH` into AIC's Kilted pixi env. Run AIC things through `~/excavation/src/EEE598_RL/bin/aic-clean <cmd>`
  (strips `/opt/ros/*`, sets `PIXI_FROZEN`, `DBX_CONTAINER_MANAGER`, `DISPLAY`) or `bin/aic-pixi ros2 ...`.
- **No `:0` display**: the X server is `:1` (login screen). `glxinfo -B` in the container on `:1` shows the RTX 5070 Ti,
  NVIDIA 595.99. `aic-clean` sets `DISPLAY=:1`.
- **Docker group without logging out**: `sg docker -c "<cmd>"` (or `newgrp docker` in a terminal).
- **`pixi install --frozen`** goes quiet for minutes (zero network) while it resolves the source packages' PyPI build
  deps; it isn't hung. `-v` shows progress. Ends at 13 GB.
- **`ros2 topic hz` under `timeout` prints nothing** when piped: Python buffers stdout. Use `PYTHONUNBUFFERED=1`.
- `distrobox` from apt pulls in Podman/Buildah as dependencies; harmless with `DBX_CONTAINER_MANAGER=docker`.
- After `distrobox create`, the repo scripts use plain `docker` (no sudo); only create + first `enter -r` need sudo.
