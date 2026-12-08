# Running the AIC simulation stack on Windows + WSL2

Tested 2026-11-16 on an RTX 4080 Laptop (12 GB), i9-13980HX, 32 GB RAM, Windows NVIDIA driver 621.14.
Everything runs in a separate `Ubuntu-24.04` WSL distro (the README's Ubuntu version), so other WSL setups
are untouched. No tracked file of eee598-aic is changed; the local overrides are listed at the end.

## Results

| Check | Result |
|---|---|
| Docker GPU (`nvidia/cuda:12.4.0-base` + `nvidia-smi`) | RTX 4080 visible |
| Host GL (`glxinfo -B`, with `GALLIUM_DRIVER=d3d12`) | `D3D12 (NVIDIA GeForce RTX 4080 Laptop GPU)`, accelerated (default was llvmpipe) |
| Container GL / EGL (`aic_eval`) | GLX and EGL (X11, Wayland, surfaceless) all `D3D12 (NVIDIA ...)` |
| Gazebo sensors (Ogre2 log) | `GL_RENDERER = D3D12 (NVIDIA GeForce RTX 4080 Laptop GPU)` |
| Headless sim | RTF **0.99**; left/center/right cameras 17.7–19.8 Hz (configured 20 Hz), 1152×1024 rgb8 |
| Sim + Gazebo GUI (Ogre 1) | RTF **0.91** (GUI shows ~95%); cameras 17.9 Hz; window renders the scene |
| CheatCode episode (`record_demos.sh 1 30001`) | inserted, official score **93.17**; 1 min 21 s wall time |
| X-VLA episode (`rl_train.sh`, `xvla-recap-v1`, base policy) | official score **37.15**, 5 cm from the port; 2 min 22 s wall time |
| Peak use during an episode | CheatCode: 42% GPU, 4.8 GB VRAM, 6.3 GB RAM. X-VLA (+ server): 68% GPU, 6.8 GB VRAM, 8.7 GB RAM |
| Reward on the fresh X-VLA episode | same files as the HF rollouts; replica 37.87 vs official 37.15; online `chunk_reward` sum = offline return |

The CheatCode path (`record_demos.sh`) writes `data.npz`, `meta.json`, `commands.npz`, `wrench.npz`, `tf.json`
but no `rl_steps.json`: the plug pose isn't logged per step there, so `reward_features.py` runs on the
`rl_train.sh` / `RunResidualRL` path (X-VLA, SmolVLA) only.

## Versions

Ubuntu 24.04.5 (WSL distro) · Docker 29.10.0 · NVIDIA Container Toolkit 1.20.2 · distrobox 1.7.0 · Pixi 0.67.2 ·
uv 0.13.8 · Mesa 25.2.8 (host and container) · `aic_eval:latest` image `9aa2ffdbb946` (Ubuntu 24.04.4, ROS 2
Kilted) · AIC `e914548` · LeRobot `e0d5021` (Python 3.12, torch 2.11.0+cu128) · eee598-aic `e83ad59`.

## Commands that worked

Windows (PowerShell), once: `C:\Users\<you>\.wslconfig`
```
[wsl2]
memory=28GB
swap=16GB
```
then `wsl --shutdown`. (`wsl --install -d Ubuntu-24.04` if that distro doesn't exist yet.)

In Ubuntu-24.04:
```bash
# systemd (for dockerd) and shared mount propagation (distrobox needs it; WSL's / isn't shared)
printf '[user]\ndefault=%s\n\n[boot]\nsystemd=true\ncommand="mount --make-rshared /"\n' "$USER" | sudo tee /etc/wsl.conf
# restart this distro from Windows: wsl --terminate Ubuntu-24.04

# Docker Engine (official apt repo) + NVIDIA Container Toolkit
sudo apt-get update && sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin nvidia-container-toolkit
sudo usermod -aG docker $USER && sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl enable --now docker && sudo systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi      # new login first (docker group)

# distrobox, mesa-utils, Pixi 0.67.2, uv
sudo apt-get install -y distrobox mesa-utils git unzip
curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=v0.67.2 bash
curl -LsSf https://astral.sh/uv/install.sh | sh

# local env overrides (see below), sourced from ~/.bashrc
cat > ~/aic_wsl_env.sh <<'X'
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"
export DBX_CONTAINER_MANAGER=docker
export PIXI_FROZEN=true
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
X
echo '[ -f ~/aic_wsl_env.sh ] && . ~/aic_wsl_env.sh' >> ~/.bashrc && . ~/aic_wsl_env.sh

# repos: eee598-aic, plus AIC and LeRobot at the external.lock commits (setup.sh step 1 without Isaac Lab)
git clone https://github.com/ibraheem-111/eee598-aic.git ~/eee598-aic && cd ~/eee598-aic
grep -E '^(aic|lerobot) ' external.lock | while read -r name url commit path; do path="${path/#\~/$HOME}"
  git clone "$url" "$path" && git -C "$path" checkout -q "$commit"; mkdir -p external; ln -sfn "$path" "external/$name"; done
mkdir -p data outputs

# AIC pixi env, exactly from the lock
(cd external/aic && pixi install --frozen)

# simulator container, with the WSL GPU passed in
docker pull ghcr.io/intrinsic-dev/aic/aic_eval:latest
distrobox create -Y -r --nvidia -i ghcr.io/intrinsic-dev/aic/aic_eval:latest -n aic_eval \
  --additional-flags "--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro -e GALLIUM_DRIVER=d3d12 -e MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA -e LD_LIBRARY_PATH=/usr/lib/wsl/lib"
distrobox enter -r aic_eval -- true                        # first start runs distrobox's init
docker exec -u 0 aic_eval cp /usr/share/glvnd/egl_vendor.d/50_mesa.json /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# LeRobot venv (X-VLA + SmolVLA) and the model; mcap for the bag-extraction scripts
(cd external/lerobot && uv venv --python 3.12 && uv pip install -e ".[smolvla,xvla]")
uv pip install --python external/lerobot/.venv/bin/python mcap mcap-ros2-support
external/lerobot/.venv/bin/hf download muhammad-ibraheem/xvla-recap-v1 --local-dir outputs/train/xvla-recap-v1

# checks and smoke tests (repo scripts, unmodified)
docker exec -u $(id -u) -e DISPLAY=:0 aic_eval glxinfo -B | grep renderer          # D3D12 (NVIDIA ...)
scripts/run_sim.sh gazebo_gui:=false launch_rviz:=false ground_truth:=true start_aic_engine:=false
scripts/record_demos.sh 1 30001
AIC_RL_ZERO_RESIDUAL=1 AIC_RECORD_DIR=$HOME/smoke/xvla scripts/rl_train.sh smoke_xvla outputs/train/xvla-recap-v1 1 1 30002
```

GUI: the launch's built-in GUI (`gazebo_gui:=true`, Ogre 2) doesn't work on WSLg (see below). Run the sim with
`gazebo_gui:=false` and start the GUI separately with Ogre 1:
```bash
docker exec -u $(id -u) -e HOME=$HOME -e DISPLAY=:0 -e XDG_RUNTIME_DIR=/run/user/$(id -u) aic_eval \
  bash -c '. /ws_aic/install/setup.bash; export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/wsl/lib; gz sim -g --render-engine-gui ogre'
```

## Local overrides (none are in git)

| Override | Where | Why |
|---|---|---|
| `memory=28GB`, `swap=16GB` | `%USERPROFILE%\.wslconfig` | WSL defaults to half the RAM (15 GB) |
| `systemd=true`, `command="mount --make-rshared /"` | `/etc/wsl.conf` (24.04) | dockerd needs systemd; distrobox fails with "path /tmp is mounted on / but it is not a shared or slave mount" |
| `PIXI_FROZEN=true` | `~/aic_wsl_env.sh` | upstream `pixi.lock` @ e914548 is out of date vs `pixi.toml`; a re-solve picks opencv 5.0 and fails against `lerobot==0.5.1`. Frozen installs the lock as is (cv2 4.13) |
| `GALLIUM_DRIVER=d3d12`, `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` | `~/aic_wsl_env.sh` and the container env | without it Mesa uses llvmpipe (software) |
| `--device /dev/dxg`, `/usr/lib/wsl` mount, `LD_LIBRARY_PATH=/usr/lib/wsl/lib` | `distrobox create --additional-flags` | WSL's GPU paravirtualization device and libraries |
| `10_nvidia.json` → copy of `50_mesa.json` | inside the `aic_eval` container | `run_sim.sh` forces NVIDIA's EGL vendor, which doesn't exist on WSL (`eglInitialize failed`); this points it at Mesa (D3D12) so all repo scripts run unmodified. Redo after recreating the container |
| skipped Isaac Lab | — | `setup.sh` clones it (multi-GB); only needed for teleop, not Gazebo episodes |
| `mcap`, `mcap-ros2-support` | LeRobot venv | `extract_commands.py` / `extract_extras.py` import them; not in LeRobot's extras |
| `scripts/run_sim_wsl.sh` (untracked, in `.git/info/exclude`) | 24.04 clone | first approach (a sed copy of `run_sim.sh`); superseded by the container EGL fix, safe to delete |

## What failed and how it was fixed

- **Gazebo GUI, attempt 1** (launch GUI, Ogre 2, GLX): `glx: failed to create drisw screen`, Qt "Failed to create
  OpenGL context". `glxinfo` in the same container and env works (GL 4.6 core and compat), so it's specific to
  the Qt + Ogre 2 GUI context.
- **Attempt 2** (`QT_XCB_GL_INTEGRATION=xcb_egl`): Qt gets an EGL context, but Ogre 2's GUI window is GLX-only
  ("no current GL context in GLXWindow::create").
- **Attempt 3** (GUI started separately with `--render-engine-gui ogre`): works. Only message:
  "GlobalIlluminationVct not supported by: ogre" (an Ogre 2 lighting feature; harmless). Sensors/cameras keep
  using Ogre 2 headless, which works.
- `timeout` on `run_sim.sh` only kills the `docker exec` client; stop a manual sim with
  `pkill -INT -f "ros2 launch aic_bringup"; pkill -INT -f rmw_zenohd` (the repo scripts' own cleanup does `docker stop aic_eval`).
