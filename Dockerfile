# ================================================================
# Stable Diffusion WebUI Forge
# ================================================================
#
# Optimized for:
#   NVIDIA RTX 5080 (16GB VRAM)
#   Blackwell architecture / compute capability 12.0 (sm_120)
#
# Base:
#   NVIDIA CUDA 12.8 runtime
#   Ubuntu 22.04
#   Python 3.10
#
# IMPORTANT:
# The container is designed to run Forge as a non-root user.
#
# Docker Compose passes the host UID/GID:
#
#   UID=1000
#   GID=1000
#
# The Forge installation is explicitly assigned to that UID/GID
# during the image build.
#
# ================================================================


# ================================================================
# BASE IMAGE ARGUMENTS
# ================================================================

ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=22.04


# ================================================================
# BASE IMAGE
# ================================================================

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}


# ================================================================
# BUILD ARGUMENTS
# ================================================================

ARG UID=1000
ARG GID=1000

ARG PYTHON_VERSION=3.10

ARG FORGE_REPO=https://github.com/lllyasviel/stable-diffusion-webui-forge.git
# Pinned Forge commit (main, 2025-06-26), so every build uses the tested
# version. To upgrade: replace it with a newer commit hash and rebuild.
ARG FORGE_COMMIT=dfdcbab685e57677014f05a3309b48cc87383167


# ================================================================
# ENVIRONMENT
# ================================================================

# Prevent apt from asking interactive questions during the build.
ENV DEBIAN_FRONTEND=noninteractive

# Used by various Linux/Python tools that need a timezone.
ENV TZ=UTC


# ================================================================
# SYSTEM DEPENDENCIES
# ================================================================

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        wget \
        curl \
        build-essential \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-venv \
        python${PYTHON_VERSION}-dev \
        python3-pip \
        libgl1-mesa-glx \
        libglib2.0-0 \
        libsm6 \
        libxrender1 \
        libxext6 \
        libffi-dev \
        libssl-dev \
        google-perftools \
        bc \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*


# ================================================================
# PYTHON CONFIGURATION
# ================================================================

# Make the requested Python version the default "python" and
# "python3" command.

RUN update-alternatives --install \
        /usr/bin/python \
        python \
        /usr/bin/python${PYTHON_VERSION} \
        1 \
    && update-alternatives --install \
        /usr/bin/python3 \
        python3 \
        /usr/bin/python${PYTHON_VERSION} \
        1


# ================================================================
# PYTHON PACKAGE MANAGER
# ================================================================

# Upgrade pip and the basic Python build tooling.

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
    --upgrade \
    pip \
    setuptools \
    wheel


# ================================================================
# MEMORY ALLOCATOR
# ================================================================

# Use Google's TCMalloc instead of the default glibc allocator.

ENV LD_PRELOAD=libtcmalloc.so.4


# ================================================================
# APPLICATION ROOT
# ================================================================

WORKDIR /app


# ================================================================
# CLONE FORGE
# ================================================================

# The repository is cloned during the image build.
#
# It is deliberately NOT cloned at container startup because:
#
#   1. It makes startup faster.
#   2. The Forge source is part of the Docker image.
#   3. Container recreation doesn't require another git clone.
#   4. The repository is pinned to FORGE_COMMIT (reproducible builds).
#
# git clone --branch cannot take a commit hash, so only that commit
# is fetched (shallow) and checked out.
#
# The repository is initially cloned as root because Docker build
# commands run as root. Ownership is corrected later.

RUN git init -q /app/stable-diffusion-webui-forge \
    && cd /app/stable-diffusion-webui-forge \
    && git remote add origin ${FORGE_REPO} \
    && git fetch -q --depth 1 origin ${FORGE_COMMIT} \
    && git checkout -q --detach FETCH_HEAD


# ================================================================
# FORGE WORKING DIRECTORY
# ================================================================

WORKDIR /app/stable-diffusion-webui-forge


# ================================================================
# PYTORCH
# ================================================================

# Install a stable PyTorch release with CUDA 12.8 support.
#
# RTX 5080 / Blackwell uses compute capability 12.0 (sm_120).
#
# PyTorch 2.7 introduced official Blackwell support and provides
# CUDA 12.8 wheels containing sm_120 support.
#
# PyTorch 2.7.1 + torchvision 0.22.1 are installed as a matched
# pair.
#
# torchaudio is intentionally not installed because Forge does not
# require it.
#
# xformers is also intentionally not installed.
# Forge can use PyTorch's native scaled-dot-product attention.
#
# TORCH_COMMAND is also exported so Forge's launcher will use the
# same Blackwell-compatible versions if it ever needs to install
# Torch at runtime.

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
    torch==2.7.1 \
    torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu128

ENV TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ENV TORCH_COMMAND="pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128"


# ================================================================
# FORGE PYTHON DEPENDENCIES
# ================================================================

# Use Forge's own pinned dependency set instead of maintaining a
# partial list here.
#
# Forge's requirements_versions.txt is the authoritative pinned
# dependency list for the current Forge branch.
#
# The requirements file contains an unversioned "torch" entry.
# Torch is deliberately removed because the RTX 5080 requires the
# explicitly selected CUDA 12.8 build above.
#
# This prevents pip from replacing the Blackwell-compatible
# PyTorch installation with another Torch build.

RUN --mount=type=cache,target=/root/.cache/pip \
    grep -v '^torch$' requirements_versions.txt \
        > /tmp/forge-requirements.txt \
    && pip install \
        --prefer-binary \
        -r /tmp/forge-requirements.txt \
    && rm -f /tmp/forge-requirements.txt


# ================================================================
# OPENAI CLIP
# ================================================================

# Forge requires the original OpenAI CLIP package.
#
# --no-build-isolation is used because this particular CLIP source
# package relies on build-time behavior that can conflict with
# modern isolated builds.

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
    --no-build-isolation \
    https://github.com/openai/CLIP/archive/d50d76daa670286dd6cacf3bcd80b5e4823fc8e1.zip


# ================================================================
# RUNTIME DEPENDENCIES (baked into the image)
# ================================================================

# Forge normally installs these on first launch, as the runtime user,
# into the container's writable layer (/app/.local). That makes the
# first start slow and the image incomplete.
#
#   bitsandbytes   - installed by modules_forge/bnb_installer.py
#   joblib         - needed by the soft_inpainting script
#   launch --exit  - runs Forge's own environment preparation
#                    (built-in extension requirements) and exits
#
# --skip-torch-cuda-test is needed because no GPU is visible during
# docker build.
#
# Extension installers upgrade numpy to 2.x; Forge then reinstalls its
# pinned numpy into /app/.local on first start and crashes, so re-pin it.
#
# ultralytics is ADetailer's only missing dependency. Installing it here,
# together with the numpy pin, means ADetailer's own installer finds it
# and never runs pip at startup (which would pull numpy 2.x).

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install bitsandbytes==0.45.3 joblib \
    && python launch.py --skip-torch-cuda-test --exit \
    && pip install "ultralytics>=8.3.75" "$(grep '^numpy==' requirements_versions.txt)"

# Gradio's page template makes the browser contact third parties on every
# page load: two Google Fonts preconnects and an iframe-resizer script from
# cdnjs (only needed when the UI is embedded in an iframe, e.g. HF Spaces).
# Strip them. The assert fails the build if a Gradio upgrade changes the
# template, instead of silently leaving the tags in.

RUN python - <<'EOF'
import pathlib, re, gradio
page = pathlib.Path(gradio.__file__).parent / "templates/frontend/index.html"
html, n = re.subn(r'\s*<link\s+rel="preconnect"[^>]*>|\s*<script\s+src="https://cdnjs\.cloudflare\.com/[^"]*"[^>]*></script>', "", page.read_text())
assert n == 3, f"expected 3 external tags in {page}, removed {n}"
assert "https://fonts.g" not in html and "cdnjs" not in html
page.write_text(html)
EOF


# ================================================================
# FORGE DIRECTORIES
# ================================================================

# Create directories that Forge expects to exist.
#
# These directories also correspond to the bind mounts defined in
# docker-compose.yml.
#
# IMPORTANT:
# These are created BEFORE the final chown so they receive the
# correct runtime ownership.

RUN mkdir -p \
    /app/stable-diffusion-webui-forge/models/Stable-diffusion \
    /app/stable-diffusion-webui-forge/models/VAE \
    /app/stable-diffusion-webui-forge/models/Lora \
    /app/stable-diffusion-webui-forge/models/ControlNet \
    /app/stable-diffusion-webui-forge/models/ESRGAN \
    /app/stable-diffusion-webui-forge/models/CLIP \
    /app/stable-diffusion-webui-forge/embeddings \
    /app/stable-diffusion-webui-forge/outputs \
    /app/stable-diffusion-webui-forge/extensions \
    /app/stable-diffusion-webui-forge/config


# ================================================================
# RUNTIME USER DIRECTORIES
# ================================================================

# The container runs as UID:GID supplied by Docker Compose.
#
# Because we deliberately do not create a named Linux user,
# we explicitly define a writable HOME directory.
#
# This prevents pip and other Python tools from falling back to:
#
#   /.local
#
# and instead gives them:
#
#   /app/.local
#
# Cache locations are also created for:
#
#   Matplotlib
#   Hugging Face / Transformers
#   PyTorch
#   pip

RUN mkdir -p \
        /app/.cache/matplotlib \
        /app/.cache/huggingface \
        /app/.cache/torch \
        /app/.cache/pip \
        /app/.local \
        /app/.config \
        /app/.config/pip \
        /app/.triton \
    && chown -R \
        ${UID}:${GID} \
        /app/.cache \
        /app/.local \
        /app/.config \
        /app/.triton

ENV HOME=/app
ENV XDG_CACHE_HOME=/app/.cache
ENV XDG_CONFIG_HOME=/app/.config
ENV PIP_CACHE_DIR=/app/.cache/pip
ENV PYTHONUSERBASE=/app/.local
ENV MPLCONFIGDIR=/app/.cache/matplotlib
ENV HF_HOME=/app/.cache/huggingface
ENV TORCH_HOME=/app/.cache/torch

# Usage reporting opt-outs:
#   GRADIO_ANALYTICS_ENABLED  Gradio launch/version/messaging calls to
#                             api.gradio.app (Forge already defaults it)
#   HF_HUB_DISABLE_TELEMETRY  huggingface_hub, transformers, diffusers
#   DO_NOT_TRACK              generic opt-out, also read by huggingface_hub
#   YOLO_OFFLINE              ultralytics (ADetailer): Google Analytics
#                             events and DNS online checks
ENV GRADIO_ANALYTICS_ENABLED=False \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    YOLO_OFFLINE=true

ENV CC=/usr/bin/gcc
ENV CXX=/usr/bin/g++


# ================================================================
# PYTHON ENVIRONMENT VERIFICATION
# ================================================================

# Verify the critical Python packages during the image build.
#
# If GPU access is unavailable during docker build,
# torch.cuda.is_available() may return False. The package/version
# checks remain valid and the runtime GPU test is performed by
# Forge.

RUN python - <<'PY'
import torch
import torchvision
import transformers
import diffusers
import cv2
import git

print("========================================")
print("Forge Python environment")
print("========================================")
print("PyTorch:      ", torch.__version__)
print("TorchVision:  ", torchvision.__version__)
print("Transformers: ", transformers.__version__)
print("Diffusers:    ", diffusers.__version__)
print("OpenCV:       ", cv2.__version__)
print("GitPython:    ", git.__version__)
print("CUDA runtime: ", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:           ", torch.cuda.get_device_name(0))
    print("Capability:    ", torch.cuda.get_device_capability(0))

print("CUDA arch list:", torch.cuda.get_arch_list())
PY


# ================================================================
# GIT SAFE DIRECTORY
# ================================================================

# Git normally checks repository ownership.
#
# Store the safe-directory configuration system-wide so it is
# available to the non-root runtime user.

RUN git config \
    --system \
    --add safe.directory \
    /app/stable-diffusion-webui-forge


# ================================================================
# RUNTIME OWNERSHIP
# ================================================================

# Docker build commands run as root.
#
# Docker Compose starts Forge using:
#
#   user: "${UID}:${GID}"
#
# Therefore the runtime user must own the Forge installation and
# its writable application directories.
#
# The chown is deliberately performed AFTER:
#
#   - git clone
#   - pip installations
#   - Forge directory creation
#   - cache directory creation
#
# This prevents permission errors such as:
#
#   PermissionError: [Errno 13] Permission denied:
#   '/app/stable-diffusion-webui-forge/repositories'

RUN chown -R \
    ${UID}:${GID} \
    /app/stable-diffusion-webui-forge \
    /app/.cache \
    /app/.local \
    /app/.config \
    /app/.triton


# ================================================================
# ENTRYPOINT
# ================================================================

# Copy the startup script after the application setup.

COPY entrypoint.sh /app/entrypoint.sh

RUN chmod +x /app/entrypoint.sh \
    && chown ${UID}:${GID} /app/entrypoint.sh


# ================================================================
# NETWORK
# ================================================================

# Forge listens on port 7860 inside the container.
#
# Docker Compose controls whether/how that port is exposed on the
# host.

EXPOSE 7860


# ================================================================
# START FORGE
# ================================================================

ENTRYPOINT ["/app/entrypoint.sh"]
