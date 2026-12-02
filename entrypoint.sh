#!/bin/bash
# Entrypoint script for Stable Diffusion WebUI Forge
# Applies runtime configuration and launches the WebUI

set -e

cd /app/stable-diffusion-webui-forge

echo "============================================"
echo "  Stable Diffusion WebUI Forge"
echo "  Optimized for NVIDIA RTX 5080 (16GB VRAM)"
echo "============================================"
echo ""

# Display GPU information
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Information:"
    nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader
    echo ""
fi

# Build launch arguments from environment variables
LAUNCH_ARGS=""

# Core flags (always enabled for this setup)
LAUNCH_ARGS+=" --listen"           # Allow external connections (required for Docker)
LAUNCH_ARGS+=" --api"             # Enable API access for external tools
LAUNCH_ARGS+=" --enable-insecure-extension-access"  # Allow extension install from UI
LAUNCH_ARGS+=" --ui-settings-file config/config.json --ui-config-file config/ui-config.json"  # Keep settings in the mounted config/ dir

# VRAM, attention and VAE precision are managed automatically by Forge.
# Overrides (e.g. --always-low-vram, --vae-in-fp32) go in EXTRA_ARGS.

# Optional: CUDA memory allocation optimization
if [ "${CUDA_MALLOC:-true}" = "true" ]; then
    LAUNCH_ARGS+=" --cuda-malloc"
    echo "CUDA malloc optimization: enabled"
fi

# Optional: Disable gradio queue (can help with some connectivity issues)
if [ "${NO_GRADIO_QUEUE:-false}" = "true" ]; then
    LAUNCH_ARGS+=" --no-gradio-queue"
fi

# Optional: Authentication
if [ -n "${WEBUI_AUTH}" ]; then
    LAUNCH_ARGS+=" --gradio-auth ${WEBUI_AUTH}"
    echo "Authentication: enabled"
fi

# Optional: Custom theme
if [ -n "${WEBUI_THEME}" ]; then
    LAUNCH_ARGS+=" --theme ${WEBUI_THEME}"
fi

# Append any additional custom arguments
if [ -n "${EXTRA_ARGS}" ]; then
    LAUNCH_ARGS+=" ${EXTRA_ARGS}"
fi

echo ""
# Never print the WebUI password to the container logs.
echo "Launch arguments: ${LAUNCH_ARGS/"--gradio-auth ${WEBUI_AUTH}"/--gradio-auth ***}"
echo "============================================"
echo ""

# Launch WebUI Forge
exec python launch.py ${LAUNCH_ARGS}
