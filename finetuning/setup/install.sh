#!/usr/bin/env bash
# =============================================================================
# install.sh — One-command setup for the fine-tuning environment
#
# Usage:
#   bash install.sh              # auto-detect CUDA version
#   bash install.sh --colab      # Google Colab (T4, no bitsandbytes issues)
#   bash install.sh --cpu        # CPU only (for dataset prep, no training)
# =============================================================================

set -e  # Exit on any error

MODE="auto"
if [[ "$1" == "--colab" ]]; then MODE="colab"; fi
if [[ "$1" == "--cpu" ]]; then MODE="cpu"; fi

echo "================================================="
echo " Agent Fine-Tuning Environment Setup"
echo " Mode: $MODE"
echo "================================================="

# --- 1. Check Python version ---
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)

if [ "$PYTHON_MAJOR" -lt 3 ] || [ "$PYTHON_MINOR" -lt 10 ]; then
    echo "ERROR: Python 3.10+ required. Found: $PYTHON_VERSION"
    exit 1
fi
echo "✓ Python $PYTHON_VERSION"

# --- 2. Create virtual environment ---
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi
source .venv/bin/activate
echo "✓ Virtual environment activated"

# --- 3. Upgrade pip ---
pip install --upgrade pip setuptools wheel -q

# --- 4. Install PyTorch (CUDA-aware) ---
if [ "$MODE" == "cpu" ]; then
    echo "Installing PyTorch (CPU only)..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu -q
else
    # Detect CUDA version
    if command -v nvcc &> /dev/null; then
        CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $6}' | cut -c2-)
        CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1)
        CUDA_MINOR=$(echo $CUDA_VERSION | cut -d. -f2)
        echo "Detected CUDA: $CUDA_VERSION"

        if [ "$CUDA_MAJOR" -ge 12 ] && [ "$CUDA_MINOR" -ge 1 ]; then
            TORCH_INDEX="https://download.pytorch.org/whl/cu121"
        else
            TORCH_INDEX="https://download.pytorch.org/whl/cu118"
        fi
        pip install torch torchvision torchaudio --index-url $TORCH_INDEX -q
    else
        echo "WARNING: CUDA not found. Installing CPU PyTorch."
        echo "For training, you need a CUDA-capable GPU."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu -q
    fi
fi
echo "✓ PyTorch installed"

# --- 5. Install Unsloth (2x faster training) ---
# Unsloth needs special install depending on environment
if [ "$MODE" == "colab" ]; then
    echo "Installing Unsloth (Colab mode)..."
    pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" -q
elif [ "$MODE" != "cpu" ]; then
    echo "Installing Unsloth..."
    pip install "unsloth @ git+https://github.com/unslothai/unsloth.git" -q
fi

# --- 6. Install all other dependencies ---
echo "Installing requirements..."
pip install -r requirements.txt -q
echo "✓ All dependencies installed"

# --- 7. Verify installation ---
echo ""
echo "Verifying installation..."
python3 -c "
import torch
import transformers
import peft
import trl
print(f'✓ PyTorch:        {torch.__version__}')
print(f'✓ Transformers:   {transformers.__version__}')
print(f'✓ PEFT:           {peft.__version__}')
print(f'✓ TRL:            {trl.__version__}')
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'✓ GPU:            {gpu} ({vram:.1f} GB VRAM)')
else:
    print('⚠ GPU:            Not available (CPU only)')
"

echo ""
echo "================================================="
echo " Setup complete!"
echo ""
echo " Next steps:"
echo "   source setup/.venv/bin/activate"
echo "   cd data && python prepare_dataset.py"
echo "   cd training && python finetune.py"
echo "================================================="
