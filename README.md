# DiLoCo Training

*This repository supports the submission to DynaFront: Dynamics at the Frontiers of Optimization, Sampling, and Games Workshop at NeurIPS 2025.*

A distributed training framework implementing DiLoCo (Distributed Low-Communication) training for large language models.

## Installation

### 1. Install uv

uv is a fast Python package installer and resolver. Install it using one of the following methods:

**On macOS and Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**On Windows:**
```bash
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Alternative (using pip):**
```bash
pip install uv
```

### 2. Create Virtual Environment

```bash
# Create a new virtual environment with Python 3.8+
uv venv --python 3.8 diloco-env

# Activate the virtual environment
source diloco-env/bin/activate  # On Linux/macOS
# or
diloco-env\Scripts\activate     # On Windows
```

### 3. Install Dependencies

```bash
# Install project dependencies
uv sync
uv pip install flash-attn --no-build-isolation
```

## Usage

### Running the Training Script

The main training script is located at `diloco_training/training/main.py`. It requires distributed training setup using environment variables.

#### Basic Example

```bash
# Set up distributed training environment variables
export MASTER_ADDR="localhost"
export MASTER_PORT="12355"
export LOCAL_RANK=0
export RANK=0
export WORLD_SIZE=1

# Run training
torchrun diloco_training/training/main.py \
    --model "gpt2" \
    --dataset "wikitext" \
    --local_steps 500 \
    --lr 1e-4 \
    --outer_lr 1e-3 \
    --total_steps 10000 \
    --per_device_train_batch_size 16 \
    --batch_size 512
```

#### Multi-GPU Example

```bash
# For multi-GPU training on a single node
torchrun --nproc_per_node=4 diloco_training/training/main.py \
    --model "gpt2" \
    --dataset "wikitext" \
    --local_steps 500 \
    --lr 1e-4 \
    --outer_lr 1e-3 \
    --total_steps 10000 \
    --per_device_train_batch_size 16 \
    --batch_size 512 \
    --optim_method "ddp"
```

## Command Line Arguments

### Required Arguments

- `--model`: Model name (e.g., "gpt2", "bert-base-uncased")
- `--dataset`: Dataset name (e.g., "wikitext", "openwebtext")

### Training Configuration

- `--local_steps`: Number of local optimization steps before communication (default: 500)
- `--lr`: Learning rate for local optimizer (default: 1e-4)
- `--outer_lr`: Learning rate for outer loop optimization (default: 1e-3)
- `--warmup_steps`: Number of warmup steps (default: 50)
- `--total_steps`: Total number of training steps (default: 88000)
- `--per_device_train_batch_size`: Batch size per device (default: 32)
- `--batch_size`: Total batch size across all devices (default: 512)

### Optimization Options

- `--optim_method`: Optimization method (choices: "demo", "sgd", "ddp", default: "sgd")
- `--quantization`: Enable quantization for communication (default: False)
- `--compression_decay`: Compression decay factor (default: 0.9)
- `--compression_topk`: Top-k compression parameter (default: 32)

### Checkpointing

- `--checkpoint_path`: Path to save/load checkpoints (default: "checkpoint.pth")
- `--checkpoint_interval`: Steps between checkpoint saves (default: 512)

### System Configuration

- `--device`: Training device (choices: "cuda", "cpu", default: "cuda")
- `--heterogeneous`: Enable heterogeneous profiling (default: False)

### Weights & Biases Integration

- `--wandb_user_key`: WandB API key for authentication
- `--wandb_project_name`: WandB project name (default: "diloco_training")
- `--wandb_run_id`: Specific run ID for resuming experiments
- `--wandb_group`: Group name for organizing related runs

## Environment Variables

The following environment variables must be set for distributed training:

- `MASTER_ADDR`: IP address of the master node
- `MASTER_PORT`: Port number for communication
- `LOCAL_RANK`: Local rank of the process on the current node
- `RANK`: Global rank of the process across all nodes
- `WORLD_SIZE`: Total number of processes across all nodes