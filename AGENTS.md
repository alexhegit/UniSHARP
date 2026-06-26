# AGENTS.md

## What this repo is

UniSHARP: monocular view synthesis via 3D Gaussian Splatting for universal camera types (perspective, fisheye, panorama). Single-image input → 3D Gaussian representation → novel view rendering.

## Setup (required before any work)

```bash
conda create -n unisharp python=3.12 -y && conda activate unisharp
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
pip install -r requirements.txt

# External deps — clone manually, NOT pip install
git clone https://github.com/lpiccinelli-eth/UniK3D.git UniK3D
git clone https://github.com/boschresearch/3dgeer.git 3dgeer  # only needed for fisheye rendering
```

### AMD ROCm (MI300X) setup

Tested on Ubuntu 24.04, ROCm 7.0, MI300X VF. PyTorch ROCm 6.4 wheels are backward-compatible with ROCm 7.0.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/rocm6.4
pip install -r requirements.txt
```

**gsplat** (Gaussian splatting renderer) has no ROCm support in the upstream PyPI wheel. Build AMD's fork from source:

```bash
git clone --recurse-submodules https://github.com/rocm/gsplat.git /tmp/rocm_gsplat

# Install GLM dependency (fixes bundled GLM header resolution for HIP)
cd /tmp/rocm_gsplat/gsplat/cuda/csrc/third_party/glm
cmake -DGLM_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF -B build . \
  -DCMAKE_INSTALL_PREFIX:PATH=$VIRTUAL_ENV
cmake --build build -- all && cmake --build build -- install

# Build gsplat wheel (target gfx942 for MI300X)
cd /tmp/rocm_gsplat
GSPLAT_BACKEND=rocm_instinct PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=10 \
  python setup.py bdist_wheel
pip install dist/amd_gsplat*.whl
```

**Runtime requirement** — PyTorch HIP libs must be on `LD_LIBRARY_PATH`:

```bash
export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
```

## Env vars scripts expect

All shell scripts (`train.sh`, `validate_unisharp.sh`) set these automatically, but if you run Python directly:

- `PYTHONPATH` must include the repo root
- `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`

## Key commands

```bash
# Training (multi-GPU DDP, defaults to 8 GPUs)
bash scripts/train.sh

# Validation
bash scripts/validate_unisharp.sh /path/to/step_XXXXXXX.pt

# Inference (single image)
python scripts/infer_unisharp.py \
  --checkpoint /path/to/step_XXXXXXX.pt \
  --image /path/to/image.jpg \
  --out-dir outputs/inference

# Inference (directory)
python scripts/infer_unisharp.py \
  --checkpoint /path/to/step_XXXXXXX.pt \
  --image-dir /path/to/images \
  --out-dir outputs/inference
```

## Architecture

```
unisharp/
├── cli/                    # Training entrypoint (click CLI: `unisharp.cli train-feature`)
│   ├── train_feature.py    # Main training loop (~1410 lines)
│   ├── unified_trainer.py  # Trainer abstraction
│   └── mixed_sampler.py    # Multi-dataset sampling
├── models/
│   ├── unisharp_feature.py # Core model (UnisharpFeatureModel + UnisharpFeatureConfig)
│   ├── unik3d_feature_extractor.py  # Wraps UniK3D for ray/feature prediction
│   ├── gaussian_initializer.py      # 3D Gaussian initialization from depth
│   ├── feature_gaussian_decoder.py  # Image features → Gaussian params
│   └── gaussian_composer.py         # Assembles final Gaussian representation
├── datasets/               # One file per dataset source
├── losses/                 # UnisharpLoss + UnisharpLossWeights
├── utils/                  # Camera math, Gaussian rendering, gsplat, visualization
└── validation/             # run_validation.py (standalone script, not CLI subcommand)
```

## Important quirks

- **No linting, typechecking, or test suite configured.** No pyproject.toml, no CI workflows.
- **Dataset manifests** are looked up in `dataset_manifests/` at repo root, then `../dataset_manifests/` as fallback.
- **Checkpoint paths** are passed as CLI args, not discovered automatically.
- **License**: CC BY-NC 4.0 (non-commercial only).
- **Training starts from scratch** using pretrained UniK3D weights; does not resume from UniSHARP checkpoints by default.
- **Fisheye rendering** requires 3DGEER CUDA rasterizer; skip if only doing perspective/panorama inference.

## Validation parallelism

`validate_unisharp.sh` distributes datasets across GPUs via `VALIDATION_JOBS_PER_GPU` and `GPU_IDS`. Each dataset runs on a single GPU with its own manifest file. Control which datasets to validate with `DATASETS=re10k,dl3dv,hm3d`.
