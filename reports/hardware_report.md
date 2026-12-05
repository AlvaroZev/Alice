# Hardware Report

Audit time: 2026-12-02, local machine, before any project dependency installation.
Measurements come from `systeminfo`, `nvidia-smi`, CIM queries, and the Python launcher. Nothing in this report is an assumed laptop spec.

## Detected specifications

| Item | Measured value |
| --- | --- |
| Manufacturer / model | ASUSTeK ROG Zephyrus G14 `GA403UV_GA403UV` |
| BIOS | American Megatrends `GA403UV.308` (2024-09-27) |
| Operating system | Microsoft Windows 11 Home, version 10.0.26300, build 26300, x64 |
| CPU | AMD Ryzen 9 8945HS with Radeon 780M Graphics |
| CPU cores / threads | 8 cores / 16 logical processors |
| CPU max clock reported by CIM | 4001 MHz |
| System RAM | 16,388,481,024 bytes (15.26 GiB usable). `systeminfo` reports 15,629 MB |
| Page file | `C:\pagefile.sys`, allocated 28,672 MB, in use about 1,793 MB at audit time |
| Discrete GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU compute capability | 8.9 (Ada Lovelace) |
| GPU VRAM | 8,188 MiB total |
| GPU VRAM free / used at probe | 7,768 MiB free / 190 MiB used |
| GPU power cap | 55 W (nvidia-smi: `7W / 55W` at probe) |
| GPU temperature at probe | 60 C, performance state P5 |
| GPU driver model | WDDM (display GPU, not TCC) |
| NVIDIA driver | 576.88 |
| Driver-reported CUDA | 12.9 (maximum CUDA the driver can run; this is not an installed toolkit) |
| CUDA Toolkit (`nvcc`, `CUDA_PATH`) | Not installed |
| Integrated GPU | AMD Radeon 780M (not used for training) |
| Disk C: | about 1,200 GB used, **661.48 GB free** |
| Disk E: | about 5.2 GB free (not used) |
| Python | 3.11.9 at `C:\Users\azeva\AppData\Local\Programs\Python\Python311\python.exe` |
| Other Python | 3.13.13 (py launcher default). Not used for this project |
| pip on 3.11 | 24.0 |
| Existing PyTorch | Not installed (`ModuleNotFoundError`) |
| Existing ML packages on system 3.11 | `numpy` 2.4.6 only. No transformers, peft, trl, accelerate, or bitsandbytes |
| Conda | Not installed |
| Git | 2.52.0.windows.1 |
| Hugging Face cache | Not present |
| WSL2 | Available. Default distribution is `docker-desktop` (Stopped, WSL2). No Ubuntu distro is installed |
| Hyper-V present | Yes |

Windows `Win32_VideoController.AdapterRAM` reported about 4 GB for the RTX 4060. That field is capped and wrong. `nvidia-smi` is the source of truth: **8188 MiB**.

## Compatibility assessment

The machine can run the required stack natively on Windows. WSL2 is installed, but the only distro is Docker Desktop. A native Python 3.11 virtual environment is the lower-risk path: the driver is already working, Python 3.11.9 is already installed, and current PyTorch and bitsandbytes publish Windows x86-64 wheels. Installing an Ubuntu distro is unnecessary.

| Requirement | Result |
| --- | --- |
| NVIDIA GPU, compute capability 6.0+ for NF4 QLoRA | Pass. sm_89 |
| Driver new enough for PyTorch CUDA 12.8 wheels | Pass. Driver CUDA 12.9 can run 12.8 user-space libraries |
| CUDA Toolkit required? | No. Prebuilt PyTorch and bitsandbytes wheels do not need `nvcc` |
| Python 3.11 | Pass. 3.11.9 will own the project virtualenv |
| Disk for one 3B model, PyTorch, and checkpoints | Pass. 661 GB free. A 3B bf16 download is about 6 GB. Do not download a second large model |
| System RAM | Tight but workable. 16 GB plus a 28 GB page file. Model load will spike host RAM. Close unrelated GPU and browser workloads during training |
| bitsandbytes QLoRA on Windows | Supported on NVIDIA GPUs, sm_75+ recommended, by current bitsandbytes Windows wheels. Must be verified after install, not assumed |
| bf16 | Supported on Ada. Training compute dtype should be bfloat16 |
| FlashAttention / vLLM / TensorRT-LLM | Not used. SDPA inside PyTorch is the attention implementation |

## GPU memory limitations

Usable training memory is less than 8188 MiB.

- The GPU drives the display through WDDM. Cursor was already resident during the audit (about 190–220 MiB used; process memory was reported as N/A under WDDM shared accounting).
- Free memory at audit time was **7768 MiB**. A training run that peaks near 7.5 GB can still OOM once the desktop compositor and CUDA allocator fragmentation are included.
- The 55 W power cap limits throughput. A short QLoRA run is realistic. Long pretraining-style jobs are not.
- Host RAM is 16 GB. Optimizer state is small for LoRA, but the loader materializes shards in system memory before quantization. Swapping to the page file is survivable and slow. It is not a reason to move training to the CPU.

Configured behavior when a run does not fit:

- Lower the sequence length (1024 → 512 → 384).
- Keep the batch size at 1.
- Keep gradient checkpointing on.
- Use gradient accumulation instead of a larger batch.
- Stay on 4-bit NF4 with bf16 compute.
- Do not silently move the training loop to CPU. If free VRAM before load is under 4500 MiB, training stops with an explicit error.

Inference and training are sequential. This process will not claim they can run at the same time.

## Recommended installation environment

- Windows 11 native virtualenv.
- Interpreter: Python 3.11.9.
- Location: `local-continual-learning\.venv`.
- PyTorch from the CUDA 12.8 wheel index: `pip install torch --index-url https://download.pytorch.org/whl/cu128`.
- Then Transformers, PEFT, TRL, Accelerate, bitsandbytes, Datasets, FastAPI.
- Device map pinned to GPU 0. No CPU offload during training.
- Service bind address: `127.0.0.1` only.

PyTorch was not installed at audit time. Phase 1 has to prove `torch.cuda.is_available()` is true before any model download.

## Supported model sizes

Estimates are for this GPU, one sequence, gradient checkpointing, and no second full model resident.

| Workload | 1B–1.7B | 3B | 4B | 7B+ |
| --- | --- | --- | --- | --- |
| 4-bit inference, short context | Comfortable | Comfortable (about 2–3 GB weights) | Likely, about 3–4 GB | Short context only, little headroom |
| bf16 inference | Comfortable | Tight (weights alone near 6 GB) | Does not fit | Does not fit |
| QLoRA, batch 1, seq 512–1024, rank 8 | Comfortable | Fits with headroom as the primary target | Marginal. Published 2K-token estimates are about 6.3–7.5 GB before WDDM overhead | Not feasible on 8 GB |
| bf16 LoRA or full fine-tune | LoRA maybe | No | No | No |

## Recommended quantization

**4-bit NF4, double quantization, bfloat16 compute (QLoRA).**

bf16 weights for a 3B model consume almost the entire card and leave no room for activations or LoRA optimizer state. 8-bit is safer than bf16 and still worse than 4-bit for training headroom. 4-bit NF4 is the method this VRAM budget can actually train.

## Base model decision

**Selected model: `Qwen/Qwen2.5-3B-Instruct`.**

| Criterion | Decision |
| --- | --- |
| Parameters | 3.09B (about 2.77B non-embedding) |
| License | Apache 2.0. Not gated. No Hugging Face token |
| Architecture | Qwen2 causal LM. In current Transformers. `trust_remote_code: false` |
| PEFT | Standard attention and MLP linears (`q/k/v/o_proj`, `gate/up/down_proj`) |
| 4-bit | NF4 via bitsandbytes |
| VRAM | 4-bit inference and rank-8 QLoRA at sequence 512–1024 are inside 8 GB with headroom. A 4B QLoRA run is not |
| Context | 32,768 native. Training and serving cap this well below that |
| Instruction tuning | Instruct model with a built-in chat template |
| SFT | Chat-template text is valid supervised fine-tuning input |
| Download size | One bf16 snapshot, about 6 GB. Disk budget allows it. A second large model will not be downloaded |

`Qwen3-4B` is a stronger instruct model and its QLoRA footprint is often quoted near 6.3 GB at 2048 tokens. On this WDDM laptop, with about 7.7 GB free before load and a 55 W cap, that margin is too small for the first system that has to finish a real training step. It stays a later option if 3B training peaks under about 6 GB and a larger model is still wanted. Gemma models were not selected: the Qwen 3B checkpoint is a better fit for PEFT, the license is simpler, and the weights are smaller.

The base weights stay frozen. Only LoRA adapters are written under `models/adapters/`.

## Training feasibility

A real QLoRA step is feasible if Phase 1 confirms CUDA PyTorch and bitsandbytes.

Starting configuration, to be lowered automatically if the live allocator reports pressure:

- Method: QLoRA, frozen 4-bit base
- Batch size: 1
- Gradient accumulation: 4 in normal runs, reduced to 1 when the dataset is smaller than the accumulation window
- Learning rate: 1e-4
- LoRA rank / alpha / dropout: 8 / 16 / 0.05
- Gradient checkpointing: on
- Sequence length: 512 for training, hard cap 1024
- Epochs: 1
- Optimizer: 8-bit paged AdamW when bitsandbytes provides it

Expected peak for this 3B setup is roughly 5–7 GB. That has not been measured yet. The training report will replace this estimate with `torch.cuda.max_memory_allocated`.

## Known limitations

- 8 GB VRAM and WDDM display overhead rule out 7B training and make 4B QLoRA a poor default.
- 16 GB system RAM can page during load. The first load may look stalled while the page file absorbs the shard cache.
- 55 W TGP makes even a small adapter run take minutes, not seconds.
- No CUDA toolkit is installed. Source builds of bitsandbytes or FlashAttention are out of scope.
- WSL2 GPU passthrough is not set up, and no general-purpose Linux distro is installed.
- Simultaneous inference and training will not be attempted.
- CPU training is not a fallback path.
- Adapter weights, private conversations, and the Hugging Face cache must stay out of git.
