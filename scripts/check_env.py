"""Fail if this environment is not the CUDA build of PyTorch."""

from __future__ import annotations

import importlib


def main() -> None:
    torch = importlib.import_module("torch")
    print(f"torch {torch.__version__}")
    print(f"cuda {torch.version.cuda}")
    print(f"available {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Refusing a CPU-only environment.")
    if "+cu" not in torch.__version__ and not str(torch.version.cuda).startswith("12"):
        raise SystemExit(f"Unexpected PyTorch build: {torch.__version__} cuda={torch.version.cuda}")
    print(f"gpu {torch.cuda.get_device_name(0)}")
    print(f"bf16 {torch.cuda.is_bf16_supported()}")
    for name in ("transformers", "peft", "trl", "accelerate", "bitsandbytes", "datasets", "fastapi"):
        module = importlib.import_module(name)
        print(f"{name} {getattr(module, '__version__', 'unknown')}")
    bitsandbytes = importlib.import_module("bitsandbytes")
    import torch as torch_module
    from transformers import BitsAndBytesConfig

    _ = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch_module.bfloat16)
    print(f"bitsandbytes import ok {bitsandbytes.__version__}")


if __name__ == "__main__":
    main()
