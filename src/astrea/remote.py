import os
import sys

def require_remote():
    if os.environ.get("ASTREA_REMOTE_AUTHORIZED") != "1" or sys.platform != "linux":
        raise RuntimeError("Explicit authorization on remote Linux GPU infrastructure required")
    import torch
    import transformers
    import safetensors
    import tokenizers
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("CUDA required")
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    name = p.name.upper()
    if not (("A100" in name and p.total_memory >= 79 * 2**30) or
            ("RTX PRO 6000" in name and "BLACKWELL" in name and p.total_memory >= 94 * 2**30)):
        raise RuntimeError(f"Unauthorized GPU: {p.name}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 required")
    if torch.cuda.mem_get_info()[0] < 4 * 2**30:
        raise RuntimeError("Insufficient free GPU memory")
    return torch.device("cuda", torch.cuda.current_device())
