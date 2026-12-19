import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from .configuration_astrea import AstreaConfig
from .modeling_astrea import AstreaForCausalLM


def initialize_debug(config_path: str, seed: int = 2026):
    config = AstreaConfig.from_json_file(config_path)
    torch.manual_seed(seed)
    model = AstreaForCausalLM(config)
    model.train(False)
    return model


def export_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    config = AstreaConfig.from_json_file(args.config)
    torch.manual_seed(args.seed)
    model = AstreaForCausalLM(config)
    model.train(False)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(output)

    bf16_state = {
        name: tensor.to(dtype=torch.bfloat16)
        for name, tensor in model.state_dict().items()
    }
    shard_path = output / "model.safetensors"
    save_file(bf16_state, shard_path)

    digest = hashlib.sha256(shard_path.read_bytes()).hexdigest()
    weight_map = {name: shard_path.name for name in bf16_state}
    index = {
        "metadata": {
            "total_size": shard_path.stat().st_size,
            "format": "pt",
        },
        "weight_map": weight_map,
    }
    (output / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )
    (output / "checksums.sha256").write_text(
        f"{digest}  {shard_path.name}\n", encoding="utf-8"
    )
