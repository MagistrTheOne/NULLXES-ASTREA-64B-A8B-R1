import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from astrea.configuration_astrea import AstreaConfig


def main():
    for name in ("astrea_debug.json", "astrea_r1.json"):
        path = Path(__file__).resolve().parents[1] / "configs" / name
        config = AstreaConfig.from_json_file(str(path))
        if config.hidden_size != config.num_attention_heads * config.head_dim:
            raise ValueError(f"{name}: invalid attention dimensions")
        if config.num_attention_heads % config.num_key_value_heads != 0:
            raise ValueError(f"{name}: num_attention_heads must be divisible by num_key_value_heads")
        print(json.dumps({"config": name, "model_type": config.model_type, "valid": True}))


if __name__ == "__main__":
    main()
