import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from astrea.initialization import initialize_debug


def main():
    root = Path(__file__).resolve().parents[1]
    model = initialize_debug(str(root / "configs" / "astrea_debug.json"))
    report = {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "model_type": model.config.model_type,
        "dtype": str(next(model.parameters()).dtype),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
