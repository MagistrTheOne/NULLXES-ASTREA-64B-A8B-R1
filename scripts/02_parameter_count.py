import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from astrea.configuration_astrea import AstreaConfig
from astrea.parameter_count import count_config


def main():
    root = Path(__file__).resolve().parents[1]
    for name in ("astrea_debug.json", "astrea_r1.json"):
        config = AstreaConfig.from_json_file(str(root / "configs" / name))
        report = count_config(config)
        print(json.dumps({"config": name, **report}, indent=2))


if __name__ == "__main__":
    main()
