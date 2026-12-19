import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from astrea.configuration_astrea import AstreaConfig
from astrea.parameter_count import count_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = AstreaConfig.from_json_file(args.config)
    report = count_config(config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(output)
    manifest = {
        "model": "NULLXES ASTREA 64B-A8B - R1",
        "seed": args.seed,
        "resume": args.resume,
        "parameters": report,
        "status": "prepared_not_initialized",
        "warning": "Full 64B initialization is intentionally not executed.",
    }
    (output / "initialization_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
