import json
import shutil
import sys


def main():
    report = {
        "python": sys.version,
        "python_executable": sys.executable,
        "uv_available": shutil.which("uv") is not None,
    }

    try:
        import torch

        report.update(
            {
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
                "gpu_count": torch.cuda.device_count(),
                "gpu_names": [
                    torch.cuda.get_device_name(index)
                    for index in range(torch.cuda.device_count())
                ],
                "bf16_supported": torch.cuda.is_bf16_supported()
                if torch.cuda.is_available()
                else False,
            }
        )
    except ImportError:
        report["torch"] = "not-installed"

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
