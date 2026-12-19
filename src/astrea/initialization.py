import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from .remote import require_remote

def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()

def initialize_debug(config_path, seed=2026):
    device = require_remote()
    import torch
    from .configuration_astrea import AstreaConfig
    from .modeling_astrea import AstreaForCausalLM
    config = AstreaConfig.from_json_file(config_path)
    from .parameter_count import count_config
    if count_config(config)["total_parameters"] > 100_000_000:
        raise ValueError("Debug model exceeds 100M parameters")
    torch.manual_seed(seed)
    with torch.device(device):
        model = AstreaForCausalLM(config)
    return model.eval()

def export_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validated", action="store_true", help="Founder confirms remote debug validation")
    args = parser.parse_args()
    device = require_remote()
    if not args.validated:
        raise RuntimeError("Remote debug validation approval required")
    import torch
    from safetensors.torch import save_file
    from safetensors import safe_open
    from .configuration_astrea import AstreaConfig
    from .modeling_astrea import AstreaForCausalLM
    from .parameter_count import count_config
    config = AstreaConfig.from_json_file(args.config)
    report = count_config(config)
    if not 63_000_000_000 <= report["total_parameters"] <= 65_000_000_000 or not 7_000_000_000 <= report["active_parameters_per_token"] <= 9_000_000_000:
        raise ValueError("R1 parameter targets not met")
    with torch.device("meta"):
        model = AstreaForCausalLM(config)
    params = list(model.named_parameters())
    if sum(p.numel() for _, p in params) != report["total_parameters"]:
        raise RuntimeError("Parameter accounting mismatch")
    limit = 4_000_000_000 - 1_000_000
    groups, group, size = [], [], 0
    for name, p in params:
        n = p.numel() * 2
        if n > limit:
            raise RuntimeError(f"Tensor exceeds shard limit: {name}")
        if group and size + n > limit:
            groups.append(group)
            group, size = [], 0
        group.append((name, p))
        size += n
    if group:
        groups.append(group)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "initialization_manifest.json"
    source_hashes = {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}
    identity = {"seed": args.seed, "config_sha256": digest(Path(args.config)), "source_hashes": source_hashes, "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device), "dtype": "bfloat16"}
    if args.resume:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["identity"] != identity:
            raise RuntimeError("Resume identity mismatch")
    else:
        if any(output.iterdir()):
            raise RuntimeError("Output must be empty; use --resume for existing export")
        manifest = {"identity": identity, "status": "initializing", "completed": {}}
        atomic_json(manifest_path, manifest)
    total = report["total_parameters"] * 2
    remaining = sum(p.numel()*2 for i,g in enumerate(groups,1) if f"model-{i:05d}-of-{len(groups):05d}.safetensors" not in manifest["completed"] for _,p in g)
    if shutil.disk_usage(output).free < remaining + 4_000_000_000:
        raise RuntimeError("Insufficient disk space")
    if os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") < 8 * 2**30:
        raise RuntimeError("Insufficient available host RAM")
    weight_map = {}
    for i, group in enumerate(groups, 1):
        filename = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        path = output / filename
        expected = {name: tuple(p.shape) for name,p in group}
        if filename in manifest["completed"]:
            if digest(path) != manifest["completed"][filename]:
                raise RuntimeError(f"Corrupt shard: {filename}")
        else:
            tensors = {}
            for name, p in group:
                generator = torch.Generator(device=device)
                seed = int.from_bytes(hashlib.sha256(f"{args.seed}:{name}".encode()).digest()[:8], "little")
                generator.manual_seed(seed)
                t = torch.empty(p.shape, dtype=torch.bfloat16, device=device)
                if name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                    t.fill_(1)
                else:
                    t.normal_(0, 0.02, generator=generator)
                tensors[name] = t.cpu()
                del t
            tmp = path.with_suffix(".tmp")
            save_file(tensors, str(tmp), metadata={"format": "pt"})
            del tensors
            if tmp.stat().st_size > 4_000_000_000:
                raise RuntimeError("Shard exceeds size limit")
            os.replace(tmp, path)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            if set(f.keys()) != set(expected):
                raise RuntimeError(f"Shard keys mismatch: {filename}")
            for name, shape in expected.items():
                view = f.get_slice(name)
                if tuple(view.get_shape()) != shape or view.get_dtype() != "BF16":
                    raise RuntimeError(f"Invalid tensor: {name}")
        manifest["completed"][filename] = digest(path)
        atomic_json(manifest_path, manifest)
        weight_map.update({name: filename for name in expected})
        print(f"Verified shard {i}/{len(groups)}", flush=True)
    config.use_cache = False
    config.auto_map = {"AutoConfig": "configuration_astrea.AstreaConfig", "AutoModelForCausalLM": "modeling_astrea.AstreaForCausalLM"}
    config.save_pretrained(output)
    for p in Path(__file__).parent.glob("*.py"):
        if p.name != "__init__.py":
            shutil.copyfile(p, output / p.name)
    atomic_json(output / "model.safetensors.index.json", {"metadata": {"total_size": total}, "weight_map": weight_map})
    atomic_json(output / "parameter_report.json", report)
    (output / "checksums.sha256").write_text("".join(f"{h}  {n}\n" for n,h in sorted(manifest["completed"].items())), encoding="utf-8")
    manifest["status"] = "weights_exported_verified"
    manifest["tied_weights"] = {"lm_head.weight": "model.embed_tokens.weight"} if config.tie_word_embeddings else {}
    atomic_json(manifest_path, manifest)

