# NULLXES ASTREA 64B-A8B — R1

**NULLXES GROUP · Cognitive Intelligence Research**

**BEYOND SEQUENTIAL THOUGHT**

ASTREA R1 is a from-scratch sparse Mixture-of-Experts causal language model featuring an experimental recurrent reasoning architecture.

It is not based on pretrained weights, fine-tuned third-party checkpoints, or a renamed existing model architecture.

The repository provides model configuration, core architecture modules, parameter accounting, recurrent reasoning infrastructure, initialization utilities, and Safetensors export infrastructure.

## Dependency Management

The project does not declare external runtime dependencies in `pyproject.toml`.

PyTorch, Transformers, Safetensors, Tokenizers, and CUDA-related libraries must be provided by the existing remote GPU environment.

- Automatic dependency installation is prohibited.
- Automatic dependency upgrades or replacements are prohibited.
- Existing PyTorch and CUDA configurations must remain unchanged.
- Environment compatibility must be validated before execution.
- Package management, when explicitly authorized, must use `uv`.

If required dependencies are missing or incompatible, execution must stop and report the issue.

## Hardware Requirements

Supported target environments:

- NVIDIA A100 80GB.
- NVIDIA RTX PRO 6000 Blackwell 96GB.

Full-model initialization must use memory-efficient tensor materialization and sequential Safetensors shard export.

## Local Development Policy

Local development is strictly limited to:

- Source code development.
- Architecture design.
- Configuration management.
- Static analysis.
- Mathematical parameter accounting.
- Documentation.

Local model weight initialization is prohibited, including debug configurations.

Local forward passes, backward passes, training, inference, and checkpoint generation are prohibited.

## Remote GPU Execution

All model initialization, computational validation, training, inference, and checkpoint export operations must run exclusively on authorized remote GPU infrastructure.

CUDA availability alone does not constitute authorization.

Execution scripts must enforce remote environment authorization and hardware validation before allocating model weights.

## Model Weights

ASTREA R1 weights must be initialized from scratch.

No third-party pretrained checkpoints are permitted.

The target checkpoint format is sharded BF16 Safetensors with a complete weight index, initialization manifest, parameter report, and integrity checksums.

## Development Status

**Generation:** R1  
**Version:** 0.2.0  
**Architecture:** Sparse MoE Recurrent Transformer  
**Target parameters:** 64B total / approximately 8B active  
**Checkpoint status:** Not initialized  
**Training status:** Not started

Architecture capabilities remain subject to remote GPU validation.

---

**NULLXES GROUP — ASTREA R1**

**BEYOND SEQUENTIAL THOUGHT.**

## Implementation limitations

The streaming exporter and remote authorization guard are implemented but not GPU-validated. The authorization environment variable ASTREA_REMOTE_AUTHORIZED=1 is an operator attestation, not proof of cloud hosting. Full export also requires explicit --validated approval. KV caching, adaptive halting, cognitive state integration and vLLM integration are deferred. Exported weights are not a complete tokenizer-ready release. No initialization or training has been performed.

## Architecture revision 0.2.0

Top-5 of 64 routed experts plus one shared expert per layer; QK RMSNorm; native SDPA GQA; FP32 RoPE with theta 1000000 and configurable linear scaling; iteration-conditioned recurrent suffix with inter-pass RMSNorm and opt-in variable-depth training. All changes are unvalidated on GPU. Long context remains a target, not a benchmark result.
