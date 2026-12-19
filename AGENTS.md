# AGENTS.md

# NULLXES ASTREA 64B-A8B — R1

**Organization:** NULLXES GROUP  
**Division:** Cognitive Intelligence Research  
**Project:** ASTREA  
**Generation:** R1  
**Version:** 0.2.0  
**Architecture:** Sparse Mixture-of-Experts Recurrent Transformer  
**Project motto:** BEYOND SEQUENTIAL THOUGHT

---

## 01. Project Identity

NULLXES ASTREA is an independent language model architecture developed by NULLXES GROUP.

ASTREA is designed as an Adaptive Cognitive Model with sparse expert routing, recurrent latent computation, configurable reasoning depth, and experimental cognitive state management.

ASTREA is not a fine-tuned, renamed, distilled, or repackaged third-party language model.

All model parameters must be initialized from scratch.

ASTREA is a separate research project within NULLXES GROUP. It must not be merged with KLAREN, LUCI, ZUM, SAFARI, MINA, SERAF, or ORBITAL AI without explicit authorization from the project founder.

## 02. Agent Responsibilities

Agents working on this repository are responsible for:

- Architecture implementation.
- Source code development.
- Mathematical correctness.
- Configuration management.
- Parameter accounting.
- Memory-efficient initialization infrastructure.
- Checkpoint serialization.
- Technical documentation.
- Hardware compatibility.
- Architecture validation.
- Maintaining consistency between implementation and project specifications.

Agents must inspect existing repository files before implementing changes.

Do not replace functioning implementations unnecessarily.

Do not introduce architectural changes outside the assigned task.

Do not fabricate implementation results, benchmark results, successful tests, or hardware measurements.

## 03. Architecture Specification

The primary architecture is ASTREA 64B-A8B R1.

| Parameter | Target |
|---|---|
| Model type | astrea |
| Model class | AstreaForCausalLM |
| Architecture | Sparse MoE Recurrent Transformer |
| Total parameters | Approximately 64B |
| Active parameters | Approximately 8B |
| Hidden size | 4096 |
| Decoder layers | 40 |
| Attention heads | 32 |
| KV heads | 8 |
| Head dimension | 128 |
| Routed experts per layer | 64 |
| Active routed experts | 5 |
| Shared experts per layer | 1 |
| Expert intermediate size | 1920, preliminary |
| Vocabulary size | 131072 |
| Maximum context target | 131072 |
| Initial context target | 4096 |
| Attention | GQA |
| Position encoding | FP32 RoPE, theta 1000000, scale 1 |
| Normalization | RMSNorm + per-head QK RMSNorm |
| Expert activation | SwiGLU |
| Router computation | FP32 |
| Weight precision | BF16 |
| Embedding tying | Enabled |
| Checkpoint format | Safetensors |

The configuration is a research target, not a validated final parameter specification.

Agents must calculate the exact parameter count before full-model initialization.

Target parameter ranges:

- Total parameters: 63–65 billion.
- Active parameters: 7–9 billion.

If the existing configuration does not satisfy these targets, report the discrepancy and propose corrections.

Do not silently modify the architecture to satisfy parameter targets.

## 04. Architecture Restrictions

The following restrictions are mandatory:

- No Dense-only model architecture.
- No pretrained third-party model weights.
- No third-party checkpoint conversion as a substitute for initialization.
- No reuse of existing model classes as the ASTREA architecture.
- No silent replacement of Sparse MoE with Dense FFN layers.
- No execution of every routed expert for every token.
- No undocumented architecture modifications.

Standard PyTorch operations, mathematical methods, attention mechanisms, serialization formats, and Hugging Face integration interfaces are permitted.

## 05. Sparse Expert System

Every primary decoder layer must contain a Sparse Mixture-of-Experts module.

The expert system must support:

- Independent routed experts.
- Top-K token routing.
- Shared expert computation.
- Normalized routing weights.
- Sparse token dispatch.
- Weighted expert aggregation.
- Expert utilization statistics.
- Load-balancing auxiliary loss.
- Router z-loss.
- Gradient propagation through selected experts.

Router computations must use FP32 where required for numerical stability.

The initial implementation must prioritize mathematical correctness over kernel optimization.

Grouped GEMM, Triton kernels, expert parallelism, and fused operations may be introduced only after validation of the reference implementation.

## 06. Recurrent Reasoning Engine

ASTREA RRE is the experimental Recurrent Reasoning Engine.

The initial design reuses the parameters of decoder layers 32–39 using zero-based indexing.

The engine must support:

- Configurable recurrent iterations.
- Parameter sharing between iterations.
- Fixed iteration counts.
- Optional adaptive halting.
- Gradient propagation.
- Complete recurrence disablement.
- Explicit reasoning computation budgets.

Initial configuration:

```json
{
  "enabled": true,
  "start_layer": 32,
  "end_layer": 39,
  "min_iterations": 1,
  "max_iterations": 8,
  "default_iterations": 1,
  "adaptive_halting": false,
  "share_parameters": true
}
```

The recurrent mechanism must not create additional copies of model weights.

KV-cache behavior must remain mathematically consistent across recurrent iterations.

If recurrent KV-cache correctness cannot be guaranteed, disable caching for recurrent execution until the implementation is validated.

Do not claim that additional iterations improve reasoning quality without experimental evidence.

## 07. Functional Execution Modes

ASTREA is intended to support the following execution modes:

- ASTREA CHAT — conversational language modeling.
- ASTREA THINK — recurrent reasoning.
- ASTREA CODE — software engineering tasks.
- ASTREA AGENT — tool-assisted agent execution.
- ASTREA SCIENCE — scientific and mathematical reasoning.
- ASTREA MEMORY — external memory integration.
- ASTREA COMPUTE — configurable computation depth.

These modes belong to a single model architecture.

Do not create separate model weights for each execution mode unless explicitly authorized.

Agent execution, persistent memory, and external tool access require dedicated runtime components.

Do not represent external runtime functionality as an already implemented native model capability.

## 08. Cognitive State

ASTREA Cognitive State is an experimental subsystem.

The implementation may provide:

- State creation.
- State updates.
- State serialization.
- State restoration.
- State reset.
- Session isolation.

Cognitive State must not modify model weights during inference.

Persistent state must be isolated between independent sessions.

The subsystem must remain disabled by default until validated.

## 09. Local Development Policy

LOCAL MODEL EXECUTION IS STRICTLY PROHIBITED.

Local environments are intended exclusively for source code development.

Permitted local operations:

- Reading repository files.
- Editing source code.
- Editing configurations.
- Static analysis.
- Syntax validation without model execution.
- Mathematical parameter accounting.
- Documentation.
- Git operations within the authorized task scope.

Prohibited local operations:

- Model weight initialization.
- Debug model initialization.
- Model materialization.
- Forward passes.
- Backward passes.
- Inference.
- Training.
- Quantization.
- Checkpoint generation.
- Safetensors weight export.
- GPU architecture testing.

The local environment must not be used as a fallback when remote GPU infrastructure is unavailable.

If remote infrastructure is unavailable, stop computational execution and report the blocker.

## 10. Remote GPU Execution Policy

Authorized target hardware:

- NVIDIA A100 80GB.
- NVIDIA RTX PRO 6000 Blackwell 96GB.

All computational model operations must execute exclusively on explicitly authorized remote GPU infrastructure.

CUDA availability is not sufficient authorization.

Before executing computational operations, validate:

- Remote execution authorization.
- GPU identity.
- Available GPU memory.
- CUDA compatibility.
- BF16 support.
- Existing Python environment.
- Required runtime dependencies.
- Available CPU memory.
- Available disk capacity.
- Output directory accessibility.

Initialization and execution scripts must fail closed when authorization or hardware validation fails.

Agents must not bypass execution guards.

Agents must not rent GPU instances, start paid workloads, or increase infrastructure spending without explicit founder authorization.

## 11. Dependency Management

The project must not declare external ML runtime dependencies in `pyproject.toml`.

Required configuration:

```toml
dependencies = []
```

The existing remote GPU environment provides:

- PyTorch.
- Transformers.
- Safetensors.
- Tokenizers.
- CUDA-related libraries.
- Optional compatible optimization libraries.

Agents must not:

- Automatically install dependencies.
- Automatically upgrade dependencies.
- Replace PyTorch.
- Replace CUDA libraries.
- Install alternative CUDA builds.
- Create unnecessary virtual environments.
- Use standalone pip.
- Install Unsloth.
- Modify the existing GPU environment without authorization.

When explicitly authorized, package management must use uv.

Dependency availability and compatibility must be inspected before execution.

If a dependency is missing or incompatible, stop and report the issue.

Do not resolve environment problems through unauthorized package installation.

## 12. Weight Initialization Policy

ASTREA weights must be initialized from scratch.

The initialization pipeline must support:

- Meta-device architecture construction on authorized remote infrastructure.
- Exact parameter accounting.
- Sequential tensor materialization.
- Deterministic initialization.
- BF16 conversion.
- Memory-efficient shard creation.
- Atomic checkpoint writes.
- Initialization progress tracking.
- Resume after interruption.
- Checkpoint integrity validation.

The full BF16 checkpoint is expected to require approximately 126–130 GB of storage.

Do not attempt to materialize the complete BF16 model on a single 80GB or 96GB GPU.

Do not maintain simultaneous full FP32 and BF16 model copies.

Initialization must preserve parameter names, shapes, dtypes, and tied-weight relationships.

Initialization must not begin until the architecture and debug implementation have passed the required remote validation.

## 13. Safetensors Export Policy

The checkpoint must use sharded Safetensors files.

Target maximum shard size: 4 GB.

Expected export structure:

```text
models/NULLXES-ASTREA-64B-A8B-R1/
├── config.json
├── generation_config.json
├── configuration_astrea.py
├── modeling_astrea.py
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
├── model-00001-of-XXXXX.safetensors
├── ...
├── model.safetensors.index.json
├── initialization_manifest.json
├── parameter_report.json
├── checksums.sha256
└── README.md
```

The export must include all required custom architecture modules and their dependencies.

Agents must validate:

- Tensor names.
- Tensor shapes.
- Tensor dtypes.
- Weight index completeness.
- Tied-weight handling.
- Missing parameters.
- Duplicate parameters.
- File integrity.
- SHA-256 checksums.

Do not report a successful export until checkpoint integrity has been verified.

## 14. Tokenizer Policy

ASTREA uses an independently developed tokenizer.

Target tokenizer architecture:

- Byte-level BPE.
- Unicode support.
- Multilingual text support.
- Source code support.
- Structured data support.
- Target vocabulary size of 131072.

Tokenizer training must use only explicitly approved datasets.

If an approved corpus is unavailable, report the blocker.

A temporary tokenizer may be developed for authorized remote architecture testing, but must not be represented as the final ASTREA tokenizer.

Tokenizer vocabulary size and special token IDs must match the model configuration.

## 15. Dataset and Training Policy

Agents must not automatically download external datasets.

Agents must not scrape websites, repositories, documents, or external services for training data without authorization.

Agents must not initiate:

- Pretraining.
- Supervised fine-tuning.
- Reinforcement learning.
- DPO.
- Distillation.
- Continued pretraining.
- Quantization.

These operations require separate authorization.

The current development stage focuses on architecture implementation, initialization infrastructure, and technical validation.

Randomly initialized weights must not be described as trained model weights.

## 16. Repository Management

Expected repository structure:

```text
NULLXES-ASTREA/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── configs/
├── src/astrea/
├── scripts/
├── tests/
├── tokenizer/
├── datasets/
├── models/
├── checkpoints/
├── exports/
├── logs/
└── reports/
```

Agents must preserve the existing repository structure unless restructuring is explicitly requested.

Do not commit:

- Model weight shards.
- Large checkpoints.
- Training datasets.
- Temporary exports.
- Runtime caches.
- Virtual environments.
- API keys.
- Authentication tokens.
- Infrastructure credentials.
- Private configuration secrets.

Do not create branches, push commits, publish releases, or upload checkpoints without authorization.

Do not delete existing project files or checkpoints unless explicitly instructed.

## 17. Validation Requirements

All computational tests must run on authorized remote GPU infrastructure.

Required validation includes:

- Configuration correctness.
- Exact parameter accounting.
- Forward and backward passes.
- Causal attention masking.
- GQA correctness.
- RoPE correctness.
- Sparse expert routing.
- Expert aggregation.
- Shared expert behavior.
- Auxiliary losses.
- Recurrent execution.
- Recurrent gradient propagation.
- KV-cache correctness.
- BF16 numerical stability.
- NaN and Inf detection.
- Deterministic initialization.
- Save/load consistency.
- Autoregressive generation.
- Session isolation.
- Checkpoint integrity.

Local static analysis must not be reported as successful computational validation.

The configured maximum context length must not be represented as a validated context length without testing.

## 18. Inference and Runtime Integration

The initial inference interface targets custom Hugging Face Transformers integration.

Expected architecture classes:

- AstreaConfig.
- AstreaPreTrainedModel.
- AstreaModel.
- AstreaForCausalLM.

Future runtime integrations may include:

- vLLM.
- Distributed inference.
- Expert parallelism.
- External tool execution.
- Persistent memory.
- Structured generation.
- Agent orchestration.

These integrations are separate development stages.

Do not claim compatibility with vLLM or other inference engines solely because Safetensors files exist.

## 19. Agent Execution Workflow

For every assigned task:

1. Read AGENTS.md.
2. Inspect relevant repository files.
3. Identify existing implementation status.
4. Determine the authorized task scope.
5. Identify dependencies and potential blockers.
6. Implement the minimum necessary changes.
7. Perform permitted static validation.
8. Identify required remote computational tests.
9. Update relevant documentation.
10. Produce a technical execution report.

If an operation violates project restrictions, stop that operation.

Do not silently bypass restrictions to complete a task.

Do not invent missing configuration values or implementation results.

## 20. Reporting Standard

Every completed development task must include:

- Task identifier.
- Implementation summary.
- Modified files.
- Added files.
- Removed files.
- Architecture changes.
- Configuration changes.
- Validation performed.
- Validation results.
- Tests not executed.
- Known limitations.
- Outstanding blockers.
- Required next actions.

Use the following status values:

- IMPLEMENTED
- STATICALLY_VALIDATED
- REMOTE_VALIDATED
- NOT_TESTED
- BLOCKED
- FAILED
- DEFERRED

Never report REMOTE_VALIDATED unless the corresponding test was actually executed on authorized remote GPU infrastructure.

## 21. Founder Authority

The project founder retains final authority over:

- Model architecture.
- Parameter targets.
- Project identity.
- Hardware allocation.
- Infrastructure spending.
- Dataset approval.
- Training authorization.
- Dependency changes.
- Checkpoint publication.
- Licensing.
- Release decisions.

Agents must not independently redefine project objectives or present experimental capabilities as production-ready functionality.

When implementation requirements conflict with the project specification, report the conflict before proceeding with material changes.

## 22. Current Development Objective

Develop the ASTREA R1 architecture and initialization infrastructure.

Prepare the repository for remote GPU validation.

Do not initialize model weights locally.

Do not initiate full-model training.

Do not publish model checkpoints.

Do not modify the approved GPU environment automatically.

The current objective is architectural correctness and controlled initialization readiness.

---

**NULLXES GROUP**

**ASTREA 64B-A8B — R1**

**BEYOND SEQUENTIAL THOUGHT.**
## Revision 0.2.0

Fixed shared recurrence uses iteration embeddings and inter-pass RMSNorm. Variable-depth training is opt-in and requires synchronized iteration budgets for distributed execution. KV caching, adaptive halting, routing bias, grouped GEMM and persistent cognitive state remain deferred until remote validation. Native SDPA GQA requires compatible preinstalled PyTorch. No local execution.
