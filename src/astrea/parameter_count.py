import json
from pathlib import Path


def count_config(config):
    h = config.hidden_size
    v = config.vocab_size
    l = config.num_hidden_layers
    heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    d = config.head_dim
    routed = config.num_routed_experts
    active = config.num_active_routed_experts
    shared = config.num_shared_experts
    expert_i = config.expert_intermediate_size

    embedding = v * h
    attention = 2 * h * heads * d + 2 * h * kv_heads * d
    norm = 2 * h + (2 * d if getattr(config, 'qk_norm', True) else 0)
    router = h * routed
    expert = 3 * h * expert_i
    routed_experts = routed * expert
    shared_experts = shared * expert
    lm_head = 0 if config.tie_word_embeddings else v * h
    final_norm = h
    per_layer = attention + norm + router + routed_experts + shared_experts
    r = config.recurrent_reasoning
    recurrent_params = (h + (r['max_iterations'] * h if r.get('iteration_conditioning', True) else 0)) if r['enabled'] else 0
    total = recurrent_params + embedding + l * per_layer + lm_head + final_norm

    active_attention = attention
    active_moe = router + active * expert + shared * expert
    active_per_layer = active_attention + active_moe + norm
    active = embedding + lm_head + final_norm + l * active_per_layer

    recurrent_iterations = config.recurrent_reasoning["default_iterations"]
    recurrent_active_extra = 0
    if config.recurrent_reasoning["enabled"]:
        recurrent_layers = (
            config.recurrent_reasoning["end_layer"]
            - config.recurrent_reasoning["start_layer"]
            + 1
        )
        recurrent_active_extra = (recurrent_layers * active_per_layer + h + (h if r.get('iteration_conditioning', True) else 0)) * max(0, recurrent_iterations - 1)

    return {
        "embedding_parameters": embedding,
        "lm_head_parameters": lm_head,
        "attention_parameters": l * attention,
        "normalization_parameters": l * norm + final_norm,
        "router_parameters": l * router,
        "routed_expert_parameters": l * routed_experts,
        "shared_expert_parameters": l * shared_experts,
        "recurrent_parameters": recurrent_params,
        "total_parameters": total,
        "active_parameters_per_token": active,
        "recurrent_active_parameters_extra": recurrent_active_extra,
        "active_parameters_with_default_recurrence": active + recurrent_active_extra,
    }


def main():
    import argparse
    from types import SimpleNamespace
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = SimpleNamespace(**json.loads(Path(args.config).read_text(encoding="utf-8")))
    print(json.dumps(count_config(config), indent=2))

if __name__ == "__main__":
    main()
