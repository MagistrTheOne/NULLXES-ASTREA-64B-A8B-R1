from transformers import PretrainedConfig


class AstreaConfig(PretrainedConfig):
    model_type = "astrea"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=131072,
        hidden_size=4096,
        intermediate_size=16384,
        num_hidden_layers=40,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        initial_context_length=4096,
        num_routed_experts=64,
        num_active_routed_experts=4,
        num_shared_experts=1,
        expert_intermediate_size=1920,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        router_jitter=0.0,
        router_z_loss_coef=0.001,
        router_aux_loss_coef=0.001,
        tie_word_embeddings=True,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        recurrent_reasoning=None,
        cognitive_state=None,
        use_cache=True,
        torch_dtype="bfloat16",
        **kwargs,
    ):
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.initial_context_length = initial_context_length
        self.num_routed_experts = num_routed_experts
        self.num_active_routed_experts = num_active_routed_experts
        self.num_shared_experts = num_shared_experts
        self.expert_intermediate_size = expert_intermediate_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.attention_dropout = attention_dropout
        self.hidden_dropout = hidden_dropout
        self.router_jitter = router_jitter
        self.router_z_loss_coef = router_z_loss_coef
        self.router_aux_loss_coef = router_aux_loss_coef
        self.use_cache = use_cache
        self.torch_dtype = torch_dtype
        self.recurrent_reasoning = {
            "enabled": True,
            "start_layer": max(0, num_hidden_layers - 8),
            "end_layer": num_hidden_layers - 1,
            "min_iterations": 1,
            "max_iterations": 8,
            "default_iterations": 1,
            "adaptive_halting": False,
            "share_parameters": True,
        } if recurrent_reasoning is None else dict(recurrent_reasoning)
        self.cognitive_state = {
            "enabled": False,
            "state_size": hidden_size,
            "session_isolation": True,
        } if cognitive_state is None else dict(cognitive_state)
