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
        num_active_routed_experts=5,
        num_shared_experts=1,
        expert_intermediate_size=1920,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        qk_norm=True,
        rope_scale=1.0,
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
        use_cache=False,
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
        self.qk_norm = qk_norm
        self.rope_scale = rope_scale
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

        self.recurrent_reasoning.setdefault('iteration_conditioning', True)
        self.recurrent_reasoning.setdefault('variable_depth_training', False)
        self.validate()

    def validate(self):
        for name in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
                     "num_key_value_heads", "head_dim", "max_position_embeddings",
                     "initial_context_length", "num_routed_experts", "num_active_routed_experts",
                     "expert_intermediate_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid {name}")
        if self.hidden_size != self.num_attention_heads * self.head_dim or self.head_dim % 2:
            raise ValueError("Invalid attention dimensions")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Invalid GQA ratio")
        if self.num_active_routed_experts > self.num_routed_experts or self.num_shared_experts < 0:
            raise ValueError("Invalid expert counts")
        if self.initial_context_length > self.max_position_embeddings:
            raise ValueError("Invalid context length")
        if self.rms_norm_eps <= 0 or self.rope_theta <= 0 or self.rope_scale < 1:
            raise ValueError("Invalid normalization or RoPE")
        for name in ("attention_dropout", "hidden_dropout", "router_jitter"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"Invalid {name}")
        for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
            if not 0 <= getattr(self, name) < self.vocab_size:
                raise ValueError(f"Invalid {name}")
        r = self.recurrent_reasoning
        if not 0 <= r["start_layer"] <= r["end_layer"] == self.num_hidden_layers - 1:
            raise ValueError("Recurrent block must be a decoder suffix")
        if not 1 <= r["min_iterations"] <= r["default_iterations"] <= r["max_iterations"] <= 8:
            raise ValueError("Invalid recurrence budget")
        if r["adaptive_halting"] or not r["share_parameters"]:
            raise ValueError("Only fixed shared recurrence is implemented")
        if self.cognitive_state["enabled"]:
            raise ValueError("Cognitive state integration is not implemented")
