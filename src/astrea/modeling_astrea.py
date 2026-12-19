import torch
from dataclasses import dataclass
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.generation import GenerationMixin
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast, BaseModelOutputWithPast

from .configuration_astrea import AstreaConfig
from .remote import require_remote

@dataclass
class AstreaCausalLMOutput(CausalLMOutputWithPast):
    aux_loss: torch.Tensor = None
    router_z_loss: torch.Tensor = None
    router_logits: tuple = None
    expert_utilization: tuple = None
from .attention import AstreaAttention
from .cache import AstreaCache
from .normalization import AstreaRMSNorm
from .moe import AstreaSparseMoE
from .recurrence import AstreaRecurrentBlock


class AstreaPreTrainedModel(PreTrainedModel):
    config_class = AstreaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)



class AstreaDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = AstreaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = AstreaAttention(config)
        self.post_attention_layernorm = AstreaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.moe = AstreaSparseMoE(config)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, cache = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache if use_cache else None,
            layer_idx=self.layer_idx,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, router_info = self.moe(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, cache if use_cache else None, router_info


class AstreaModel(AstreaPreTrainedModel):
    config_class = AstreaConfig

    def __init__(self, config):
        require_remote()
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [AstreaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = AstreaRMSNorm(config.hidden_size, config.rms_norm_eps)
        recurrent_config = config.recurrent_reasoning
        if recurrent_config["enabled"]:
            self.recurrent_block = AstreaRecurrentBlock(config)
        else:
            self.recurrent_block = None
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=None,
        recurrent_iterations=None,
        output_router_logits=False,
        inputs_embeds=None,
        **kwargs,
    ):
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Specify only input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        batch_size, seq_len, _ = hidden_states.shape
        recurrent_config = self.config.recurrent_reasoning
        recurrent_enabled = recurrent_config["enabled"]
        if recurrent_iterations is None:
            recurrent_iterations = recurrent_config["default_iterations"]
            if self.training and recurrent_enabled and recurrent_config["variable_depth_training"]:
                recurrent_iterations = int(torch.randint(recurrent_config["min_iterations"], recurrent_config["max_iterations"] + 1, (), device=hidden_states.device).item())
        if not recurrent_config["min_iterations"] <= recurrent_iterations <= recurrent_config["max_iterations"]:
            raise ValueError("Invalid recurrent iteration count")
        # Cache integration is deferred until generation and recurrence are validated.
        if past_key_values is not None:
            raise ValueError("ASTREA cache is not yet validated")
        use_cache = False
        cache = None
        if position_ids is None:
            if attention_mask is not None and attention_mask.ndim == 2:
                position_ids = attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
            else:
                position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape != (batch_size, seq_len):
                raise ValueError("Expected a batch-by-sequence padding mask")
            attention_mask = attention_mask[:, None, None, :].to(torch.bool)

        all_router_info = []
        for layer_idx, decoder_layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training:
                hidden_states, cache, router_info = checkpoint(
                    decoder_layer,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    cache,
                    use_cache,
                    use_reentrant=False,
                )
            else:
                hidden_states, cache, router_info = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    use_cache=use_cache,
                )
            if router_info:
                all_router_info.append({**router_info, 'iteration': 0, 'layer': layer_idx})

        if recurrent_enabled and recurrent_iterations > 1:
            recurrent_hidden, recurrent_info = self.recurrent_block(
                hidden_states,
                self.layers,
                iterations=recurrent_iterations - 1,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=None,
                use_cache=False,
            )
            hidden_states = recurrent_hidden
            all_router_info.extend(recurrent_info.get("recurrent_router_info", []))

        hidden_states = self.norm(hidden_states)
        router_logits = [info["router_logits"] for info in all_router_info] if output_router_logits else None
        aux_loss = sum(
            (info["aux_loss"] for info in all_router_info),
            torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype),
        )
        z_loss = sum(
            (info["z_loss"] for info in all_router_info),
            torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype),
        )

        utilization = tuple((info['iteration'], info['layer'], info['expert_utilization']) for info in all_router_info)
        aux_loss = aux_loss / len(all_router_info)
        z_loss = z_loss / len(all_router_info)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=cache if use_cache else None,
        ), aux_loss, z_loss, router_logits, utilization


class AstreaForCausalLM(AstreaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    config_class = AstreaConfig

    def __init__(self, config):
        require_remote()
        super().__init__(config)
        self.model = AstreaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=None,
        recurrent_iterations=None,
        labels=None,
        output_router_logits=False,
        inputs_embeds=None,
        **kwargs,
    ):
        model_output, aux_loss, z_loss, router_logits, utilization = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            recurrent_iterations=recurrent_iterations,
            output_router_logits=output_router_logits,
            inputs_embeds=inputs_embeds,
        )
        logits = self.lm_head(model_output.last_hidden_state)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            loss = loss + self.config.router_aux_loss_coef * aux_loss
            loss = loss + self.config.router_z_loss_coef * z_loss

        return AstreaCausalLMOutput(
            expert_utilization=utilization if output_router_logits else None,
            aux_loss=aux_loss,
            router_z_loss=z_loss,
            router_logits=tuple(router_logits) if router_logits is not None else None,
            loss=loss,
            logits=logits,
            past_key_values=model_output.past_key_values,
        )
