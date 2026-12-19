from dataclasses import dataclass
import torch


@dataclass
class AstreaCache:
    key_cache: list
    value_cache: list

    @classmethod
    def new(cls, num_layers: int):
        return cls([None] * num_layers, [None] * num_layers)

    def update(self, layer_idx: int, key_states, value_states):
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat(
                [self.key_cache[layer_idx], key_states], dim=2
            )
            self.value_cache[layer_idx] = torch.cat(
                [self.value_cache[layer_idx], value_states], dim=2
            )
        return self.key_cache[layer_idx], self.value_cache[layer_idx]
