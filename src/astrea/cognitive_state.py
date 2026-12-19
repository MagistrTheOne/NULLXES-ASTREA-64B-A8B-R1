from dataclasses import dataclass
import copy


@dataclass
class AstreaCognitiveState:
    enabled: bool = False
    state_size: int = 4096
    session_id: str = ""
    state: object = None

    @classmethod
    def create(cls, state_size: int = 4096, session_id: str = "", enabled: bool = False):
        return cls(enabled=enabled, state_size=state_size, session_id=session_id)

    def update(self, state):
        if not self.enabled:
            return
        self.state = copy.deepcopy(state)

    def reset(self):
        self.state = None

    def serialize(self):
        return {
            "enabled": self.enabled,
            "state_size": self.state_size,
            "session_id": self.session_id,
            "state": self.state,
        }

    @classmethod
    def restore(cls, payload):
        result = cls(
            enabled=payload["enabled"],
            state_size=payload["state_size"],
            session_id=payload["session_id"],
            state=payload.get("state"),
        )
        return result
