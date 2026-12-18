from typing import Protocol


def decode_action(action: int):
    """0..26 vehicle-sector, 27..29 refill, 30..32 hold vehicle, 33 maintain all."""
    if not isinstance(action, int) or not 0 <= action < 34:
        raise ValueError('action must be integer 0..33')
    if action < 27:
        return ('assign', action//9, action%9)
    if action < 30:
        return ('refill', action-27, None)
    if action < 33:
        return ('hold', action-30, None)
    return ('maintain', None, None)


class Policy(Protocol):
    def choose_action(self, observation: dict) -> int:
        """Observation: nine sectors, weather, forecast risk and three vehicle states."""
