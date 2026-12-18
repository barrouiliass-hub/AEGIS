from typing import Protocol


class Controller(Protocol):
    def assign(self, environment) -> None:
        """Update unit assignments using authoritative current state."""
