from dataclasses import dataclass
import math


@dataclass
class Weather:
    direction: float
    speed: float

    def set(self, direction, speed):
        if not math.isfinite(direction) or not math.isfinite(speed) or not 0 <= speed <= 20:
            raise ValueError("finite direction and wind speed 0..20 required")
        self.direction, self.speed = direction % 360, speed
