from dataclasses import dataclass


@dataclass(frozen=True)
class Weights:
    late: float = 100.0
    wait: float = 0.5
    km: float = 1.0


WEIGHTS = Weights()

GA_GENERATIONS = 150
GA_POPULATION = 60
GA_STOP_AFTER = 40
