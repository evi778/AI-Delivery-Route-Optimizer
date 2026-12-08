from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from roadnet.matrix import haversine_m, snap

SCENARIO_DIR = Path(__file__).resolve().parent.parent / "data" / "scenarios"
DEPOT_COORD = (42.13258741778556, 21.71205142556563)
DAY_END = 20 * 60


def hhmm(text: str) -> int:
    h, m = text.split(":")
    return int(h) * 60 + int(m)


def fmt(minutes: float) -> str:
    m = int(round(minutes))
    return f"{m // 60:02d}:{m % 60:02d}"


@dataclass(frozen=True)
class Delivery:
    id: str
    customer: str
    packages: int
    node: int
    opens: int
    closes: int
    service: int


@dataclass(frozen=True)
class Driver:
    id: str
    start: int
    end: int


@dataclass(frozen=True)
class Vehicle:
    id: str
    capacity: int


@dataclass
class Scenario:
    name: str
    depot: int
    deliveries: list
    drivers: list
    vehicles: list

    def nodes(self):
        return [self.depot] + [d.node for d in self.deliveries]

    def usable_capacity(self):
        return sum(sorted((v.capacity for v in self.vehicles), reverse=True)[:len(self.drivers)])

    def summary(self) -> str:
        pk = sum(d.packages for d in self.deliveries)
        return (f"[{self.name}] {len(self.deliveries)} deliveries, {pk} packages | "
                f"{len(self.drivers)} drivers, {len(self.vehicles)} vehicles | "
                f"load {pk / self.usable_capacity():.0%} of the {len(self.drivers)} largest vehicles")

    def to_json(self, path):
        data = {"name": self.name, "depot": self.depot,
                "deliveries": [asdict(d) for d in self.deliveries],
                "drivers": [asdict(d) for d in self.drivers],
                "vehicles": [asdict(v) for v in self.vehicles]}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["name"], data["depot"],
                   [Delivery(**d) for d in data["deliveries"]],
                   [Driver(**d) for d in data["drivers"]],
                   [Vehicle(**v) for v in data["vehicles"]])


SIZES = {"medium": 8, "large": 20}

SHIFTS = {
    "medium": [("08:00", "16:00"), ("10:00", "18:00")],
    "large": [("07:00", "15:00"), ("08:00", "16:00"), ("10:00", "18:00")],
}

FLEETS = {
    "medium": [("van-L", 50), ("van-M", 30), ("car", 20)],
    "large": [("van-L", 60), ("van-M", 40), ("van-S", 30), ("car", 20)],
}

CATEGORIES = {
    "cafe": (0.30, "07:00", "10:00", (180, 300), (2, 10), (10, 20)),
    "restaurant": (0.20, "09:00", "13:00", (180, 300), (4, 14), (15, 30)),
    "shop": (0.25, "08:00", "12:00", (240, 420), (3, 12), (10, 25)),
    "office": (0.10, "09:00", "12:00", (180, 300), (1, 5), (5, 15)),
    "home": (0.15, "10:00", "17:00", (120, 240), (1, 2), (5, 10)),
}


def _r5(x):
    return int(round(x / 5) * 5)


def generate_scenario(g, size, seed=2026, depot=None, radius_m=4500, max_load=0.7,
                      target_load=None, name=None):
    rng = random.Random(f"{size}:{seed}")
    n = SIZES[size]
    depot = depot if depot is not None else snap(g, *DEPOT_COORD)
    dy, dx = g.nodes[depot]["y"], g.nodes[depot]["x"]
    candidates = [v for v in sorted(g.nodes)
                  if v != depot and haversine_m(dy, dx, g.nodes[v]["y"], g.nodes[v]["x"]) <= radius_m]
    nodes = rng.sample(candidates, n)

    names = list(CATEGORIES)
    shares = [CATEGORIES[c][0] for c in names]
    raw = []
    for k, node in enumerate(nodes, 1):
        cat = rng.choices(names, shares)[0]
        _, s_lo, s_hi, (l_lo, l_hi), (p_lo, p_hi), (sv_lo, sv_hi) = CATEGORIES[cat]
        opens = _r5(rng.randint(hhmm(s_lo), hhmm(s_hi)))
        service = _r5(rng.randint(sv_lo, sv_hi)) or 5
        closes = min(opens + _r5(rng.randint(l_lo, l_hi)), DAY_END)
        closes = max(closes, opens + service + 30)
        raw.append([f"d{k:02d}", f"{cat.capitalize()} {k:02d}", rng.randint(p_lo, p_hi),
                    node, opens, closes, service])

    drivers = [Driver(f"driver-{chr(65 + i)}", hhmm(a), hhmm(b)) for i, (a, b) in enumerate(SHIFTS[size])]
    vehicles = [Vehicle(v, c) for v, c in FLEETS[size]]
    usable = Scenario("", depot, [], drivers, vehicles).usable_capacity()
    total = sum(r[2] for r in raw)
    goal = target_load * usable if target_load else max_load * usable
    if target_load or total > goal:
        scale = goal / total
        for r in raw:
            r[2] = max(1, int(r[2] * scale))

    deliveries = [Delivery(*r) for r in raw]
    return Scenario(name or size, depot, deliveries, drivers, vehicles)


DEMO_CUSTOMERS = [
    ("delivery_1", "Yard Kumanovo", 25, (42.131121601555435, 21.718565645673266), "09:00", "15:00", 30),
    ("delivery_2", "Restoran Golden Palace", 5, (42.137840908161955, 21.69119970386989), "17:00", "21:00", 20),
    ("delivery_3", "Restoran Exclusive", 45, (42.12102402675572, 21.73382533601865), "10:00", "16:00", 45),
]


def demo_scenario(g):
    depot = snap(g, *DEPOT_COORD)
    deliveries = [Delivery(i, c, p, snap(g, *loc), hhmm(o), hhmm(cl), s)
                  for i, c, p, loc, o, cl, s in DEMO_CUSTOMERS]
    drivers = [Driver("Driver-A", hhmm("08:00"), hhmm("16:00")),
               Driver("Driver-B", hhmm("10:00"), hhmm("18:00"))]
    vehicles = [Vehicle("V1", 50), Vehicle("V2", 30), Vehicle("V3", 20)]
    return Scenario("small", depot, deliveries, drivers, vehicles)


ALL_SCENARIOS = ["small", "medium", "large"]


def load_scenario(name, g, seed=2026, regenerate=False):
    path = SCENARIO_DIR / f"{name}.json"
    if path.exists() and not regenerate:
        sc = Scenario.from_json(path)
        if all(v in g for v in sc.nodes()):
            return sc
    sc = demo_scenario(g) if name == "small" else generate_scenario(g, name, seed)
    sc.to_json(path)
    return sc
