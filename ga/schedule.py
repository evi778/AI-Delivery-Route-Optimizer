from __future__ import annotations
from dataclasses import dataclass, field

from config import WEIGHTS


@dataclass
class RouteResult:
    driver: str
    timeline: list = field(default_factory=list)  # (delivery_id, arrival, start, end), minutes
    km: float = 0.0
    late: float = 0.0
    wait: float = 0.0
    finish: float = 0.0

    def cost(self, w=WEIGHTS):
        return w.late * self.late + w.wait * self.wait + w.km * self.km


def simulate_route(driver, stops, depot, TT, DIST):
    r = RouteResult(driver.id)
    t, here = driver.start, depot
    for s in stops:
        t += TT[here][s.node]
        r.km += DIST[here][s.node] / 1000
        arrival = t
        start = max(arrival, s.opens)
        r.wait += start - arrival
        t = start + s.service
        r.late += max(0.0, t - s.closes)
        r.timeline.append((s.id, arrival, start, t))
        here = s.node
    t += TT[here][depot]
    r.km += DIST[here][depot] / 1000
    r.late += max(0.0, t - driver.end)
    r.finish = t
    return r


def evaluate_plan(sc, routes, TT, DIST, w=WEIGHTS):
    drivers = {d.id: d for d in sc.drivers}
    results = {drv: simulate_route(drivers[drv], stops, sc.depot, TT, DIST) for drv, stops in routes.items()}
    return {"cost": sum(r.cost(w) for r in results.values()),
            "late": sum(r.late for r in results.values()),
            "km": sum(r.km for r in results.values()),
            "wait": sum(r.wait for r in results.values()),
            "results": results}


def validate_plan(sc, routes, TT, DIST, assignment=None):
    problems = []
    planned = [d.id for stops in routes.values() for d in stops]
    expected = set(assignment) if assignment else {d.id for d in sc.deliveries}
    if sorted(planned) != sorted(expected):
        problems.append("deliveries missing or duplicated in the plan")
    if assignment:
        for drv, stops in routes.items():
            problems += [f"{d.id} planned for {drv} but assigned to {assignment[d.id][0]}"
                         for d in stops if assignment[d.id][0] != drv]
    by_id = {d.id: d for d in sc.deliveries}
    drivers = {d.id: d for d in sc.drivers}
    for drv, res in evaluate_plan(sc, routes, TT, DIST)["results"].items():
        for did, _arr, _start, end in res.timeline:
            if end > by_id[did].closes + 1e-9:
                problems.append(f"{drv}: {did} finishes {end - by_id[did].closes:.0f} min after it closes")
        if res.finish > drivers[drv].end + 1e-9:
            problems.append(f"{drv}: back at depot {res.finish - drivers[drv].end:.0f} min after shift end")
    return problems
