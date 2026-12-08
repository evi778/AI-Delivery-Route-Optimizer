from __future__ import annotations

import random
from collections import Counter, defaultdict
from itertools import combinations

from constraint import BacktrackingSolver, Constraint, Problem, Unassigned

from tests.scenario import fmt


def _fits_alone(d, drv, TT, depot):
    start = max(drv.start + TT[depot][d.node], d.opens)
    end = start + d.service
    return end <= d.closes and end + TT[d.node][depot] <= drv.end


def _can_precede(first, second, drv, TT, depot):
    t = max(drv.start + TT[depot][first.node], first.opens) + first.service
    if t > first.closes:
        return False
    t = max(t + TT[first.node][second.node], second.opens) + second.service
    return t <= second.closes and t + TT[second.node][depot] <= drv.end


class CapacityConstraint(Constraint):

    def __init__(self, packages, capacity):
        self._packages, self._capacity = packages, capacity

    def __call__(self, variables, domains, assignments, forwardcheck=False, _unassigned=Unassigned):
        load = Counter()
        for var in variables:
            a = assignments.get(var, _unassigned)
            if a is not _unassigned:
                load[a[1]] += self._packages[var]
        return all(load[v] <= self._capacity[v] for v in load)


class WorkloadConstraint(Constraint):

    def __init__(self, service, shift_length):
        self._service, self._shift = service, shift_length

    def __call__(self, variables, domains, assignments, forwardcheck=False, _unassigned=Unassigned):
        work = Counter()
        for var in variables:
            a = assignments.get(var, _unassigned)
            if a is not _unassigned:
                work[a[0]] += self._service[var]
        return all(work[d] <= self._shift[d] for d in work)


def build_csp(sc, TT, solver=None, seed=2026, allow_swaps=False):
    rng = random.Random(seed)
    depot = sc.depot
    problem = Problem(solver or BacktrackingSolver())

    served, unservable = [], []
    for d in sc.deliveries:
        domain = [(drv.id, veh.id) for drv in sc.drivers for veh in sc.vehicles
                  if d.packages <= veh.capacity and _fits_alone(d, drv, TT, depot)]
        if not domain:
            unservable.append(d.id)
            continue
        rng.shuffle(domain)
        problem.addVariable(d.id, domain)
        served.append(d)

    for i, j in combinations(served, 2):
        can_share = {drv.id for drv in sc.drivers
                     if _can_precede(i, j, drv, TT, depot) or _can_precede(j, i, drv, TT, depot)}

        def pair_ok(a, b):
            if a[0] == b[0]:
                return a[0] in can_share and (allow_swaps or a[1] == b[1])
            return True

        problem.addConstraint(pair_ok, (i.id, j.id))

    ids = [d.id for d in served]
    problem.addConstraint(CapacityConstraint({d.id: d.packages for d in served},
                                             {v.id: v.capacity for v in sc.vehicles}), ids)
    problem.addConstraint(WorkloadConstraint({d.id: d.service for d in served},
                                             {x.id: x.end - x.start for x in sc.drivers}), ids)
    return problem, served, unservable


def solve_once(sc, TT, solver=None, seed=2026, allow_swaps=False):
    problem, served, unservable = build_csp(sc, TT, solver, seed, allow_swaps)
    if not served:
        return None, unservable
    return problem.getSolution(), unservable


def sample_solutions(sc, TT, k=20, seed=2026, allow_swaps=False, stats=None):
    sols, seen, unservable, timeouts = [], set(), [], 0

    for s in range(seed, seed + 3 * k):
        sol, unservable = solve_once(sc, TT, seed=s, allow_swaps=allow_swaps)

        if sol is None:
            break
        key = tuple(sorted(sol.items()))
        if key not in seen:
            seen.add(key)
            sols.append(sol)
        if len(sols) == k:
            break
    if stats is not None:
        stats["timeouts"] = timeouts
    return sols, unservable


def violations(sc, TT, sol, allow_swaps=False):
    by_id = {d.id: d for d in sc.deliveries}
    drivers = {d.id: d for d in sc.drivers}
    caps = {v.id: v.capacity for v in sc.vehicles}
    out, load, work = [], Counter(), Counter()
    owner, per_driver, used = {}, defaultdict(list), defaultdict(set)
    for did, (drv, veh) in sol.items():
        d = by_id[did]
        if not _fits_alone(d, drivers[drv], TT, sc.depot):
            out.append(f"{did}: does not fit window/shift of {drv}")
        load[veh] += d.packages
        work[drv] += d.service
        if owner.setdefault(veh, drv) != drv:
            out.append(f"vehicle {veh} used by {owner[veh]} and {drv}")
        per_driver[drv].append(d)
        used[drv].add(veh)
    if not allow_swaps:
        out += [f"{drv} uses several vehicles {sorted(v)}" for drv, v in used.items() if len(v) > 1]
    out += [f"vehicle {v} overloaded ({l} > {caps[v]})" for v, l in load.items() if l > caps[v]]
    out += [f"{x} works {w} min > shift" for x, w in work.items()
            if w > drivers[x].end - drivers[x].start]
    for drv, stops in per_driver.items():
        for i, j in combinations(stops, 2):
            if not (_can_precede(i, j, drivers[drv], TT, sc.depot)
                    or _can_precede(j, i, drivers[drv], TT, sc.depot)):
                out.append(f"{drv}: {i.id} and {j.id} cannot both meet their windows")
    return out


def assignment_to_routes(sc, sol):
    by_id = {d.id: d for d in sc.deliveries}
    routes = defaultdict(list)
    for did, (drv, _veh) in sol.items():
        routes[drv].append(by_id[did])
    return {drv: sorted(stops, key=lambda d: d.closes) for drv, stops in routes.items()}


def edf_cost(sc, TT, DIST, sol):
    drivers = {d.id: d for d in sc.drivers}
    late = km = 0.0
    for drv, stops in assignment_to_routes(sc, sol).items():
        t, here = drivers[drv].start, sc.depot
        for s in stops:
            t = max(t + TT[here][s.node], s.opens) + s.service
            late += max(0.0, t - s.closes)
            km += DIST[here][s.node] / 1000
            here = s.node
        t += TT[here][sc.depot]
        km += DIST[here][sc.depot] / 1000
        late += max(0.0, t - drivers[drv].end)
    return late, km


def best_solution(sc, TT, DIST, sols):
    return min(sols, key=lambda s: edf_cost(sc, TT, DIST, s))


def format_solution(sc, sol, unservable=()):
    by_id = {d.id: d for d in sc.deliveries}
    drivers = {d.id: d for d in sc.drivers}
    lines = []
    for drv in sorted({a[0] for a in sol.values()}):
        x = drivers[drv]
        lines.append(f"{drv} (shift {fmt(x.start)}-{fmt(x.end)})")
        for did, (d_, veh) in sorted(sol.items(), key=lambda kv: by_id[kv[0]].closes):
            if d_ != drv:
                continue
            d = by_id[did]
            lines.append(f"   {did} {d.customer:<22} {veh:<7} {d.packages:>3} pk  "
                         f"window {fmt(d.opens)}-{fmt(d.closes)}  service {d.service} min")
    for did in unservable:
        d = by_id[did]
        lines.append(f"UNSERVABLE {did} {d.customer}: window {fmt(d.opens)}-{fmt(d.closes)}, "
                     f"{d.packages} packages - no driver/vehicle can serve it")
    return "\n".join(lines)
