from __future__ import annotations

import random
from itertools import permutations

from config import WEIGHTS
from ga.schedule import simulate_route


def edf_order(driver, stops, depot, TT, DIST, rng=None):
    return sorted(stops, key=lambda d: d.closes)


def nearest_neighbor_order(driver, stops, depot, TT, DIST, rng=None):
    left, here, order = list(stops), depot, []
    while left:
        nxt = min(left, key=lambda d: TT[here][d.node])
        order.append(nxt)
        left.remove(nxt)
        here = nxt.node
    return order


def random_order(driver, stops, depot, TT, DIST, rng=None):
    order = list(stops)
    (rng or random).shuffle(order)
    return order


def brute_force_order(driver, stops, depot, TT, DIST, rng=None, w=WEIGHTS):
    if len(stops) > 8:
        raise ValueError("brute force is limited to 8 stops per driver")
    best, best_cost = list(stops), float("inf")
    for perm in permutations(stops):
        c = simulate_route(driver, perm, depot, TT, DIST).cost(w)
        if c < best_cost:
            best, best_cost = list(perm), c
    return best


METHODS = {
    "EDF": edf_order,
    "Nearest neighbor": nearest_neighbor_order,
    "Random": random_order,
}


def plan_with(method, sc, assigned_routes, TT, DIST, rng=None):
    drivers = {d.id: d for d in sc.drivers}
    return {drv: method(drivers[drv], stops, sc.depot, TT, DIST, rng) for drv, stops in assigned_routes.items()}
