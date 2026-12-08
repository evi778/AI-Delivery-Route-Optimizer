from __future__ import annotations

import time

import pygad

from config import GA_GENERATIONS, GA_POPULATION, GA_STOP_AFTER, WEIGHTS
from ga.baselines import brute_force_order
from ga.schedule import simulate_route


def optimize_driver(driver, stops, depot, TT, DIST, w=WEIGHTS, generations=GA_GENERATIONS,
                    population=GA_POPULATION, seed=2026, seed_orders=None):
    n = len(stops)
    if n <= 2:
        order = brute_force_order(driver, stops, depot, TT, DIST, w=w) if n else []
        cost = simulate_route(driver, order, depot, TT, DIST).cost(w)
        return order, [cost]

    def fitness(ga, solution, idx):
        order = [stops[int(i)] for i in solution]
        return -simulate_route(driver, order, depot, TT, DIST).cost(w)

    init = None
    if seed_orders:
        index = {s.id: i for i, s in enumerate(stops)}
        init = [[index[s.id] for s in o] for o in seed_orders]

    ga = pygad.GA(
        num_generations=generations,
        sol_per_pop=population,
        num_parents_mating=population // 2,
        num_genes=n,
        gene_space=list(range(n)),
        gene_type=int,
        allow_duplicate_genes=False,
        parent_selection_type="tournament", K_tournament=3,
        crossover_type="two_points",
        mutation_type="swap", mutation_num_genes=2,
        keep_elitism=2,
        random_seed=seed,
        fitness_func=fitness,
        stop_criteria=[f"saturate_{GA_STOP_AFTER}"],
        initial_population=None if init is None else _pad(init, population, n, seed),
        suppress_warnings=True,
    )
    ga.run()
    best, _fit, _ = ga.best_solution()
    order = [stops[int(i)] for i in best]
    curve = [-f for f in ga.best_solutions_fitness]
    return order, curve


def _pad(orders, population, n, seed):
    import random
    rng = random.Random(seed)
    pop = [list(o) for o in orders]
    while len(pop) < population:
        p = list(range(n))
        rng.shuffle(p)
        pop.append(p)
    return pop


def optimize_plan(sc, assigned_routes, TT, DIST, w=WEIGHTS, seed=2026, seed_methods=None, **kw):
    drivers = {d.id: d for d in sc.drivers}
    t0 = time.perf_counter()
    routes, curves = {}, []
    for k, (drv, stops) in enumerate(sorted(assigned_routes.items())):
        seeds = [m(drivers[drv], stops, sc.depot, TT, DIST) for m in (seed_methods or [])] or None
        order, curve = optimize_driver(drivers[drv], stops, sc.depot, TT, DIST, w,
                                       seed=seed * 1000 + k, seed_orders=seeds, **kw)
        routes[drv] = order
        curves.append(curve)
    length = max(len(c) for c in curves) if curves else 0
    total = [sum(c[min(g, len(c) - 1)] for c in curves) for g in range(length)]
    return routes, total, time.perf_counter() - t0
