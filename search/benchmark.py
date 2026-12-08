import random, time, tracemalloc
import heapq, math
from pathlib import Path

import ox
import pandas as pd
import matplotlib.pyplot as plt

from searching_framework.uninformed_search import (
    breadth_first_graph_search, depth_first_graph_search, uniform_cost_search)
from searching_framework.informed_search import astar_search, greedy_best_first_graph_search
from roadnet.geometry import make_heuristic, edge_cost
from search.bidirectional import bidirectional_astar

from roadnet.geometry import edge_cost, haversine_m
from search.problem import DeliveryPath


def framework_runner(algo, g, weight, h=None):
    def run(s, t):
        p = DeliveryPath(g, s, t, weight)
        node = algo(p) if h is None else algo(p, h=lambda n: h(n.state, t))
        return ([n.state for n in node.path()] if node else None), p.expanded

    return run


def measure(name, run, g, s, t):
    t0 = time.perf_counter()
    path, expanded = run(s, t)
    ms = (time.perf_counter() - t0) * 1000
    tracemalloc.start()
    run(s, t)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    cost = lambda w: sum(edge_cost(g, a, b, w) for a, b in zip(path, path[1:]))
    return dict(algorithm=name, runtime_ms=ms, expanded=expanded, peak_kb=peak / 1024,
                hops=len(path) - 1, dist_m=cost("length"), time_s=cost("travel_time"))


def sample_pairs(g, lo, hi, n, seed=2026):
    rng, nodes, out = random.Random(seed), list(g.nodes), []
    while len(out) < n:
        a, b = rng.sample(nodes, 2)
        if lo <= haversine_m(g, a, b) < hi:
            out.append((a, b))
    return out


RESULTS = Path(__file__).resolve().parent.parent / "results"
BUCKETS = {"short": (0, 1000), "medium": (1000, 3000), "long": (3000, math.inf)}

def astar_heapq(g, s, t, weight="length", h=lambda n, goal: 0):
    gs, par, done, expanded = {s: 0.0}, {s: None}, set(), 0
    heap = [(h(s, t), s)]
    while heap:
        _, u = heapq.heappop(heap)
        if u == t:
            path = []
            while u is not None:
                path.append(u)
                u = par[u]
            return path[::-1], gs[t], expanded
        if u in done:
            continue
        done.add(u)
        expanded += 1
        for v in g.successors(u):
            new = gs[u] + edge_cost(g, u, v, weight)
            if new < gs.get(v, math.inf):
                gs[v], par[v] = new, u
                heapq.heappush(heap, (new + h(v, t), v))
    return None


def build_runners(g, weight="length"):
    h = make_heuristic(g, weight)

    def wrap(fn, heur=None):  # adapt (path, cost, expanded) -> (path, expanded)
        def run(s, t):
            r = fn(g, s, t, weight, **({"h": heur} if heur else {}))
            return (r[0], r[2]) if r else (None, 0)

        return run

    return {
        "BFS (framework)": framework_runner(breadth_first_graph_search, g, weight),
        "DFS (framework)": framework_runner(depth_first_graph_search, g, weight),
        "UCS (framework)": framework_runner(uniform_cost_search, g, weight),
        "Greedy (framework)": framework_runner(greedy_best_first_graph_search, g, weight, h),
        "A* (framework)": framework_runner(astar_search, g, weight, h),
        "A* (heapq)": wrap(astar_heapq, h),
        "Bidirectional Dijkstra": wrap(bidirectional_astar),
        "Bidirectional A*": wrap(bidirectional_astar, h),
    }


def run_benchmark(g, weight="length", pairs_per_bucket=20, seed=2026):
    runners, rows = build_runners(g, weight), []
    for bucket, (lo, hi) in BUCKETS.items():
        for s, t in sample_pairs(g, lo, hi, pairs_per_bucket, seed):
            for name, run in runners.items():
                rows.append(dict(bucket=bucket, source=s, target=t, **measure(name, run, g, s, t)))
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "benchmark_raw.csv", index=False)
    summary = df.groupby(["bucket", "algorithm"])[
        ["runtime_ms", "expanded", "peak_kb", "dist_m", "time_s"]].agg(["mean", "std"])
    summary.to_csv(RESULTS / "benchmark_summary.csv")



    return df, summary


def plot_metric(summary, metric, out):
    means = summary[(metric, "mean")].unstack("bucket")[list(BUCKETS)]
    ax = means.plot.bar(figsize=(10, 5), logy=metric in ("runtime_ms", "expanded", "peak_kb"))
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} by distance bucket")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()

def explored_figures(g, s, t, weight="length"):
    h = make_heuristic(g, weight)
    algos = {"BFS": (breadth_first_graph_search, None), "UCS": (uniform_cost_search, None),
             "Greedy": (greedy_best_first_graph_search, h), "A*": (astar_search, h)}
    for name, (algo, heur) in algos.items():
        p = DeliveryPath(g, s, t, weight)
        node = algo(p) if heur is None else algo(p, h=lambda n: heur(n.state, t))
        path = [n.state for n in node.path()]
        fig, ax = ox.plot_graph(g, node_size=0, edge_color="lightgray",
                                edge_linewidth=0.4, show=False, close=False)
        ax.scatter([g.nodes[n]["x"] for n in p.explored], [g.nodes[n]["y"] for n in p.explored],
                   s=4, c="orange", zorder=3)
        ax.plot([g.nodes[n]["x"] for n in path], [g.nodes[n]["y"] for n in path],
                c="red", lw=3, zorder=5)
        ax.set_title(f"{name}: {p.expanded} nodes expanded")
        fig.savefig(RESULTS / f"explored_{name}.png", dpi=200); plt.close(fig)