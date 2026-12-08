from __future__ import annotations

import multiprocessing as mp
import queue
import time

import pandas as pd
from constraint import BacktrackingSolver, MinConflictsSolver, RecursiveBacktrackingSolver

from csp.model import build_csp, violations

SOLVERS = {
    "Backtracking + forward check": lambda: BacktrackingSolver(forwardcheck=True),
    "Backtracking (no fwd check)":  lambda: BacktrackingSolver(forwardcheck=False),
    "RecursiveBacktracking":        lambda: RecursiveBacktrackingSolver(),
    "MinConflicts":                 lambda: MinConflictsSolver(steps=2000),
}


def _worker(out, name, sc, TT, seed):
    import random
    random.seed(seed)
    t0 = time.perf_counter()
    problem, served, unservable = build_csp(sc, TT, SOLVERS[name](), seed)
    sol = problem.getSolution() if served else None
    elapsed = time.perf_counter() - t0
    out.put({"found": sol is not None,
             "valid": sol is not None and not violations(sc, TT, sol),
             "seconds": elapsed})


def run_with_timeout(name, sc, TT, seed, timeout):
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(out, name, sc, TT, seed))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        return {"found": False, "valid": False, "seconds": timeout, "timeout": True}
    try:
        return {**out.get(timeout=2), "timeout": False}
    except queue.Empty:
        return {"found": False, "valid": False, "seconds": float("nan"), "timeout": False}


def compare_solvers(scenarios, seeds=range(5), timeout=30, solvers=None):
    rows = []
    for sname, (sc, TT) in scenarios.items():
        for solver in (solvers or SOLVERS):
            for seed in seeds:
                r = run_with_timeout(solver, sc, TT, seed, timeout)
                rows.append({"scenario": sname, "solver": solver, "seed": seed, **r})
                print(f"  {sname:<7} {solver:<30} seed {seed}: "
                      f"{'timeout' if r['timeout'] else ('ok' if r['valid'] else 'no solution')} "
                      f"({r['seconds']:.2f}s)", flush=True)
    return pd.DataFrame(rows)


def summarize(df):
    return (df.groupby(["scenario", "solver"])
              .agg(success_rate=("valid", "mean"), timeouts=("timeout", "sum"),
                   mean_s=("seconds", "mean"), max_s=("seconds", "max"))
              .round(3))