import argparse
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def parse_args():
    ap = argparse.ArgumentParser(description="AI Delivery Route Optimizer")
    sub = ap.add_subparsers(dest="command", required=True)

    b = sub.add_parser("benchmark", help="search algorithm benchmark")
    b.add_argument("--pairs", type=int, default=20)
    b.add_argument("--weight", default="length", choices=["length", "travel_time"])

    sub.add_parser("scenarios", help="generate small/medium/large scenario files")

    c = sub.add_parser("csp", help="solve the assignment CSP")
    c.add_argument("--size", default="small", choices=["small", "medium", "large"])
    c.add_argument("--solutions", type=int, default=10)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--load", type=float, help="target fleet load, e.g. 0.9 for a tight instance")
    c.add_argument("--swaps", action="store_true", help="allow a driver to use several vehicles")

    q = sub.add_parser("ga", help="CSP assignment, then GA visiting order, compared with baselines")
    q.add_argument("--size", default="small", choices=["small", "medium", "large"])
    q.add_argument("--runs", type=int, default=10, help="GA runs (different seeds)")
    q.add_argument("--generations", type=int, default=150)
    q.add_argument("--population", type=int, default=60)
    q.add_argument("--load", type=float, help="target fleet load, e.g. 0.9")
    q.add_argument("--seed", type=int, default=0)

    k = sub.add_parser("csp-compare", help="compare CSP solvers")
    k.add_argument("--sizes", nargs="+", default=["small", "medium", "large"])
    k.add_argument("--load", type=float, help="target fleet load, e.g. 0.9")
    k.add_argument("--seeds", type=int, default=5)
    k.add_argument("--timeout", type=int, default=30, help="seconds per run")

    sub.add_parser("all", help="run all experiments and generate all results")

    return ap.parse_args()


def prepare(g, name, load=None, seed=2026):
    from tests.scenario import SCENARIO_DIR, generate_scenario, load_scenario
    from roadnet.matrix import load_or_build_matrices

    if load and name != "small":
        sc = generate_scenario(g, name, seed, target_load=load, name=f"{name}-load{round(load * 100)}")
    else:
        sc = load_scenario(name, g, seed)
    TT, DIST = load_or_build_matrices(g, sc.nodes(), SCENARIO_DIR / f"{sc.name}_matrix.pkl")
    return sc, TT, DIST


def run_ga_pipeline(g, args):
    import random
    import pandas as pd
    from csp.model import assignment_to_routes, best_solution, sample_solutions
    from ga.baselines import METHODS, brute_force_order, edf_order, nearest_neighbor_order, plan_with
    from ga.optimizer import optimize_plan
    from ga.report import format_plan, plot_convergence, plot_gantt
    from ga.schedule import evaluate_plan, validate_plan

    sc, TT, DIST = prepare(g, args.size, args.load, args.seed)
    print(sc.summary())
    sols, unservable = sample_solutions(sc, TT, 10, args.seed)
    if not sols:
        print("No CSP assignment found; run `python main.py csp` to see why.")
        return
    assignment = best_solution(sc, TT, DIST, sols)
    routes0 = assignment_to_routes(sc, assignment)
    print("Stops per driver:", {d: len(s) for d, s in sorted(routes0.items())},
          "| unservable:", unservable or "none")

    rows = []

    def record(method, plan, seconds=0.0):
        e = evaluate_plan(sc, plan, TT, DIST)
        rows.append({"method": method, "cost": e["cost"], "late_min": e["late"], "km": e["km"],
                     "wait_min": e["wait"], "seconds": seconds})
        return e

    for name in ("EDF", "Nearest neighbor"):
        record(name, plan_with(METHODS[name], sc, routes0, TT, DIST))
    for r in range(30):
        record("Random", plan_with(METHODS["Random"], sc, routes0, TT, DIST, random.Random(r)))

    optimum = None
    if max(len(s) for s in routes0.values()) <= 8:
        drivers = {d.id: d for d in sc.drivers}
        plan = {k: brute_force_order(drivers[k], s, sc.depot, TT, DIST) for k, s in routes0.items()}
        optimum = record("Brute force (optimum)", plan)["cost"]
    else:
        print("Brute force skipped: a driver has more than 8 stops.")

    best_plan, best_cost, curves = None, float("inf"), []
    for variant, seeding in (("GA", None), ("GA seeded (EDF+NN)", [edf_order, nearest_neighbor_order])):
        for run in range(args.runs):
            plan, curve, secs = optimize_plan(sc, routes0, TT, DIST, seed=args.seed + run,
                                              seed_methods=seeding, generations=args.generations,
                                              population=args.population)
            e = record(variant, plan, secs)
            if variant == "GA":
                curves.append(curve)
            if e["cost"] < best_cost:
                best_plan, best_cost = plan, e["cost"]

    df = pd.DataFrame(rows)
    summary = df.groupby("method").agg(cost_mean=("cost", "mean"), cost_std=("cost", "std"),
                                       cost_best=("cost", "min"), late_min=("late_min", "mean"),
                                       km=("km", "mean"), seconds=("seconds", "mean")).round(1)
    if optimum:
        summary["gap_to_optimum_%"] = ((summary["cost_mean"] / optimum - 1) * 100).round(1)
    summary = summary.sort_values("cost_mean")
    print("\n" + summary.to_string())

    final = evaluate_plan(sc, best_plan, TT, DIST)
    problems = validate_plan(sc, best_plan, TT, DIST, assignment)
    print("\nBest GA plan:\n" + format_plan(sc, best_plan, final["results"]))
    print("\nValidator:", "OK, no hard-constraint violations" if not problems else problems)

    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"ga_{sc.name}_raw.csv", index=False)
    summary.to_csv(RESULTS / f"ga_{sc.name}_summary.csv")
    refs = {"EDF": df[df.method == "EDF"].cost.iloc[0]}
    if optimum:
        refs["Optimum (brute force)"] = optimum
    plot_convergence(curves, RESULTS / f"ga_{sc.name}_convergence.png", refs, f"GA convergence - {sc.name}")
    plot_gantt(sc, best_plan, final["results"], RESULTS / f"ga_{sc.name}_gantt.png")
    print(f"Saved tables and figures to {RESULTS}")


def main():
    args = parse_args()
    from roadnet.loader import get_graph
    g = get_graph()

    if args.command == "benchmark":
        from search.benchmark import plot_metric, run_benchmark
        _, summary = run_benchmark(g, args.weight, args.pairs)
        print(summary.round(1).to_string())
        for m in ["runtime_ms", "expanded", "peak_kb", "dist_m"]:
            plot_metric(summary, m, RESULTS / f"{m}.png")

    elif args.command == "scenarios":
        from tests.scenario import ALL_SCENARIOS
        for name in ALL_SCENARIOS:
            sc, _, _ = prepare(g, name)
            print(sc.summary())

    elif args.command == "csp":
        import json
        from csp.model import best_solution, edf_cost, format_solution, sample_solutions, violations
        sc, TT, DIST = prepare(g, args.size, args.load, args.seed)
        print(sc.summary())
        stats = {}
        sols, unservable = sample_solutions(sc, TT, args.solutions, args.seed,
                                            allow_swaps=args.swaps, stats=stats)
        if stats["timeouts"]:
            print(f"{stats['timeouts']} attempt(s) hit the time limit and were restarted with another shuffle")
        if not sols:
            print("No assignment found (infeasible, or every attempt timed out). "
                  "Unservable on their own:", unservable or "none")
            return
        costs = [edf_cost(sc, TT, DIST, s) for s in sols]
        late = sorted(round(c[0]) for c in costs)
        print(f"{len(sols)} distinct solutions, all valid: "
              f"{all(not violations(sc, TT, s, args.swaps) for s in sols)}")
        print(f"EDF lateness over candidates (min): best {late[0]}, median {late[len(late) // 2]}, "
              f"worst {late[-1]}" + ("  <- feasible assignments are not equally good" if late[-1] > late[0] else ""))
        best = best_solution(sc, TT, DIST, sols)
        print("\nBest candidate:\n" + format_solution(sc, best, unservable))
        RESULTS.mkdir(exist_ok=True)
        out = RESULTS / f"csp_{sc.name}.json"
        out.write_text(json.dumps({"best": best, "all": sols}, indent=2), encoding="utf-8")
        print(f"\nSaved assignments to {out}")

    elif args.command == "ga":
        run_ga_pipeline(g, args)

    elif args.command == "csp-compare":
        from csp.compare import compare_solvers, summarize
        scenarios = {}
        for name in args.sizes:
            sc, TT, _ = prepare(g, name, args.load)
            print(sc.summary())
            scenarios[sc.name] = (sc, TT)
        df = compare_solvers(scenarios, seeds=range(args.seeds), timeout=args.timeout)
        summary = summarize(df)
        RESULTS.mkdir(exist_ok=True)
        df.to_csv(RESULTS / "csp_compare_raw.csv", index=False)
        summary.to_csv(RESULTS / "csp_compare_summary.csv")
        print("\n" + summary.to_string())

    elif args.command == "all":
        import subprocess
        import sys

        commands = [
            ["scenarios"],
            ["benchmark"],
            ["csp", "--size", "small"],
            ["csp", "--size", "medium"],
            ["csp", "--size", "large"],
            ["csp-compare"],
            ["ga", "--size", "small"],
            ["ga", "--size", "medium"],
            ["ga", "--size", "large"],
        ]

        for command in commands:
            print(f"\n{'=' * 60}")
            print("Running:", " ".join(command))
            print("=" * 60, flush=True)

            subprocess.run(
                [sys.executable, "-u", str(Path(__file__).resolve()), *command],
                check=True
            )

        print("\nAll experiments completed!")


if __name__ == "__main__":
    main()
