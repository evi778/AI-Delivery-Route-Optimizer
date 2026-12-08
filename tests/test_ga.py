from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tests.scenario import fmt


def plot_convergence(curves, out, references=None, title="GA convergence"):
    length = max(len(c) for c in curves)
    padded = [c + [c[-1]] * (length - len(c)) for c in curves]
    mean = [sum(c[g] for c in padded) / len(padded) for g in range(length)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c in padded:
        ax.plot(c, color="tab:blue", alpha=0.2)
    ax.plot(mean, color="tab:blue", lw=2.5, label=f"GA mean of {len(curves)} runs")
    for (label, value), color in zip((references or {}).items(), ["tab:red", "tab:green", "tab:orange"]):
        ax.axhline(value, color=color, ls="--", label=label)
    ax.set_xlabel("generation")
    ax.set_ylabel("total cost (lower is better)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_gantt(sc, routes, results, out):
    by_id = {d.id: d for d in sc.deliveries}
    drivers = {d.id: d for d in sc.drivers}
    names = sorted(routes)
    fig, ax = plt.subplots(figsize=(11, 1.4 * len(names) + 1.5))
    for row, drv in enumerate(names):
        y = 2 * (len(names) - row)
        x = drivers[drv]
        ax.barh(y, x.end - x.start, left=x.start, height=1.7, color="#f0f0f0", edgecolor="#bbbbbb")
        timeline = results[drv].timeline
        for k, (did, _arr, start, end) in enumerate(timeline):
            d = by_id[did]
            ax.barh(y + 0.35, max(end - start, 4), left=start, height=0.7, color="#08519c")
            ax.text(start + 1, y + 0.75, did, fontsize=6, rotation=90, ha="left", va="bottom")
            wy = y - 0.15 - 0.55 * (k + 0.5) / max(len(timeline), 1)
            ax.plot([d.opens, d.closes], [wy, wy], color="#6baed6", lw=1.2, alpha=0.8)
    ax.set_yticks([2 * (len(names) - r) for r in range(len(names))])
    ax.set_yticklabels(names)
    ticks = list(range(6 * 60, 21 * 60, 120))
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt(t) for t in ticks])
    ax.set_ylim(0.2, 2 * len(names) + 1.8)
    ax.set_title("Driver schedules (dark = service, thin line = customer time window)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def format_plan(sc, routes, results):
    by_id = {d.id: d for d in sc.deliveries}
    lines = []
    for drv in sorted(routes):
        r = results[drv]
        lines.append(f"{drv}: {r.km:.1f} km, back at depot {fmt(r.finish)}, wait {r.wait:.0f} min, late {r.late:.0f} min")
        for did, arr, start, end in r.timeline:
            d = by_id[did]
            lines.append(f"   {did} {d.customer:<18} arrive {fmt(arr)}  serve {fmt(start)}-{fmt(end)}"
                         f"  (window {fmt(d.opens)}-{fmt(d.closes)})")
    return "\n".join(lines)