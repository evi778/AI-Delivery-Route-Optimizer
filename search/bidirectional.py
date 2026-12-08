import heapq, math

from roadnet.geometry import edge_cost


def bidirectional_astar(g, s, t, weight="length", h=lambda n, goal: 0):
    if s == t:
        return [s], 0.0, 0
    gF, gB, parF, parB = {s: 0.0}, {t: 0.0}, {s: None}, {t: None}
    openF, openB = [(h(s, t), s)], [(h(t, s), t)]
    doneF, doneB = set(), set()
    mu, meet, expanded = math.inf, None, 0

    while openF and openB and max(openF[0][0], openB[0][0]) < mu:
        fwd = len(openF) <= len(openB)
        heap, done, gs, go, par, goal = ((openF, doneF, gF, gB, parF, t) if fwd
                                         else (openB, doneB, gB, gF, parB, s))
        _, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u);
        expanded += 1
        for v in (g.successors(u) if fwd else g.predecessors(u)):
            w = edge_cost(g, u, v, weight) if fwd else edge_cost(g, v, u, weight)
            new = gs[u] + w
            if new < gs.get(v, math.inf):
                gs[v], par[v] = new, u
                heapq.heappush(heap, (new + h(v, goal), v))
                if v in go and new + go[v] < mu:
                    mu, meet = new + go[v], v

    if meet is None:
        return None
    path, n = [], meet
    while n is not None: path.append(n); n = parF[n]
    path.reverse()
    n = parB[meet]
    while n is not None: path.append(n); n = parB[n]
    return path, mu, expanded
