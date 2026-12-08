from __future__ import annotations

import math
import pickle
from pathlib import Path

import networkx as nx


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371000 * math.asin(math.sqrt(a))


def snap(g, lat, lon):
    return min(g.nodes, key=lambda n: haversine_m(lat, lon, g.nodes[n]["y"], g.nodes[n]["x"]))


def build_matrices(g, nodes):
    nodes = list(dict.fromkeys(nodes))
    TT, DIST = {}, {}
    for src in nodes:
        t = nx.single_source_dijkstra_path_length(g, src, weight="travel_time")
        d = nx.single_source_dijkstra_path_length(g, src, weight="length")
        TT[src] = {n: t[n] / 60 if n in t else math.inf for n in nodes}
        DIST[src] = {n: d.get(n, math.inf) for n in nodes}
    return TT, DIST


def load_or_build_matrices(g, nodes, cache_file):
    cache_file = Path(cache_file)
    nodes = list(nodes)
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            cached = pickle.load(f)
        if cached["nodes"] == nodes:
            return cached["TT"], cached["DIST"]
    TT, DIST = build_matrices(g, nodes)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump({"nodes": nodes, "TT": TT, "DIST": DIST}, f)
    return TT, DIST