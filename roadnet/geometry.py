from math import radians, sin, cos, asin, sqrt

def edge_cost(g, u, v, weight="length"):    # dijkstra call
    return min(d[weight] for d in g[u][v].values())

def haversine_m(g, a, b):   # straight-line distance between two points on Earth
    la1, lo1 = radians(g.nodes[a]["y"]), radians(g.nodes[a]["x"])
    la2, lo2 = radians(g.nodes[b]["y"]), radians(g.nodes[b]["x"])
    h = sin((la2-la1)/2)**2 + cos(la1)*cos(la2)*sin((lo2-lo1)/2)**2
    return 2 * 6371000 * asin(sqrt(h))

def make_heuristic(g, weight):
    vmax = max(d["speed_kph"] for *_, d in g.edges(data=True)) / 3.6
    if weight == "travel_time":
        return lambda n, goal: haversine_m(g, n, goal) / vmax          # seconds (time)
    return lambda n, goal: haversine_m(g, n, goal)    # length / road_penalty (factor >= 1) (distance)