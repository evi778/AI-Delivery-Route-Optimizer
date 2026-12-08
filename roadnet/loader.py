from functools import lru_cache
from pathlib import Path
import osmnx as ox

DATA = Path(__file__).resolve().parent.parent / "data" / "kumanovo.graphml"

@lru_cache(maxsize=1)
def get_graph(place="Kumanovo, North Macedonia"):
    if DATA.exists():
        return ox.load_graphml(DATA)
    g = ox.graph_from_place(place, network_type="drive")
    g = ox.truncate.largest_component(g, strongly=True)   # every pair reachable
    g = ox.routing.add_edge_speeds(g)
    g = ox.routing.add_edge_travel_times(g)
    DATA.parent.mkdir(exist_ok=True)
    ox.save_graphml(g, DATA)
    return g

# get_graph()