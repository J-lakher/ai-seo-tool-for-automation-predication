import itertools, networkx as nx, matplotlib.pyplot as plt

def build_topic_graph(keywords):
    nodes = set()
    edges = set()
    kws = [k.lower() for k in keywords]
    for a, b in itertools.combinations(kws, 2):
        if any(w in b for w in a.split()) or any(w in a for w in b.split()):
            edges.add((a,b))
            nodes.add(a); nodes.add(b)
    return list(edges)

def draw_topic_graph(edges):
    G = nx.Graph()
    G.add_edges_from(edges)
    fig = plt.figure(figsize=(6,6))
    pos = nx.spring_layout(G, seed=42)
    nx.draw(G, pos, with_labels=True, node_size=600, font_size=8)
    return fig
