# visualizer/graph_plot.py

import matplotlib.pyplot as plt # type: ignore
import networkx as nx # type: ignore

def plot_brain(neurons, synapses, timestep):
    G = nx.DiGraph()

    # Add nodes with activation as color
    for neuron in neurons:
        G.add_node(neuron.id, activation=neuron.activation)

    # Add edges with strength as width
    for syn in synapses:
        if syn.strength > 0.05:
            G.add_edge(syn.source.id, syn.target.id, weight=syn.strength)

    pos = nx.spring_layout(G, seed=42)

    activations = [G.nodes[n]['activation'] for n in G.nodes]
    edge_weights = [G[u][v]['weight'] for u, v in G.edges]

    plt.figure(figsize=(8, 6))
    nx.draw(
        G, pos,
        with_labels=True,
        node_color=activations,
        edge_color='gray',
        width=edge_weights,
        node_size=600,
        cmap=plt.cm.plasma,
        vmin=0.0, vmax=1.0
    )
    plt.title(f"Neuroplasticity Graph – Timestep {timestep}")
    plt.show()
