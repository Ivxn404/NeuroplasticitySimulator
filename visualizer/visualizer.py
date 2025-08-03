# visualizer/visualizer.py

import matplotlib.pyplot as plt
import networkx as nx
import matplotlib.colors as mcolors

class Visualizer:
    def __init__(self, brain):
        self.brain = brain
        self.fig = None
        self.ax = None

    def draw(self):
        # Close previous figures to prevent memory leak warnings
        plt.close('all')

        G = nx.DiGraph()

        # Add neurons as nodes
        for neuron in self.brain.neurons:
            G.add_node(neuron.id, activation=neuron.activation, modulator=neuron.is_modulator)

        # Add synapses as edges with strength attribute
        for syn in self.brain.synapses:
            G.add_edge(syn.source.id, syn.target.id, strength=syn.strength)

        # Positions with spring layout
        pos = nx.spring_layout(G, seed=42)

        # Node colors: modulators get a distinct color, else map activation to colormap
        node_colors = []
        for n in G.nodes(data=True):
            if n[1]['modulator']:
                node_colors.append('gold')
            else:
                # Activation scaled to colormap
                c = n[1]['activation']
                # Use a blue to red colormap for activation
                node_colors.append(plt.cm.Reds(c))

        # Edge widths based on synapse strength
        edges = G.edges(data=True)
        edge_widths = [max(0.1, 5 * e[2]['strength']) for e in edges]

        # Edge colors also scaled (light gray to black)
        edge_colors = []
        for e in edges:
            strength = e[2]['strength']
            color_val = 0.3 + 0.7 * strength
            edge_colors.append((color_val, color_val, color_val))

        # Plot
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=600, ax=self.ax)
        nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color=edge_colors, arrowstyle='-|>', arrowsize=15, ax=self.ax)
        
        # Labels: neuron IDs, with (M) for modulators
        labels = {n[0]: f"{n[0]}{'(M)' if n[1]['modulator'] else ''}" for n in G.nodes(data=True)}
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=10, font_weight='bold', ax=self.ax)

        self.ax.set_title(f"Neuroplasticity Simulator - Timestep {self.brain.simulator.timestep if hasattr(self.brain, 'simulator') else '?'}", fontsize=16)
        self.ax.axis('off')
        plt.tight_layout()
        plt.show()
