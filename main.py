# main.py

from simulation import Simulator
from visualizer.graph_plot import plot_brain
import time

# Create the simulator with 10 neurons
sim = Simulator(num_neurons=10)

# Define input patterns (repeat to reinforce learning)
patterns = [
    [0, 1],     # pattern 1
    [2, 3],     # pattern 2
    [1, 4],     # pattern 3
]

# Run for 15 timesteps
for t in range(100):
    # Pick a repeating pattern every 3 timesteps
    pattern = patterns[t % len(patterns)]
    sim.step(input_ids=pattern)
    plot_brain(sim.brain.neurons, sim.brain.synapses, sim.timestep)
    time.sleep(0.5)  # Optional: Slow down for readability


