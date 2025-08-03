# simulation.py

from brain_graph import BrainGraph
import random

class Simulator:
    def __init__(self, num_neurons=20):
        self.brain = BrainGraph(num_neurons)
        self.brain.simulator = self
        self.timestep = 0
        from visualizer.visualizer import Visualizer
        self.visualizer = Visualizer(self.brain)

        self.learned_patterns = {}
        self.repetition_counts = {}
        self.recall_threshold = 3

    def feed_input(self, input_ids):
        for neuron_id in input_ids:
            neuron = self.brain.get_neuron_by_id(neuron_id)
            if neuron:
                neuron.activate()

    def try_recall(self, cue_ids):
        for pattern in self.learned_patterns:
            if all(cue in pattern for cue in cue_ids):
                print(f"🔁 Recall triggered: {pattern} from cue {cue_ids}")
                return list(pattern)
        return cue_ids

    def get_modulatory_factor(self):
        mod_activations = [n.activation for n in self.brain.neurons if n.is_modulator]
        if not mod_activations:
            return 1.0
        avg = sum(mod_activations) / len(mod_activations)
        return 0.1 + 1.9 * avg  # scale 0-1 activation to 0.1-2.0 factor

    def propagate(self):
        learning_rate = self.get_modulatory_factor()
        for syn in self.brain.synapses:
            if syn.source.activation > 0.5:
                target = syn.target
                target.activation += syn.strength
                syn.last_fired = self.timestep
                syn.reinforce(learning_rate)
            else:
                syn.weaken()

        for neuron in self.brain.neurons:
            neuron.activation = min(1.0, neuron.activation)

    def decay_neurons(self):
        for neuron in self.brain.neurons:
            neuron.decay()

    def step(self, input_ids=None):
        print(f"\n--- Timestep {self.timestep} ---")
        self.brain.reset_activations()

        if input_ids:
            pattern_key = tuple(sorted(input_ids))
            self.repetition_counts[pattern_key] = self.repetition_counts.get(pattern_key, 0) + 1
            if self.repetition_counts[pattern_key] >= self.recall_threshold:
                self.learned_patterns[pattern_key] = input_ids

            input_ids = self.try_recall(input_ids)

            print(f"Feeding input: {input_ids}")
            self.feed_input(input_ids)

        self.propagate()

        for neuron in self.brain.neurons:
            neuron.update_history()

        self.decay_neurons()
        self.timestep += 1

        for neuron in self.brain.neurons:
            print(f"Neuron {neuron.id} (Modulator={neuron.is_modulator}): activation={neuron.activation:.2f}")

        if self.timestep % 5 == 0:
            self.visualizer.draw()

        
