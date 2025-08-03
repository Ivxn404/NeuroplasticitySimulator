# brain_graph.py

from neurons import Neuron, Synapse

class BrainGraph:
    def __init__(self, num_neurons=20):
        self.neurons = []
        self.synapses = []

        for i in range(num_neurons):
            # First two neurons are modulators
            is_modulator = (i == 0 or i == 1)
            neuron = Neuron(i, is_modulator=is_modulator)
            self.neurons.append(neuron)

        # For demo, create some initial synapses excluding modulators as targets
        for source in self.neurons:
            for target in self.neurons:
                if source != target and not target.is_modulator:
                    syn = Synapse(source, target, strength=0.3)
                    self.synapses.append(syn)

    def get_neuron_by_id(self, neuron_id):
        for neuron in self.neurons:
            if neuron.id == neuron_id:
                return neuron
        return None

    def reset_activations(self):
        for neuron in self.neurons:
            # Modulator neurons keep their activation for gradual changes
            if not neuron.is_modulator:
                neuron.activation = 0.0
