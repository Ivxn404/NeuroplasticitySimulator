# neurons.py

class Neuron:
    def __init__(self, neuron_id, decay_rate=0.1, history_length=5, is_modulator=False):
        self.id = neuron_id
        self.activation = 0.0
        self.decay_rate = decay_rate
        self.activation_history = []
        self.history_length = history_length
        self.is_modulator = is_modulator  # New flag for modulatory neurons

    def activate(self, level=0.9):
        if not self.is_modulator:
            self.activation = max(self.activation, level)

    def decay(self):
        self.activation -= self.decay_rate
        if self.activation < 0:
            self.activation = 0

    def update_history(self):
        self.activation_history.append(self.activation)
        if len(self.activation_history) > self.history_length:
            self.activation_history.pop(0)

    def recent_activity(self):
        if not self.activation_history:
            return 0
        return sum(self.activation_history) / len(self.activation_history)

class Synapse:
    def __init__(self, source, target, strength=0.5):
        self.source = source
        self.target = target
        self.strength = strength
        self.last_fired = -1

    def reinforce(self, learning_rate=1.0):
        # Skip modulator neurons
        if self.source.is_modulator or self.target.is_modulator:
            return

        src_activity = self.source.recent_activity()
        tgt_activity = self.target.recent_activity()
        correlation = src_activity * tgt_activity

        self.strength += 0.01 * correlation * learning_rate
        self.strength = min(1.0, max(0.01, self.strength))

    def weaken(self):
        self.strength *= 0.99
        self.strength = max(0.01, self.strength)
