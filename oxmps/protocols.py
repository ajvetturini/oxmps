

class SimulationProtocol:
    def __init__(self, name):
        self.name = name
        self.protocol = []

    def _add(self, protocol):
        """ Adds a protocol to the simulation pipeline """
        self.protocol.append(protocol)

    def add_minimization(self, **kwargs):
        self._add(MinimizationProtocol(**kwargs))

    def add_relaxation(self, **kwargs):
        self._add(RelaxationProtocol(**kwargs))

    def add_simulation(self, **kwargs):
        self._add(MDProtocol(**kwargs))


class MinimizationProtocol:
    def __init__(self, **kwargs):
        pass

class RelaxationProtocol:
    def __init__(self, **kwargs):
        pass

class MDProtocol:
    def __init__(self, **kwargs):
        pass
