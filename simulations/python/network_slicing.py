"""Simulation de Network Slicing 5G avec SimPy."""
import simpy
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

SLICES = {
    'eMBB':  {'bandwidth_gbps': 20.0, 'latency_ms': 4,   'priority': 2},
    'URLLC': {'bandwidth_gbps': 1.0,  'latency_ms': 0.5, 'priority': 1},
    'mMTC':  {'bandwidth_gbps': 0.5,  'latency_ms': 100, 'priority': 3},
}

class NetworkSlice:
    def __init__(self, env, name, config):
        self.env      = env
        self.name     = name
        self.config   = config
        self.resource = simpy.Resource(env, capacity=10)
        self.stats    = defaultdict(list)

    def handle_request(self, req_id, size_mb):
        with self.resource.request(priority=self.config['priority']) as req:
            yield req
            t_start   = self.env.now
            proc_time = (size_mb / (self.config['bandwidth_gbps'] * 1000)) + \
                        self.config['latency_ms'] / 1000
            yield self.env.timeout(proc_time)
            latency = (self.env.now - t_start) * 1000
            self.stats['latency'].append(latency)
            self.stats['time'].append(self.env.now)

def run_simulation(until=100):
    env    = simpy.Environment()
    slices = {name: NetworkSlice(env, name, cfg) for name, cfg in SLICES.items()}
    np.random.seed(42)

    def traffic_generator(env, slice_obj, arrival_rate):
        req_id = 0
        while True:
            yield env.timeout(np.random.exponential(1/arrival_rate))
            size_mb = np.random.exponential(10)
            env.process(slice_obj.handle_request(req_id, size_mb))
            req_id += 1

    for name, s in slices.items():
        env.process(traffic_generator(env, s, arrival_rate=5))

    env.run(until=until)

    print("=== Network Slicing Simulation ===")
    for name, s in slices.items():
        if s.stats['latency']:
            avg_lat = np.mean(s.stats['latency'])
            print(f"  {name:<6}: {len(s.stats['latency'])} reqs | latence moy={avg_lat:.2f}ms | cible={SLICES[name]['latency_ms']}ms")

if __name__ == '__main__':
    run_simulation()
