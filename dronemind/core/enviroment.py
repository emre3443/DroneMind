import numpy as np
from .agent import DroneAgent

class Environment:
    def __init__(self, width=100, height=100, n_drones=20):
        self.width = width
        self.height = height
        self.drones = [
            DroneAgent(i, position=np.random.rand(2)*[width, height],
                       velocity=np.random.randn(2))
            for i in range(n_drones)
        ]

    def step(self):
        # Komşuları bul ve davranış uygula
        for drone in self.drones:
            neighbors = [d for d in self.drones if d.id != drone.id and np.linalg.norm(d.position - drone.position) < 20]
            drone.apply_behavior(neighbors)

        # Pozisyonları güncelle
        for drone in self.drones:
            drone.step(env_bounds=np.array([self.width, self.height]))
