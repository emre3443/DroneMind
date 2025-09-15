import numpy as np

class DroneAgent:
    def __init__(self, drone_id, position, velocity=None, energy=100.0):
        self.id = drone_id
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity if velocity else [0.0, 0.0], dtype=float)
        self.energy = energy
        self.alive = True

    def step(self, env_bounds):
        if not self.alive:
            return

        # Enerji harcaması
        self.energy -= 0.1
        if self.energy <= 0:
            self.energy = 0
            self.alive = False
            return

        # Pozisyon güncelle
        self.position += self.velocity

        # Sınır kontrolü
        self.position = np.clip(self.position, [0, 0], env_bounds)

    def apply_behavior(self, neighbors):
        # Basit sürü davranışları (alignment + cohesion + separation)
        if not neighbors:
            return

        avg_velocity = np.mean([n.velocity for n in neighbors], axis=0)
        avg_position = np.mean([n.position for n in neighbors], axis=0)

        # hedef hız = ortalama yöne yaklaş + merkezlen - çok yakınsa uzaklaş
        separation = np.mean([self.position - n.position for n in neighbors if np.linalg.norm(self.position-n.position) < 5], axis=0, initial=0)

        self.velocity += (avg_velocity*0.05 + (avg_position - self.position)*0.01 + separation*0.1)

        # hızı sınırlama
        speed = np.linalg.norm(self.velocity)
        if speed > 2.0:
            self.velocity = (self.velocity / speed) * 2.0
