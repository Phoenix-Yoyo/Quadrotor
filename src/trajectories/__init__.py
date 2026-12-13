import numpy as np

class Lissajous:
    def __init__(self, a=1, b=1, c=1, delta=0, z=1.5, A=2.5, B=2.5, C=0, omega=0.6):
        self.a = a
        self.b = b
        self.c = c
        self.delta = delta
        self.z = z
        self.A = A
        self.B = B
        self.C = C
        self.omega = omega

    def get_point(self, t):
        x = self.A * np.sin(self.a * self.omega * t + self.delta)
        y = self.B * np.sin(self.b * self.omega * t)
        z = self.z + self.C * np.sin(self.c * self.omega * t)
        return np.array([x, y, z])

    def get_velocity(self, t):
        dx = self.A * self.a * self.omega * np.cos(self.a * self.omega * t + self.delta)
        dy = self.B * self.b * self.omega * np.cos(self.b * self.omega * t)
        dz = self.C * self.c * self.omega * np.cos(self.c * self.omega * t)
        return np.array([dx, dy, dz])

    def get_acceleration(self, t):
        ddx = -self.A * (self.a * self.omega) ** 2 * np.sin(self.a * self.omega * t + self.delta)
        ddy = -self.B * (self.b * self.omega) ** 2 * np.sin(self.b * self.omega * t)
        ddz = -self.C * (self.c * self.omega) ** 2 * np.sin(self.c * self.omega * t)
        return np.array([ddx, ddy, ddz])

    def time_scaling(self, t, T_ramp):
        if t < T_ramp:
            return t / 2 - T_ramp / (2 * np.pi) * np.sin(np.pi * t / T_ramp), (1 - np.cos((np.pi * t) / T_ramp)) / 2, np.pi / (2 * T_ramp) * np.sin((np.pi * t) / T_ramp)
        return t - T_ramp / 2, 1, 0

    def reference(self, t, T_ramp=3):
        t_scaled, dt_scaled, ddt_scaled = self.time_scaling(t, T_ramp)
        pos = self.get_point(t_scaled)
        vel = self.get_velocity(t_scaled) * dt_scaled
        acc = self.get_acceleration(t_scaled) * dt_scaled**2 + self.get_velocity(t_scaled) * ddt_scaled
        return pos, vel, acc