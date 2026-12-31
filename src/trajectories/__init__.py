import numpy as np
import torch


class Lissajous:
    def __init__(
        self,
        a=1,
        b=1,
        c=1,
        delta_x=0.0,
        delta_y=0.0,
        delta_z=0.0,
        z=1.5,
        A=2.5,
        B=2.5,
        C=0.0,
        omega=0.6,
    ):
        self.a = a
        self.b = b
        self.c = c
        self.delta_x = delta_x
        self.delta_y = delta_y
        self.delta_z = delta_z
        self.z = z
        self.A = A
        self.B = B
        self.C = C
        self.omega = omega

    def get_point(self, t):
        x = self.A * np.sin(self.a * self.omega * t + self.delta_x)
        y = self.B * np.sin(self.b * self.omega * t + self.delta_y)
        z = self.z + self.C * np.sin(self.c * self.omega * t + self.delta_z)
        return np.array([x, y, z])

    def get_velocity(self, t):
        dx = (
            self.A
            * self.a
            * self.omega
            * np.cos(self.a * self.omega * t + self.delta_x)
        )
        dy = (
            self.B
            * self.b
            * self.omega
            * np.cos(self.b * self.omega * t + self.delta_y)
        )
        dz = (
            self.C
            * self.c
            * self.omega
            * np.cos(self.c * self.omega * t + self.delta_z)
        )
        return np.array([dx, dy, dz])

    def get_acceleration(self, t):
        ddx = (
            -self.A
            * (self.a * self.omega) ** 2
            * np.sin(self.a * self.omega * t + self.delta_x)
        )
        ddy = (
            -self.B
            * (self.b * self.omega) ** 2
            * np.sin(self.b * self.omega * t + self.delta_y)
        )
        ddz = (
            -self.C
            * (self.c * self.omega) ** 2
            * np.sin(self.c * self.omega * t + self.delta_z)
        )
        return np.array([ddx, ddy, ddz])

    def time_scaling(self, t, T_ramp):
        if t < T_ramp:
            return (
                t / 2 - T_ramp / (2 * np.pi) * np.sin(np.pi * t / T_ramp),
                (1 - np.cos((np.pi * t) / T_ramp)) / 2,
                np.pi / (2 * T_ramp) * np.sin((np.pi * t) / T_ramp),
            )
        return t - T_ramp / 2, 1, 0

    def reference(self, t, T_ramp=3):
        t_scaled, dt_scaled, ddt_scaled = self.time_scaling(t, T_ramp)
        pos = self.get_point(t_scaled)
        vel = self.get_velocity(t_scaled) * dt_scaled
        acc = (
            self.get_acceleration(t_scaled) * dt_scaled**2
            + self.get_velocity(t_scaled) * ddt_scaled
        )
        return pos, vel, acc


class CubicSplineInterpolator:
    def __init__(
        self,
        waypoints=None,
        num_envs=4096,
        num_points=3,
        avg_speed=1.5,
        device="cuda:0",
    ):
        self.waypoints = waypoints
        self.num_envs = num_envs
        self.device = device
        self.num_points = num_points
        self.avg_speed = avg_speed
        if self.waypoints is None:
            self.waypoints = torch.stack(
                [
                    6 * torch.rand(self.num_envs, self.num_points, device=self.device)
                    - 3,
                    6 * torch.rand(self.num_envs, self.num_points, device=self.device)
                    - 3,
                    5 * torch.rand(self.num_envs, self.num_points, device=self.device)
                    + 0.098,
                ],
                dim=-1,
            ).to(self.device)
        self.h = torch.clamp(
            torch.linalg.norm(
                self.waypoints[:, 1:, :] - self.waypoints[:, :-1, :], dim=-1
            )
            / self.avg_speed,
            0.1,
            3.0,
        )
        self.t = torch.cat(
            [
                torch.zeros(self.num_envs, 1, device=self.device),
                torch.cumsum(self.h, dim=-1),
            ],
            dim=-1,
        )
        self.solve()

    def solve(self):
        A = torch.zeros(
            self.num_envs, self.num_points, self.num_points, device=self.device
        )
        rhs = torch.zeros(self.num_envs, self.num_points, 3, device=self.device)
        A[:, 0, 0] = 2 * self.h[:, 0]
        A[:, 0, 1] = self.h[:, 0]
        rhs[:, 0, :] = 3 * (
            (self.waypoints[:, 1, :] - self.waypoints[:, 0, :])
            / self.h[:, 0].unsqueeze(-1)
        )
        for i in range(1, self.num_points - 1):
            A[:, i, i - 1] = self.h[:, i - 1]
            A[:, i, i] = 2 * (self.h[:, i - 1] + self.h[:, i])
            A[:, i, i + 1] = self.h[:, i]
            rhs[:, i, :] = 3 * (
                (self.waypoints[:, i + 1, :] - self.waypoints[:, i, :])
                / self.h[:, i].unsqueeze(-1)
                - (self.waypoints[:, i, :] - self.waypoints[:, i - 1, :])
                / self.h[:, i - 1].unsqueeze(-1)
            )
        A[:, -1, -2] = self.h[:, -1]
        A[:, -1, -1] = 2 * self.h[:, -1]
        rhs[:, -1, :] = -3 * (
            (self.waypoints[:, -1, :] - self.waypoints[:, -2, :])
            / self.h[:, -1].unsqueeze(-1)
        )
        c = torch.linalg.solve(A, rhs)
        self.a = self.waypoints[:, :-1, :]
        self.b = (
            (self.waypoints[:, 1:, :] - self.waypoints[:, :-1, :])
            / self.h.unsqueeze(-1)
        ) - (self.h.unsqueeze(-1) * (2 * c[:, :-1, :] + c[:, 1:, :]) / 3)
        self.c_seg = c[:, :-1, :]
        self.d = (c[:, 1:, :] - c[:, :-1, :]) / (3 * self.h.unsqueeze(-1))

    def reference(self, t: torch.Tensor):
        idx = torch.clamp(
            torch.searchsorted(self.t, t.unsqueeze(-1), right=True) - 1,
            0,
            self.num_points - 2,
        ).squeeze(-1)
        batch_idx = torch.arange(self.num_envs, device=self.device)
        a = self.a[batch_idx, idx, :]
        b = self.b[batch_idx, idx, :]
        c = self.c_seg[batch_idx, idx, :]
        d = self.d[batch_idx, idx, :]
        t_start = self.t[batch_idx, idx]
        dt = (torch.clamp_max(t, self.t[:, -1]) - t_start).unsqueeze(-1)

        pos = a + b * dt + c * dt**2 + d * dt**3
        vel = b + 2 * c * dt + 3 * d * dt**2
        acc = 2 * c + 6 * d * dt

        vel = torch.where(
            (t >= self.t[:, -1]).unsqueeze(-1), torch.zeros_like(vel), vel
        )

        acc = torch.where(
            (t >= self.t[:, -1]).unsqueeze(-1), torch.zeros_like(acc), acc
        )
        return pos, vel, acc

    def reset(self, env_mask=None):
        if env_mask is None:
            env_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.waypoints[:] = torch.where(
            env_mask.unsqueeze(-1).unsqueeze(-1),
            torch.stack(
                [
                    6 * torch.rand(self.num_envs, self.num_points, device=self.device)
                    - 3,
                    6 * torch.rand(self.num_envs, self.num_points, device=self.device)
                    - 3,
                    5 * torch.rand(self.num_envs, self.num_points, device=self.device)
                    + 1.0,
                ],
                dim=-1,
            ),
            self.waypoints,
        )

        self.h[:] = torch.where(
            env_mask.unsqueeze(-1),
            torch.clamp(
                torch.linalg.norm(
                    self.waypoints[:, 1:, :] - self.waypoints[:, :-1, :], dim=-1
                )
                / self.avg_speed,
                0.1,
                3.0,
            ),
            self.h,
        )

        self.t[:] = torch.where(
            env_mask.unsqueeze(-1),
            torch.cat(
                [
                    torch.zeros(self.num_envs, 1, device=self.device),
                    torch.cumsum(self.h, dim=-1),
                ],
                dim=-1,
            ),
            self.t,
        )

        self.solve()
