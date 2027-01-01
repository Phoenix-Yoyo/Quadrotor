import torch
from rsl_rl.env.vec_env import VecEnv
from tensordict import TensorDict

from src.sim.quad_warp_sim import QuadWarpSim
from src.trajectories import CubicSplineInterpolator


class QuadEnv(VecEnv):
    def __init__(
        self, num_envs=1024, num_actions=4, max_episode_length=500, device="cuda:0"
    ):
        self.num_envs = num_envs
        self.num_actions = num_actions
        self.max_episode_length = max_episode_length
        self.episode_length_buf = torch.zeros(
            num_envs, device=device, dtype=torch.int64
        )
        self.device = device
        self.cfg = {}
        self.sim = QuadWarpSim(nworld=num_envs, device=device)
        self.traj = CubicSplineInterpolator(num_envs=num_envs, device=device)
        self.theta_max = torch.acos(torch.tensor(0.3420, device=self.device))
        self.target_pos, self.target_vel, self.target_acc = self.traj.reference(
            self.episode_length_buf * 0.01
        )
        q = self.rand_q()
        self.pos = torch.stack(
            [
                6 * torch.rand(self.num_envs, device=self.device) - 3,
                6 * torch.rand(self.num_envs, device=self.device) - 3,
                5 * torch.rand(self.num_envs, device=self.device) + 0.098,
                q[:, 0],
                q[:, 1],
                q[:, 2],
                q[:, 3],
            ],
            dim=-1,
        )
        self.vel = torch.stack(
            [
                8 * torch.rand(self.num_envs, device=self.device) - 4,
                8 * torch.rand(self.num_envs, device=self.device) - 4,
                8 * torch.rand(self.num_envs, device=self.device) - 4,
                8 * torch.rand(self.num_envs, device=self.device) - 4,
                8 * torch.rand(self.num_envs, device=self.device) - 4,
                8 * torch.rand(self.num_envs, device=self.device) - 4,
            ],
            dim=-1,
        )
        self.sim.reset(
            env_mask=torch.ones(self.num_envs, dtype=torch.bool, device=self.device),
            pos=self.pos,
            vel=self.vel,
        )
        self.pre_ctrl = torch.zeros(self.num_envs, self.num_actions, device=self.device)

    def get_observations(self) -> TensorDict:
        qpos, qvel, qacc = self.sim.get_state()
        qpos[:, 3:] = torch.where(
            (qpos[:, 3] < 0).unsqueeze(-1),
            -qpos[:, 3:],
            qpos[:, 3:],
        )

        return TensorDict(
            {
                "error_pos": self.target_pos - qpos[:, :3],
                "qpos_q": qpos[:, 3:],
                "error_vel": self.target_vel - qvel[:, :3],
                "qvel_q": qvel[:, 3:],
                "target_acc": self.target_acc,
                "pre_ctrl": self.pre_ctrl,
            },
            batch_size=[self.num_envs],
        )

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        actions_real = torch.stack(
            [
                (torch.clamp(actions[:, 0], -1, 1) + 1) / 2 * 4 * 14.715,
                (torch.clamp(actions[:, 1], -1, 1)) * 5,
                (torch.clamp(actions[:, 2], -1, 1)) * 5,
                (torch.clamp(actions[:, 3], -1, 1)) * 5,
            ],
            dim=-1,
        )
        for _ in range(5):
            self.sim.step(actions_real)
        self.target_pos, self.target_vel, self.target_acc = self.traj.reference(
            self.episode_length_buf * 0.01 + 0.01
        )
        qpos, qvel = self.sim.get_state()[:2]
        error_pos = self.target_pos - qpos[:, :3]
        error_pos_ = torch.abs(error_pos)
        qpos_q = torch.where(
            (qpos[:, 3] < 0).unsqueeze(-1),
            -qpos[:, 3:],
            qpos[:, 3:],
        )
        err_q = torch.cat(
            [torch.abs(1 - qpos_q[:, 0].unsqueeze(-1)), torch.abs(qpos_q[:, 1:4])],
            dim=-1,
        )
        err_w = torch.abs(qvel[:, 3:6])

        delta_action = torch.abs(actions - self.pre_ctrl)
        self.pre_ctrl = actions.clone()
        yaw = torch.abs(
            torch.atan2(
                2 * (qpos_q[:, 0] * qpos_q[:, 3] + qpos_q[:, 1] * qpos_q[:, 2]),
                1 - 2 * (qpos_q[:, 2] ** 2 + qpos_q[:, 3] ** 2),
            )
        )

        k1 = 0.5
        k2 = 0.5
        k3 = 0.6
        k4 = 2
        k5 = 1
        k6 = 1.5
        k7 = 0.5
        omega1 = 3
        omega2 = 3
        omega3 = 3
        omega4 = 0.1
        omega5 = 0.1
        omega6 = 0.3
        omega7 = 1.5

        reward = (
            omega1 * torch.exp(-k1 * error_pos_[:, 0])
            + omega2 * torch.exp(-k2 * error_pos_[:, 1])
            + omega3 * torch.exp(-k3 * error_pos_[:, 2])
            + omega4 * torch.exp(-k4 * err_q.sum(dim=-1))
            + omega5 * torch.exp(-k5 * err_w.sum(dim=-1))
            + omega6 * torch.exp(-k6 * delta_action.sum(dim=-1))
            + omega7 * torch.exp(-k7 * yaw)
        )

        r_33 = 1 - 2 * (qpos_q[:, 1] ** 2 + qpos_q[:, 2] ** 2)
        self.episode_length_buf += 1
        timeout = self.episode_length_buf >= self.max_episode_length

        done = (
            (r_33 < 0.117)
            | (error_pos_[:, 0] > 6.5)
            | (error_pos_[:, 1] > 6.5)
            | (error_pos_[:, 2] > 5.5)
            | ((qpos[:, 2] < 0.1) & (self.episode_length_buf > 50))
            | timeout
        )
        if done.any():
            self.reset(done)
        extra = {
            "time_outs": timeout,
            "log": {
                "tilt": (r_33 < 0.117).float().mean(),
                "err_x": (error_pos_[:, 0] > 6.5).float().mean(),
                "err_y": (error_pos_[:, 1] > 6.5).float().mean(),
                "err_z": (error_pos_[:, 2] > 5.5).float().mean(),
                "err_x_mean": error_pos_[:, 0].mean(),
                "err_y_mean": error_pos_[:, 1].mean(),
                "err_z_mean": error_pos_[:, 2].mean(),
                "delta_action_mean": delta_action.mean(),
                "yaw_mean": yaw.mean(),
            },
        }
        self.target_pos, self.target_vel, self.target_acc = self.traj.reference(
            self.episode_length_buf * 0.01
        )
        obs = self.get_observations()
        return obs, reward, done, extra

    def reset(self, done: torch.Tensor) -> None:
        self.traj.reset(env_mask=done)

        q = self.rand_q()
        self.pos[:] = torch.where(
            done.unsqueeze(-1),
            torch.stack(
                [
                    6 * torch.rand(self.num_envs, device=self.device) - 3,
                    6 * torch.rand(self.num_envs, device=self.device) - 3,
                    5 * torch.rand(self.num_envs, device=self.device) + 0.098,
                    q[:, 0],
                    q[:, 1],
                    q[:, 2],
                    q[:, 3],
                ],
                dim=-1,
            ),
            self.pos,
        )
        self.vel[:] = torch.where(
            done.unsqueeze(-1),
            torch.stack(
                [
                    8 * torch.rand(self.num_envs, device=self.device) - 4,
                    8 * torch.rand(self.num_envs, device=self.device) - 4,
                    8 * torch.rand(self.num_envs, device=self.device) - 4,
                    8 * torch.rand(self.num_envs, device=self.device) - 4,
                    8 * torch.rand(self.num_envs, device=self.device) - 4,
                    8 * torch.rand(self.num_envs, device=self.device) - 4,
                ],
                dim=-1,
            ),
            self.vel,
        )
        self.pre_ctrl = torch.where(
            done.unsqueeze(-1),
            torch.zeros(self.num_envs, self.num_actions, device=self.device),
            self.pre_ctrl,
        )
        self.episode_length_buf = torch.where(
            done,
            torch.zeros(self.num_envs, device=self.device, dtype=torch.int64),
            self.episode_length_buf,
        )
        self.sim.reset(env_mask=done, pos=self.pos, vel=self.vel)

    def rand_q(self):
        alpha_half = (
            self.theta_max * torch.rand(self.num_envs, device=self.device)
        ) / 2
        beta = 2 * torch.pi * torch.rand(self.num_envs, device=self.device)
        gamma_half = torch.pi * torch.rand(self.num_envs, device=self.device)

        qpos_q = torch.stack(
            [
                torch.cos(gamma_half) * torch.cos(alpha_half),
                (torch.cos(gamma_half) * torch.cos(beta) * torch.sin(alpha_half))
                - (torch.sin(gamma_half) * torch.sin(beta) * torch.sin(alpha_half)),
                (torch.cos(gamma_half) * torch.sin(beta) * torch.sin(alpha_half))
                + (torch.sin(gamma_half) * torch.cos(beta) * torch.sin(alpha_half)),
                torch.sin(gamma_half) * torch.cos(alpha_half),
            ],
            dim=-1,
        )

        return qpos_q
