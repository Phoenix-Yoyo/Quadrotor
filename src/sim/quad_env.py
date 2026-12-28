import torch
from rsl_rl.env.vec_env import VecEnv
from tensordict import TensorDict

from src.sim.quad_warp_sim import QuadWarpSim


class QuadEnv(VecEnv):
    def __init__(
        self, num_envs=1024, num_actions=4, max_episode_length=30000, device="cuda:0"
    ):
        self.num_envs = num_envs
        self.num_actions = num_actions
        self.max_episode_length = max_episode_length
        self.episode_length_buf = torch.zeros(
            num_envs, device=device, dtype=torch.int64
        )
        self.device = device
        self.cfg = {}
        self.sim = QuadWarpSim(nworld=num_envs)
        self.theta_max = torch.acos(torch.tensor(0.117, device=self.device))
        self.target = torch.stack(
            [
                6 * torch.rand(self.num_envs, device=self.device) - 3,
                6 * torch.rand(self.num_envs, device=self.device) - 3,
                4 * torch.rand(self.num_envs, device=self.device) + 1,
            ],
            dim=-1,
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
        self.sim.reset(
            env_mask=torch.ones(self.num_envs, dtype=torch.bool, device=self.device),
            pos=self.pos,
        )
        self.pre_ctrl = torch.zeros(self.num_envs, self.num_actions, device=self.device)

    def get_observations(self) -> TensorDict:
        qpos, qvel = self.sim.get_state()

        return TensorDict(
            {
                "error": self.target - qpos[:, :3],
                "qpos_q": qpos[:, 3:],
                "qvel": qvel,
                "pre_ctrl": self.pre_ctrl,
            },
            batch_size=[self.num_envs],
        )

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        actions_real = ((torch.clamp(actions, -1, 1) + 1) / 2) * 14.715
        for _ in range(10):
            self.sim.step(actions_real)
        qpos, qvel = self.sim.get_state()
        error = self.target - qpos[:, :3]
        error = torch.abs(error)
        qpos_q = qpos[:, 3:]
        err_q = torch.cat(
            [torch.abs(1 - qpos_q[:, 0].unsqueeze(-1)), torch.abs(qpos_q[:, 1:4])],
            dim=-1,
        )
        err_w = torch.abs(qvel[:, 3:6])

        delta_action = torch.abs(actions - self.pre_ctrl)
        self.pre_ctrl = actions.clone()

        k1 = 0.5625
        k2 = 0.14
        k3 = 1
        k4 = 0.5
        omega1 = 3
        omega2 = 0.3
        omega3 = 0.3
        omega4 = 0.3

        reward = (
            omega1 * torch.exp(-k1 * error.sum(dim=-1))
            + omega2 * torch.exp(-k2 * err_q.sum(dim=-1))
            + omega3 * torch.exp(-k3 * err_w.sum(dim=-1))
            + omega4 * torch.exp(-k4 * delta_action.sum(dim=-1))
        )

        r_33 = 1 - 2 * (qpos_q[:, 1] ** 2 + qpos_q[:, 2] ** 2)
        timeout = self.episode_length_buf >= self.max_episode_length

        done = (
            (r_33 < 0.117)
            | (error[:, 0] > 6.5)
            | (error[:, 1] > 6.5)
            | (error[:, 2] > 5.5)
            | ((qpos[:, 2] < 0.1) & (self.episode_length_buf > 50))
            | timeout
        )
        if done.any():
            self.reset(done)
        self.episode_length_buf = torch.where(
            done,
            torch.zeros(self.num_envs, device=self.device, dtype=torch.int64),
            self.episode_length_buf + 1,
        )
        extra = {
            "time_outs": timeout,
            "log": {
                "tilt": (r_33 < 0.117).float().mean(),
                "err_x": (error[:, 0] > 6.5).float().mean(),
                "err_y": (error[:, 1] > 6.5).float().mean(),
                "err_z": (error[:, 2] > 5.5).float().mean(),
                "err_x_mean": error[:, 0].mean(),
                "err_y_mean": error[:, 1].mean(),
                "err_z_mean": error[:, 2].mean(),
                "delta_action_mean": delta_action.mean(),
            },
        }
        obs = self.get_observations()
        return obs, reward, done, extra

    def reset(self, done: torch.Tensor) -> None:
        self.target[:] = torch.where(
            done.unsqueeze(-1),
            torch.stack(
                [
                    6 * torch.rand(self.num_envs, device=self.device) - 3,
                    6 * torch.rand(self.num_envs, device=self.device) - 3,
                    4 * torch.rand(self.num_envs, device=self.device) + 1,
                ],
                dim=-1,
            ),
            self.target,
        )

        q = self.rand_q()
        self.pos[:] = torch.where(
            done.unsqueeze(-1),
            torch.stack(
                [
                    6 * torch.rand(self.num_envs, device=self.device) - 3,
                    6 * torch.rand(self.num_envs, device=self.device) - 3,
                    4 * torch.rand(self.num_envs, device=self.device) + 1,
                    q[:, 0],
                    q[:, 1],
                    q[:, 2],
                    q[:, 3],
                ],
                dim=-1,
            ),
            self.pos,
        )
        self.pre_ctrl = torch.where(
            done.unsqueeze(-1),
            torch.zeros(self.num_envs, self.num_actions, device=self.device),
            self.pre_ctrl,
        )
        self.sim.reset(env_mask=done, pos=self.pos)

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
