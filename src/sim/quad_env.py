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
        self.target = torch.stack(
            [
                6 * torch.rand(self.num_envs, device=self.device) - 3,
                6 * torch.rand(self.num_envs, device=self.device) - 3,
                4 * torch.rand(self.num_envs, device=self.device) + 1,
            ],
            dim=-1,
        )
        self.ctrl = None

    def get_observations(self) -> TensorDict:
        qpos, qvel = self.sim.get_state()

        return TensorDict(
            {
                "error": self.target - qpos[:, :3],
                "qpos_q": qpos[:, 3:],
                "qvel": qvel,
            },
            batch_size=[self.num_envs],
        )

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        actions_real = ((torch.clamp(actions, -1, 1) + 1) / 2) * 14.715
        self.sim.step(actions_real)
        obs = self.get_observations()
        error = torch.abs(obs["error"])
        qpos_q = obs["qpos_q"]
        qvel = obs["qvel"]
        err_q = torch.cat(
            [torch.abs(1 - qpos_q[:, 0].unsqueeze(-1)), torch.abs(qpos_q[:, 1:4])],
            dim=-1,
        )
        err_w = torch.abs(qvel[:, 3:6])

        k1 = 0.1875
        k2 = 0.14
        k3 = 1
        omega1 = 3
        omega2 = 0.1
        omega3 = 0.2

        reward = (
            omega1 * torch.exp(-k1 * error.sum(dim=-1))
            + omega2 * torch.exp(-k2 * err_q.sum(dim=-1))
            + omega3 * torch.exp(-k3 * err_w.sum(dim=-1))
        )

        r_33 = 1 - 2 * (qpos_q[:, 1] ** 2 + qpos_q[:, 2] ** 2)
        timeout = self.episode_length_buf >= self.max_episode_length
        done = (
            (r_33 < 0.642)
            | (error[:, 0] > 6.5)
            | (error[:, 1] > 6.5)
            | (error[:, 2] > 5.5)
            | timeout
        )
        if done.any():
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
            self.sim.reset(env_mask=done)
            obs = self.get_observations()

        self.episode_length_buf = torch.where(
            done,
            torch.zeros(self.num_envs, device=self.device, dtype=torch.int64),
            self.episode_length_buf + 1,
        )

        extra = {"time_outs": timeout}
        return obs, reward, done, extra
