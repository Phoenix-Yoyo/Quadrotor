from datetime import datetime

import torch
from rsl_rl.runners import OnPolicyRunner

from src.sim.quad_env import QuadEnv


class RLController:
    def __init__(
        self,
        device="cuda:0",
    ):
        self.device = device

    def train(
        self,
        num_envs=4096,
        max_episode_length=500,
        entropy_coef=0.001,
        num_learning_iterations=1000,
        init_at_random_ep_len=True,
        continue_training=False,
        path: str | None = None,
        file_name: str | None = None,
    ):
        log_dir = (
            f"logs/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            if path is None
            else path
        )

        env = QuadEnv(
            num_envs=num_envs,
            max_episode_length=max_episode_length,
            device=self.device,
        )
        runner = OnPolicyRunner(
            env=env,
            train_cfg={
                "obs_groups": {
                    "actor": [
                        "error_pos",
                        "qpos_q",
                        "error_vel",
                        "qvel_q",
                        "target_acc",
                        "pre_ctrl",
                    ],
                    "critic": [
                        "error_pos",
                        "qpos_q",
                        "error_vel",
                        "qvel_q",
                        "target_acc",
                        "pre_ctrl",
                    ],
                },
                "num_steps_per_env": 32,
                "save_interval": 100,
                "algorithm": {
                    "class_name": "PPO",
                    "entropy_coef": entropy_coef,
                    "desired_kl": 0.01,
                },
                "actor": {
                    "class_name": "MLPModel",
                    "distribution_cfg": {"class_name": "GaussianDistribution"},
                    "obs_normalization": True,
                },
                "critic": {"class_name": "MLPModel", "obs_normalization": True},
            },
            device=self.device,
            log_dir=log_dir,
        )

        if continue_training:
            if path is None or file_name is None:
                raise ValueError("path and file_name are required when continue_training is enabled")
            runner.load(path=f"{path}/{file_name.removesuffix('.pt')}.pt")

        runner.learn(
            num_learning_iterations=num_learning_iterations,
            init_at_random_ep_len=init_at_random_ep_len,
        )

        runner.export_policy_to_jit(path=f"{log_dir}/exported")

    def load(self, path: str):
        self.model = torch.jit.load(f=path, map_location=self.device)
        self.model.eval()

    def eval(self, obs):
        obs = torch.from_numpy(obs).to(self.device)
        with torch.inference_mode():
            return self.model(obs).cpu().numpy()
