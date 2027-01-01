import argparse

from rsl_rl.runners import OnPolicyRunner

from src.sim.quad_env import QuadEnv

argument_parser = argparse.ArgumentParser(description="RL Controller Get Model")
argument_parser.add_argument(
    "--path", type=str, required=True, help="Path of the model"
)
argument_parser.add_argument(
    "--filename", type=str, required=True, help="Filename of the model"
)
argument_parser.add_argument(
    "--device", type=str, default="cuda:0", help="Device to use for inference"
)
args = argument_parser.parse_args()

num_envs = 1
max_episode_length = 500
entropy_coef = 0.001

env = QuadEnv(
    num_envs=num_envs,
    max_episode_length=max_episode_length,
    device=args.device,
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
            "desired_kl": 0.002,
        },
        "actor": {
            "class_name": "MLPModel",
            "distribution_cfg": {"class_name": "GaussianDistribution"},
            "obs_normalization": True,
        },
        "critic": {"class_name": "MLPModel", "obs_normalization": True},
    },
    device=args.device,
)

runner.load(path=f"{args.path}/{args.filename.removesuffix('.pt')}.pt")

runner.export_policy_to_jit(
    path=f"{args.path}/exported", filename=f"policy_{args.filename.removesuffix('.pt')}.pt"
)
