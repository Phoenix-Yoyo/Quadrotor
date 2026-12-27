from rsl_rl.runners import OnPolicyRunner
from src.sim.quad_env import QuadEnv
from datetime import datetime
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_episode_length", type=int, default=30000)
parser.add_argument("--device", type=str, default="cuda:0")
args = parser.parse_args()
    
env = QuadEnv(num_envs=args.num_envs, max_episode_length=args.max_episode_length, device=args.device)
runner = OnPolicyRunner(
    env=env,
    train_cfg={
        "obs_groups": {
            "actor": ["error", "qpos_q", "qvel"],
            "critic": ["error", "qpos_q", "qvel"],
        },
        "num_steps_per_env": 32,
        "save_interval": 100,
        "algorithm": {
            "class_name": "PPO",
            "entropy_coef": 0.001,
        },
        "actor": {
            "class_name": "MLPModel",
            "distribution_cfg": {
                "class_name": "GaussianDistribution"
            }
        },
        "critic": {
            "class_name": "MLPModel"
        },
    },
    device="cuda:0",
    log_dir=f"logs/{datetime.now().strftime('%Y%m%d_%H%M%S')}",
)

runner.learn(num_learning_iterations=1000)