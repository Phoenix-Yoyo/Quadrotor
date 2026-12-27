from rsl_rl.runners import OnPolicyRunner
from src.sim.quad_env import QuadEnv
from datetime import datetime

env = QuadEnv(num_envs=1024, max_episode_length=30000, device="cuda:0")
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
            "entropy_coef": 0.01,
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