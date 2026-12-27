import argparse
import dataclasses
from datetime import datetime

from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import rsl_config, vecenv_wrapper
from mujoco_playground.rl.rsl_rl.train import OnPolicyRunnerTB

from src.sim.quad_env import QuadEnv

parser = argparse.ArgumentParser()
parser.add_argument("--nworld", type=int, default=1024)
parser.add_argument("--max_iterations", type=int, default=1000)
parser.add_argument("--entropy_coef", type=float, default=0.02)

args = parser.parse_args()


@dataclasses.dataclass
class QuadrotorRslRlOnPolicyRunnerCfg(rsl_config.RslRlOnPolicyRunnerCfg):
    """Config for Quadrotor."""

    max_iterations: int = args.max_iterations

    obs_groups: dict[str, list[str]] = dataclasses.field(
        default_factory=lambda: {
            "actor": ["policy"],
            "critic": ["policy"],
        }
    )

    def __post_init__(self):
        self.algorithm.entropy_coef = args.entropy_coef


env = QuadEnv()
env_cfg_fn = env.quad_env

env_registry.register(
    "quadrotor",
    QuadrotorRslRlOnPolicyRunnerCfg(),
    env_cfg_fn=env_cfg_fn,
)

entry = env_registry.get("quadrotor")
agent_cfg = entry.runner_cfg
sim_env = entry.env_builder(nworld=args.nworld, device="cuda:0")

env = vecenv_wrapper.RslRlVecEnvWrapper(
    sim_env,
    clip_actions=agent_cfg.clip_actions,
    cfg=agent_cfg.vecenv_wrapper_cfg,
)

runner = OnPolicyRunnerTB(
    env,
    dataclasses.asdict(agent_cfg),
    device="cuda:0",
    log_dir=f"./logs//{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    use_bfloat16=False,
)
runner.learn(
    num_learning_iterations=agent_cfg.max_iterations,
    init_at_random_ep_len=True,
)
