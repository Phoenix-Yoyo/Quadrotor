import argparse
import dataclasses

from mujoco.studio import messages, plugin
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import checkpoint, rsl_config, vecenv_wrapper
from mujoco_playground._src.rl.rsl_rl.viewer.plugins import policy as policy_plugin
from mujoco_playground.rl.rsl_rl.play import _RslRlPolicy
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import viewer
from rsl_rl import runners

from src.sim.quad_env import QuadEnv

try:
    from mujoco_playground._src.internal_imports.dear_imgui import imgui  # pyrefly: ignore[missing-import]  # pylint: disable=g-import-not-at-top
except ImportError:
    from mujoco.studio.dear_imgui import dear_imgui as imgui  # pyrefly: ignore[missing-import]  # pylint: disable=g-import-not-at-top
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--nworld", type=int, default=1)
parser.add_argument("--path", type=str, default="")

args = parser.parse_args()


@dataclasses.dataclass
class QuadrotorRslRlOnPolicyRunnerCfg(rsl_config.RslRlOnPolicyRunnerCfg):
    """Config for Quadrotor."""

    max_iterations: int = 1000

    obs_groups: dict[str, list[str]] = dataclasses.field(
        default_factory=lambda: {
            "actor": ["policy"],
            "critic": ["policy"],
        }
    )

    def __post_init__(self):
        self.algorithm.entropy_coef = 0.01


quad_env = QuadEnv()
env_cfg_fn = quad_env.quad_env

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

runner = runner = runners.OnPolicyRunner(
    env, dataclasses.asdict(agent_cfg), device="cuda:0"
)

reaf_env = env.unwrapped
reaf_env.auto_reset_mode = reaf_sim.AutoResetMode.SYNC

resume_path = args.path

runner.load(
    checkpoint.read_checkpoint(resume_path),
    map_location="cuda:0",
)

policy = _RslRlPolicy(
    runner.get_inference_policy(device="cuda:0"),
    reaf_env.action_spec(),
    1,
)


class TargetPlugin(plugin.ViewerPlugin):
    def __init__(self):
        self.quad_env = quad_env
        self.target = [0, 0, 1.5]

    @messages.handler
    def on_build_gui(self, _: messages.BuildGuiEvent) -> None:
        imgui.Begin("Target Position")
        changed, x = imgui.SliderFloat("Target X", self.target[0], -3, 3)
        changed, y = imgui.SliderFloat("Target Y", self.target[1], -3, 3)
        changed, z = imgui.SliderFloat("Target Z", self.target[2], 0, 5)
        self.target = [x, y, z]
        self.quad_env.target_pos = torch.tensor(self.target, device="cuda:0").unsqueeze(
            0
        )
        imgui.End()


viewer.launch(
    reaf_env,
    simulator=reaf_env.device_layer.sim,
    policy=policy,
    main_world_id=0,
    shown_nsim=1,
    gfx="web",
    http_port=8080,
    hot_reload="",
    plugins=[
        TargetPlugin(),
        policy_plugin.PolicyPlugin(
            policy=policy,
            resume_path=resume_path,
            load_checkpoint_fn=None,
        ),
    ],
)

env.close()
