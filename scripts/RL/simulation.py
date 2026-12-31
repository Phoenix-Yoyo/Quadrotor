import argparse
import time

import numpy as np
from matplotlib import pyplot as plt

from src.controller.rl import RLController
from src.sim.quad_sim import QuadSim
from src.trajectories import Lissajous

parser = argparse.ArgumentParser(description="RL Controller Simulation")
parser.add_argument("--path", type=str, default="models/policy.pt", help="Path of model")
parser.add_argument(
    "--device", type=str, default="cuda:0", help="Device to use for inference"
)

args = parser.parse_args()

sim = QuadSim()
sim.reset()

rl = RLController(device=args.device)
rl.load(args.path)
viewer = sim.viewer()

traj = Lissajous(a=1, b=2, c=1, delta_x=0, delta_y=0, delta_z=0, z=5, A=2.5, B=2.5, C=2.5, omega=0.6)

err_history = []

target_pos = np.array([0, 0, 1.5])
target_vel = np.zeros(3)
target_acc = np.zeros(3)
pre_ctrl = np.zeros(4)
while viewer.is_running():
    qpos, qvel = sim.get_state()
    if sim.v.time > 2:
        target_pos, target_vel, target_acc = traj.reference(sim.v.time - 2, T_ramp=3)
    error_pos = target_pos - qpos[:3]
    error_vel = target_vel - qvel[:3]
    if qpos[3] < 0:
        qpos[3:] = -qpos[3:]
    obs = np.hstack(
        (error_pos, qpos[3:7], error_vel, qvel[3:6], target_acc, pre_ctrl),
        dtype=np.float32,
    )
    ctrl = np.clip(rl.eval(obs)[0], -1, 1)
    pre_ctrl = ctrl
    ctrl = np.array(
        [
            4 * 14.715 * (ctrl[0] + 1) / 2,
            5 * ctrl[1],
            5 * ctrl[2],
            5 * ctrl[3],
        ]
    )
    for _ in range(5):
        sim.step(ctrl=ctrl)
    err_history.append(error_pos.copy())
    viewer.sync()
    time.sleep(5 * sim.m.opt.timestep)

plt.figure()
plt.plot(np.array(err_history)[:, 0], label="x error")
plt.plot(np.array(err_history)[:, 1], label="y error")
plt.plot(np.array(err_history)[:, 2], label="z error")
plt.title("Position Error Over Time")
plt.xlabel("Time Step")
plt.ylabel("Position Error (m)")
plt.legend()
plt.grid()
plt.show()
