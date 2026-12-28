import argparse
import time

import numpy as np
from matplotlib import pyplot as plt

from src.controller.pid import PIDController
from src.controller.rl import RLController
from src.sim.quad_sim import QuadSim
from src.trajectories import Lissajous

parser = argparse.ArgumentParser(description="RL Controller Simulation")
parser.add_argument("--path", type=str, help="Path of model")

args = parser.parse_args()

sim = QuadSim()
sim.reset()

rl = RLController()
rl.load(args.path)
viewer = sim.viewer()

err_history = []

target_pos = np.array([0, 0, 1.5])
target_vel = np.zeros(3)
target_acc = np.zeros(3)
pre_ctrl = np.zeros(4)
while viewer.is_running():
    qpos, qvel = sim.get_state()
    error = target_pos - qpos[:3]
    obs = np.hstack((error, qpos[3:7], qvel, pre_ctrl), dtype=np.float32)
    ctrl = rl.eval(obs)[0]
    pre_ctrl=ctrl
    ctrl = ((ctrl + 1) / 2) * 14.715
    for _ in range(10):
        sim.step(ctrl=ctrl)
    err_history.append(error)
    viewer.sync()
    time.sleep(10 * sim.m.opt.timestep)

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
