import time

import numpy as np
from matplotlib import pyplot as plt

from src.controller.pid import PIDController
from src.sim.quad_sim import QuadSim
from src.trajectories import Lissajous

sim = QuadSim()
sim.reset()

PID = PIDController(
    mass=np.sum(sim.m.body_mass),
    g=-sim.m.opt.gravity[2],
    kp=[2.5, 2.5, 7.0],
    ki=[0, 0, 0],
    kd=[2.5, 2.5, 4.0],
    kp_att=[15, 15, 3],
    dt=sim.m.opt.timestep,
)

traj = Lissajous(
    a=1, b=2, c=1, delta_x=0, delta_y=0, delta_z=0, z=5, A=2.5, B=2.5, C=2.5, omega=0.6
)

viewer = sim.viewer()

err_history = []

target_pos = np.array([0, 0, 1.5])
target_vel = np.zeros(3)
target_acc = np.zeros(3)

while viewer.is_running():
    qpos, qvel = sim.get_state()
    if sim.v.time > 2:
        err_history.append(qpos[0:3] - target_pos)
        target_pos, target_vel, target_acc = traj.reference(sim.v.time - 2, T_ramp=3)
    ctrl = PID.compute(
        qpos=qpos,
        qvel=qvel,
        target_pos=target_pos,
        target_vel=target_vel,
        target_acc=target_acc,
    )
    ctrl[0] = np.clip(ctrl[0] / 4 * 14.715, -1, 1)
    sim.step(ctrl=ctrl)
    viewer.sync()
    time.sleep(sim.m.opt.timestep)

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
