import mujoco
import mujoco.viewer
import numpy as np


class QuadSim:
    def __init__(self, xml_path="assets/mjcf/quadrotor.xml"):
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.v = mujoco.MjData(self.m)
        self.body_id = self.m.body("quadrotor").id
        self.noisy = np.random.default_rng(seed=42)

    def step(self, ctrl=None):
        if ctrl is not None:
            self.v.ctrl[:] = ctrl
        mujoco.mj_step(self.m, self.v)

    def reset(self):
        mujoco.mj_resetData(self.m, self.v)
        mujoco.mj_forward(self.m, self.v)

    def get_sensor(self):
        return (
            self.v.sensor("imu_acc").data.copy(),
            self.v.sensor("imu_gyro").data.copy(),
            self.v.sensor("imu_quat").data.copy()
        )

    def get_noisy_state(self, vel_noise_std=0.01, pos_noise_std=0.01, quat_noise_std=0.01, omega_noise_std=0.01):
        qpos_noisy = np.concatenate([self.v.qpos[0:3].copy() + self.noisy.normal(0, pos_noise_std, size=3), self.v.qpos[3:7].copy() + self.noisy.normal(0, quat_noise_std, size=4)])
        qvel_noisy = np.concatenate([self.v.qvel[0:3].copy() + self.noisy.normal(0, vel_noise_std, size=3), self.v.qvel[3:6].copy() + self.noisy.normal(0, omega_noise_std, size=3)])
        qpos_noisy[3:7] /= np.linalg.norm(qpos_noisy[3:7])
        return qpos_noisy, qvel_noisy

    def get_state(self):
        return self.v.qpos.copy(), self.v.qvel.copy()

    def viewer(self):
        return mujoco.viewer.launch_passive(self.m, self.v)

    def wind(self, wind_vector):
        self.v.xfrc_applied[self.body_id, :3] = wind_vector