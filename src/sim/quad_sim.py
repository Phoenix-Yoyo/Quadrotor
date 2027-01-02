import mujoco
import mujoco.viewer
import numpy as np


class QuadSim:
    def __init__(self, xml_path="assets/mjcf/quadrotor.xml"):
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.v = mujoco.MjData(self.m)
        self.body_id = self.m.body("quadrotor").id
        self.noisy = np.random.default_rng(seed=42)
        self.intergral = np.zeros(3)
        self.kp = np.array([0.45, 0.45, 0.30])
        self.ki = np.array([0.65, 0.65, 0.35])
        self.kd = np.array([0.0, 0.0, 0.0])
        d = 0.177
        c = 0.45 / 14.715
        self.m_inv = np.linalg.inv(
            [[1, 1, 1, 1], [-d, d, d, -d], [-d, d, -d, d], [-c, -c, c, c]]
        )
        self.pre_omega = np.zeros(3)

    def step(self, ctrl: np.ndarray = None):
        if ctrl is not None:
            self.intergral = np.clip(
                self.intergral + (ctrl[1:] - self.v.qvel[3:]) * self.m.opt.timestep,
                -2.0,
                2.0,
            )
            tau = (
                self.kp * (ctrl[1:] - self.v.qvel[3:])
                + self.ki * self.intergral
                + self.kd * (self.pre_omega - self.v.qvel[3:]) / self.m.opt.timestep
            )
            self.pre_omega = self.v.qvel[3:].copy()

            t_total = ctrl[0] * 4 * 14.715
            f_newton = self.m_inv @ np.array([t_total, tau[0], tau[1], tau[2]])
            f = np.clip(
                f_newton / 14.715, 0, 1
            )
            self.v.ctrl[:] = f
        mujoco.mj_step(self.m, self.v)

    def reset(self):
        self.intergral = np.zeros(3)
        self.pre_omega = np.zeros(3)
        mujoco.mj_resetData(self.m, self.v)
        mujoco.mj_forward(self.m, self.v)

    def get_sensor(self):
        return (
            self.v.sensor("imu_acc").data.copy(),
            self.v.sensor("imu_gyro").data.copy(),
            self.v.sensor("imu_quat").data.copy(),
        )

    def get_noisy_state(
        self,
        vel_noise_std=0.01,
        pos_noise_std=0.01,
        quat_noise_std=0.01,
        omega_noise_std=0.01,
    ):
        qpos_noisy = np.concatenate(
            [
                self.v.qpos[0:3].copy() + self.noisy.normal(0, pos_noise_std, size=3),
                self.v.qpos[3:7].copy() + self.noisy.normal(0, quat_noise_std, size=4),
            ]
        )
        qvel_noisy = np.concatenate(
            [
                self.v.qvel[0:3].copy() + self.noisy.normal(0, vel_noise_std, size=3),
                self.v.qvel[3:6].copy() + self.noisy.normal(0, omega_noise_std, size=3),
            ]
        )
        qpos_noisy[3:7] /= np.linalg.norm(qpos_noisy[3:7])
        return qpos_noisy, qvel_noisy

    def get_state(self):
        return self.v.qpos.copy(), self.v.qvel.copy()

    def viewer(self):
        return mujoco.viewer.launch_passive(self.m, self.v)

    def wind(self, wind_vector):
        self.v.xfrc_applied[self.body_id, :3] = wind_vector
