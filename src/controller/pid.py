import numpy as np
from scipy.spatial.transform import Rotation

class PIDController:
    def __init__(self, mass, g, kp, ki, kd, dt, kp_att, kd_att, d, c):
        self.mass = mass
        self.g = g
        self.kp = np.array(kp)
        self.ki = np.array(ki)
        self.kd = np.array(kd)
        self.dt = dt
        self.kp_att = np.array(kp_att)
        self.kd_att = np.array(kd_att)
        self.integral = np.zeros(3)
        self.m_inv = np.linalg.inv([[1, 1, 1, 1],
                      [-d, d, d, -d],
                      [-d, d, -d, d],
                      [-c, -c, c, c]])

    def reset(self):
        self.integral = np.zeros(3)

    def compute(self, qpos, qvel, target_pos, target_vel=np.zeros(3), target_acc=np.zeros(3)):
        pos = qpos[:3]
        vel = qvel[:3]
        quat = np.array([qpos[4], qpos[5], qpos[6], qpos[3]])
        omega = qvel[3:6]
        euler = Rotation.from_quat(quat).as_euler('xyz')
        err = target_pos - pos
        err_vel = target_vel - vel

        self.integral = np.clip(self.integral + err * self.dt, -2.0, 2.0)
        a_des = target_acc + self.kp * err + self.ki * self.integral + self.kd * err_vel
        T = self.mass * (self.g + a_des[2]) / np.cos(euler[0]) / np.cos(euler[1])
        pitch_des = np.clip(np.arctan2(a_des[0] * np.cos(euler[2])+ a_des[1] * np.sin(euler[2]), self.g + a_des[2]), -0.5, 0.5)
        roll_des = np.clip(np.arctan2((a_des[0] * np.sin(euler[2]) - a_des[1] * np.cos(euler[2])) * np.cos(pitch_des), self.g + a_des[2]), -0.5, 0.5)

        tau_x = self.kp_att[0] * (roll_des - euler[0]) - self.kd_att[0] * omega[0]
        tau_y = self.kp_att[1] * (pitch_des - euler[1]) - self.kd_att[1] * omega[1]
        tau_z = self.kp_att[2] * (0 - euler[2]) - self.kd_att[2] * omega[2]

        f = np.clip(self.m_inv @ np.array([T, tau_x, tau_y, tau_z]), 0, 14.715)

        return f