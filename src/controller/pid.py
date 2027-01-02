import numpy as np


class PIDController:
    def __init__(self, mass, g, kp, ki, kd, dt, kp_att):
        self.mass = mass
        self.g = g
        self.kp = np.array(kp)
        self.ki = np.array(ki)
        self.kd = np.array(kd)
        self.dt = dt
        self.kp_att = np.array(kp_att)
        self.integral = np.zeros(3)

    def reset(self):
        self.integral = np.zeros(3)

    def compute(
        self, qpos, qvel, target_pos, target_vel=np.zeros(3), target_acc=np.zeros(3)
    ):
        pos = qpos[:3]
        vel = qvel[:3]
        quat = qpos[3:7]
        err = target_pos - pos
        err_vel = target_vel - vel

        self.integral = np.clip(self.integral + err * self.dt, -2.0, 2.0)
        a_des = target_acc + self.kp * err + self.ki * self.integral + self.kd * err_vel
        f_des = self.mass * (a_des + np.array([0, 0, self.g]))
        f_des[2] = max(f_des[2], 1e-8)
        z_b = [
            2 * (quat[1] * quat[3] + quat[0] * quat[2]),
            2 * (quat[2] * quat[3] - quat[0] * quat[1]),
            1 - 2 * (quat[1] ** 2 + quat[2] ** 2),
        ]
        T = np.clip(np.dot(f_des, z_b), 0, 4 * 14.715)
        z_b_des = f_des / np.maximum(1e-8, np.linalg.norm(f_des))
        q_des_raw = np.array([1 + z_b_des[2], -z_b_des[1], z_b_des[0], 0])
        q_des = q_des_raw / np.maximum(1e-8, np.linalg.norm(q_des_raw))
        quat = (
            [-quat[0], -quat[1], -quat[2], -quat[3]]
            if np.dot(quat, q_des) < 0
            else quat
        )
        quat_inv = quat * np.array([1, -1, -1, -1])
        x_err = (
            quat_inv[0] * q_des[1]
            + quat_inv[1] * q_des[0]
            + quat_inv[2] * q_des[3]
            - quat_inv[3] * q_des[2]
        )
        y_err = (
            quat_inv[0] * q_des[2]
            - quat_inv[1] * q_des[3]
            + quat_inv[2] * q_des[0]
            + quat_inv[3] * q_des[1]
        )
        z_err = (
            quat_inv[0] * q_des[3]
            + quat_inv[1] * q_des[2]
            - quat_inv[2] * q_des[1]
            + quat_inv[3] * q_des[0]
        )
        w_des = np.clip(2 * self.kp_att * [x_err, y_err, z_err], -5.0, 5.0)

        return np.array([T / (4 * 14.715), w_des[0], w_des[1], w_des[2]])
