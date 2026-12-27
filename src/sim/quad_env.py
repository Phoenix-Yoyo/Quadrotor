import mujoco
import torch
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import functional_reset, math


class QuadEnv:
    def __init__(self, xml_path="assets/mjcf/quadrotor.xml"):
        self.spec = mujoco.MjSpec.from_file(xml_path)
        self.target_pos = None
        self.prev_action = None
        for act in self.spec.actuators:
            act.ctrllimited = True
            act.ctrlrange = [-1.0, 1.0]
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = 7.3575
            act.biasprm[0] = 7.3575

    def reset(self, dc, env_mask):
        data = dc.sim.data
        device = data.qpos.device
        nworld = data.qpos.shape[0]

        qpos_x = 6 * torch.rand(nworld, device=device) - 3
        qpos_y = 6 * torch.rand(nworld, device=device) - 3
        qpos_z = 4 * torch.rand(nworld, device=device) + 1

        roll = (2 * torch.pi) / 9 * torch.rand(nworld, device=device) - (torch.pi / 9)
        pitch = (2 * torch.pi) / 9 * torch.rand(nworld, device=device) - (torch.pi / 9)
        yaw = (2 * torch.pi) / 9 * torch.rand(nworld, device=device) - (torch.pi / 9)
        cr = torch.cos(roll * 0.5)
        sr = torch.sin(roll * 0.5)
        cp = torch.cos(pitch * 0.5)
        sp = torch.sin(pitch * 0.5)
        cy = torch.cos(yaw * 0.5)
        sy = torch.sin(yaw * 0.5)
        qpos_qw = cr * cp * cy + sr * sp * sy
        qpos_qx = sr * cp * cy - cr * sp * sy
        qpos_qy = cr * sp * cy + sr * cp * sy
        qpos_qz = cr * cp * sy - sr * sp * cy

        qvel_x = 2 * torch.rand(nworld, device=device) - 1
        qvel_y = 2 * torch.rand(nworld, device=device) - 1
        qvel_z = 2 * torch.rand(nworld, device=device) - 1
        qvel_wx = 1 * torch.rand(nworld, device=device) - 0.5
        qvel_wy = 1 * torch.rand(nworld, device=device) - 0.5
        qvel_wz = 1 * torch.rand(nworld, device=device) - 0.5

        data.qpos[:] = torch.where(
            env_mask.unsqueeze(-1),
            torch.stack(
                [
                    qpos_x,
                    qpos_y,
                    qpos_z,
                    qpos_qw,
                    qpos_qx,
                    qpos_qy,
                    qpos_qz,
                ],
                dim=-1,
            ),
            data.qpos,
        )
        data.qvel[:] = torch.where(
            env_mask.unsqueeze(-1),
            torch.stack(
                [
                    qvel_x,
                    qvel_y,
                    qvel_z,
                    qvel_wx,
                    qvel_wy,
                    qvel_wz,
                ],
                dim=-1,
            ),
            data.qvel,
        )

        if self.target_pos is None:
            self.target_pos = torch.zeros((nworld, 3), device=device)

        self.target_pos[:] = torch.where(
            env_mask.unsqueeze(-1),
            torch.stack(
                [
                    6 * torch.rand(nworld, device=device) - 3,
                    6 * torch.rand(nworld, device=device) - 3,
                    4 * torch.rand(nworld, device=device) + 1,
                ],
                dim=-1,
            ),
            self.target_pos,
        )

        if self.prev_action is None:
            self.prev_action = torch.zeros((nworld, 4), device=device)

        self.prev_action[:] = torch.where(
            env_mask.unsqueeze(-1),
            torch.zeros((nworld, 4), device=device),
            self.prev_action,
        )

    def obs(self, features):
        qpos = features["quadrotor/joint_pos"]
        qvel = features["quadrotor/joint_vel"]
        return torch.cat([qpos[:, 0:3] - self.target_pos, qpos[:, 3:7], qvel], dim=-1)

    def reward(self, features):
        qpos = features["quadrotor/joint_pos"]
        qvel = features["quadrotor/joint_vel"]
        motor_1 = features["motor_1_actuator/ctrl"]
        motor_2 = features["motor_2_actuator/ctrl"]
        motor_3 = features["motor_3_actuator/ctrl"]
        motor_4 = features["motor_4_actuator/ctrl"]
        action = torch.cat([motor_1, motor_2, motor_3, motor_4], dim=-1)

        err_pos = torch.abs(qpos[:, 0:3] - self.target_pos)
        delta_action = torch.abs(action - self.prev_action)
        err_q = torch.cat(
            [1 - torch.abs(qpos[:, 3].unsqueeze(-1)), torch.abs(qpos[:, 4:7])], dim=-1
        )
        err_w = torch.abs(qvel[:, 3:6])

        self.prev_action[:] = action

        k1 = 0.1875
        k2 = 0.14
        k3 = 2
        k4 = 1
        omega1 = 3
        omega2 = 0.1
        omega3 = 0.25
        omega4 = 0.2

        return (
            omega1 * torch.exp(-k1 * err_pos.sum(dim=-1))
            + omega2 * torch.exp(-k2 * delta_action.sum(dim=-1))
            + omega3 * torch.exp(-k3 * err_q.sum(dim=-1))
            + omega4 * torch.exp(-k4 * err_w.sum(dim=-1))
        )

    def termination(self, features):
        qpos = features["quadrotor/joint_pos"]
        qvel = features["quadrotor/joint_vel"]
        err = torch.abs(qpos[:, 0:3] - self.target_pos)
        r_33 = 1 - 2 * (qpos[:, 4] ** 2 + qpos[:, 5] ** 2)
        return (r_33 < 0.642) | (err[:, 0] > 6.5) | (err[:, 1] > 6.5) | (err[:, 2] > 5.5)

    def quad_env(self):
        observations = {
            "quadrotor": config.Obs(self.obs).configure(output_shape=(13,)),
        }

        resetters = {
            "resetter": config.Component(
                functional_reset.FunctionalEnvironmentReset,
                terms=[config.Term(self.reset, type="reset")],
            )
        }

        task_layer = config.TaskLayer(
            rewards={"dense": config.Reward(self.reward, weight=1.0 / 0.002)},
            terminations={
                "termination": config.Term(
                    self.termination,
                )
            },
        )

        devices = {
            "quadrotor": config.Component(
                reaf_sim.ArticulatedDevice,
                measurements=["joint_pos", "joint_vel"],
            ),
            "motor_1_actuator": config.Component(
                reaf_sim.ActuatorDevice,
                targets=["motor_1"],
                measurements=["ctrl"],
            ),
            "motor_2_actuator": config.Component(
                reaf_sim.ActuatorDevice,
                targets=["motor_2"],
                measurements=["ctrl"],
            ),
            "motor_3_actuator": config.Component(
                reaf_sim.ActuatorDevice,
                targets=["motor_3"],
                measurements=["ctrl"],
            ),
            "motor_4_actuator": config.Component(
                reaf_sim.ActuatorDevice,
                targets=["motor_4"],
                measurements=["ctrl"],
            ),
        }

        return config.Environment(
            base_scene=self.spec,
            device_layer=config.DeviceLayer(devices=devices),
            task_layer=task_layer,
            observation_adapter={
                "policy": config.ObsGroup(terms=observations),
                "critic": config.ObsGroup(terms=observations),
            },
            resetters=resetters,
            sim=config.Sim(
                control_timestep=0.002,
                simulation_timestep=0.002,
            ),
            episode_length_secs=60.0,
        )
