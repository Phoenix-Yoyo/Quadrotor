import mujoco
import mujoco_warp as mjw
import torch
import warp as wp


class QuadWarpSim:
    def __init__(
        self, xml_path="assets/mjcf/quadrotor.xml", nworld=1024, device="cuda:0"
    ):
        with wp.ScopedDevice(device):
            self.mjm = mujoco.MjModel.from_xml_path(xml_path)
            self.mjd = mujoco.MjData(self.mjm)
            self.device = device
            self.m = mjw.put_model(self.mjm)
            self.d = mjw.make_data(self.mjm, nworld=nworld)
            self.ctrl = wp.to_torch(self.d.ctrl)
            self.qpos = wp.to_torch(self.d.qpos)
            self.qvel = wp.to_torch(self.d.qvel)
            self.qacc = wp.to_torch(self.d.qacc)
            self.dt = self.mjm.opt.timestep
            self.kp = torch.tensor([0.45, 0.45, 0.30], device=device)
            self.ki = torch.tensor([0.65, 0.65, 0.35], device=device)
            self.kd = torch.tensor([0.0, 0.0, 0.0], device=device)
            d = 0.177
            c = 0.45 / 14.715
            self.m_inv = torch.tensor(
                [[1, 1, 1, 1], [-d, d, d, -d], [-d, d, -d, d], [-c, -c, c, c]],
                device=device,
                dtype=torch.float32,
            ).inverse()
            self.intergral = torch.zeros(nworld, 3, device=device)
            self.pre_omega = torch.zeros(nworld, 3, device=device)
            with wp.ScopedCapture() as self.capture:
                mjw.step(self.m, self.d)
            self.reset()

    def step(self, ctrl: torch.Tensor | None = None):
        if ctrl is not None:
            t_total = ctrl[0] * 14.715 * 4
            self.intergral = torch.clamp(
                self.intergral + (ctrl[:, 1:] - self.qvel[:, 3:]) * self.dt,
                -2.0,
                2.0,
            )
            tau = (
                self.kp * (ctrl[:, 1:] - self.qvel[:, 3:])
                + self.ki * self.intergral
                + self.kd * (self.pre_omega - self.qvel[:, 3:]) / self.dt
            )
            self.pre_omega = self.qvel[:, 3:].clone()

            t_total = ctrl[:, 0] * 4 * 14.715
            f_newton = (
                torch.stack([t_total, tau[:, 0], tau[:, 1], tau[:, 2]], dim=-1)
                @ self.m_inv.T
            )
            f = torch.clamp(
                f_newton / 14.715,
                0,
                1,
            )
            self.ctrl[:] = f
        wp.capture_launch(self.capture.graph)

    def reset(
        self,
        env_mask: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
        vel: torch.Tensor | None = None,
    ):
        with wp.ScopedDevice(self.device):
            if env_mask is None:
                mjw.reset_data(self.m, self.d)
                self.intergral = torch.zeros_like(self.intergral)
                self.pre_omega = torch.zeros_like(self.pre_omega)
            else:
                mjw.reset_data(self.m, self.d, reset=wp.from_torch(env_mask))
                self.intergral = torch.where(
                    env_mask.unsqueeze(-1),
                    torch.zeros_like(self.intergral),
                    self.intergral,
                )
                self.pre_omega = torch.where(
                    env_mask.unsqueeze(-1),
                    torch.zeros_like(self.pre_omega),
                    self.pre_omega,
                )
            if pos is not None:
                if env_mask is None:
                    self.qpos[:] = pos
                else:
                    self.qpos[:] = torch.where(
                        env_mask.unsqueeze(-1),
                        pos,
                        self.qpos[:],
                    )
            if vel is not None:
                if env_mask is None:
                    self.qvel[:] = vel
                else:
                    self.qvel[:] = torch.where(
                        env_mask.unsqueeze(-1),
                        vel,
                        self.qvel[:],
                    )
            mjw.forward(self.m, self.d)

    def get_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.qpos.clone(), self.qvel.clone(), self.qacc.clone()
