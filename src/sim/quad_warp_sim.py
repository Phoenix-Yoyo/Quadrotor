import mujoco
import mujoco_warp as mjw
import torch
import warp as wp


class QuadWarpSim:
    def __init__(self, xml_path="assets/mjcf/quadrotor.xml", nworld=1024):
        self.mjm = mujoco.MjModel.from_xml_path(xml_path)
        self.mjd = mujoco.MjData(self.mjm)
        self.m = mjw.put_model(self.mjm)
        self.d = mjw.make_data(self.mjm, nworld=nworld)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.qacc = wp.to_torch(self.d.qacc)
        with wp.ScopedCapture() as self.capture:
            mjw.step(self.m, self.d)
        self.reset()

    def step(self, ctrl: torch.Tensor | None = None):
        if ctrl is not None:
            self.ctrl[:] = ctrl
        wp.capture_launch(self.capture.graph)
        

    def reset(self, env_mask: torch.Tensor | None = None, pos: torch.Tensor | None = None, vel: torch.Tensor | None = None):
        if env_mask is None:
            mjw.reset_data(self.m, self.d)
        else:
            mjw.reset_data(self.m, self.d, reset=wp.from_torch(env_mask))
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
