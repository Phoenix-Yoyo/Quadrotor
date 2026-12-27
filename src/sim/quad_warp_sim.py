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

    def step(self, ctrl: torch.Tensor | None = None):
        if ctrl is not None:
            self.ctrl[:] = ctrl
        mjw.step(self.m, self.d)

    def reset(self, env_mask: torch.Tensor | None = None):
        if env_mask is None:
            mjw.reset_data(self.m, self.d)
        else:
            mjw.reset_data(self.m, self.d, reset=wp.from_torch(env_mask))
        mjw.forward(self.m, self.d)

    def get_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.qpos.clone(), self.qvel.clone()
