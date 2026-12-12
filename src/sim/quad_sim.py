import mujoco
import mujoco.viewer

class QuadSim:
    def __init__(self, xml_path="assets/mjcf/quadrotor.xml"):
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.v = mujoco.MjData(self.m)
        self.body_id = self.m.body("quadrotor").id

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

    def get_state(self):
        return self.v.qpos.copy(), self.v.qvel.copy()

    def viewer(self):
        return mujoco.viewer.launch_passive(self.m, self.v)

    def wind(self, wind_vector):
        self.v.xfrc_applied[self.body_id, :3] = wind_vector