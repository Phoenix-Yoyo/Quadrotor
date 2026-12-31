# A Controller Based on PID
## Notation & Conventions
* **Coordinate Frame**: FLU (Forward-Left-Up) right-handed coordinate system; Euler angles follow extrinsic `xyz` convention (`[Roll, Pitch, Yaw]`).
* **Tracking Error**: $err = p_{target} - p$, with integral anti-windup clamped to $[-2.0,\ 2.0]$.
* **Mixer Parameters**: $d$ is the moment arm from the roll/pitch axes to each rotor axis; $c$ is the rotor yaw torque-to-thrust ratio.
* **Actuator Limits**: Each motor thrust $f_i \in F$ is clamped to $[0,\ 14.715]\text{ N}$.
---
```math
a_{des} = a_{target} + Kp \times err + Ki \times \int{err} + Kd \times \frac{derr}{dt}
```
