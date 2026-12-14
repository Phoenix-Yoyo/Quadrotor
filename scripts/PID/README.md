# A Controller Based on PID
## Notation & Conventions
* **Coordinate Frame**: FLU (Forward-Left-Up) right-handed coordinate system; Euler angles follow extrinsic `xyz` convention (`[Roll, Pitch, Yaw]`).
* **Tracking Error**: $err = p_{target} - p$, with integral anti-windup clamped to $[-2.0,\ 2.0]$.
* **Mixer Parameters**: $d$ is the moment arm from the center of mass to each rotor axis; $c$ is the rotor yaw torque-to-thrust ratio.
* **Actuator Limits**: Each motor thrust $f_i \in F$ is clamped to $[0,\ 14.715]\text{ N}$.
---
```math
a_{des} = a_{target} + Kp \times err + Ki \times \int{err} + Kd \times \frac{derr}{dt}
```

```math
T = \frac{m \times (g + a_{zdes})}{\cos{Roll} \times \cos{Pitch}}
```

```math
\begin{align*}
Pitch_{des} &= \mathrm{clip}(\mathrm{arctan2}(a_{xdes} \times \cos{Yaw} + a_{ydes} \times \sin{Yaw},\ g + a_{zdes}), \ -0.5, \ 0.5) \\
Roll_{des} &= \mathrm{clip}(\mathrm{arctan2}((a_{xdes} \times \sin{Yaw} - a_{ydes} \times \cos{Yaw}) \times \cos{Pitch_{des}},\ g + a_{zdes}), \ -0.5, \ 0.5)
\end{align*}
```

```math
\begin{align*}
\tau_x &= Kp_{att} \times (Roll_{des} - Roll) - Kd_{att} \times \omega_x  \\
\tau_y &= Kp_{att} \times (Pitch_{des} - Pitch) - Kd_{att} \times \omega_y \\
\tau_z &= Kp_{att} \times (0 - Yaw) - Kd_{att} \times \omega_z \\
\end{align*}
```

```math
M = \begin{bmatrix}
1 & 1 & 1 & 1 \\
-d & d & d & -d \\
-d & d & -d & d \\
-c & -c & c & c \\
\end{bmatrix}
```

```math
F = \mathrm{clip}(M^{-1} \times \begin{bmatrix} T & \tau_x & \tau_y & \tau_z \end{bmatrix}^{T}, \ 0, \ 14.715)
```