"""흔들리는 배 위의 2륜 로봇 - MuJoCo 모델 (외형 시안)

x: 배의 앞뒤(선수 +), y: 좌우, z: 위. 로봇은 좌우(y) 방향으로 굴러간다.
"""
import io

import mujoco
import numpy as np
from PIL import Image

DECK_Z = 1.0          # 수면에서 갑판까지 높이 [m]
ROBOT_X = 1.0         # 로봇이 지켜야 할 위치 (배 기준)
WHEEL_R = 0.20
SEA_HALF, SEA_N, SEA_H = 70.0, 420, 1.6


def half_width(x):
    """갑판의 반폭. 선수 쪽으로 갈수록 좁아진다."""
    x = np.asarray(x, dtype=float)
    return np.where(x < 1.0, 2.1 - 0.012 * (x - 1.0) ** 2,
                    2.1 * np.clip(1 - (np.clip(x - 1.0, 0, None) / 4.8) ** 2.3, 0, 1))


def outline(n=26, inset=0.0):
    xs = np.concatenate([np.linspace(-4.8, 1.0, 6), 1.0 + 4.8 * np.sin(np.linspace(0, np.pi / 2, n))[1:]])
    w = np.maximum(half_width(xs) - inset, 0.02)
    right = np.c_[xs, -w]
    left = np.c_[xs, w][::-1]
    return np.r_[right, left]


def fmt(a):
    return " ".join(f"{v:.4f}" for v in np.ravel(a))


def hull_layer(z0, z1, s0, s1):
    """아래(z0)와 위(z1) 단면을 잇는 볼록한 선체 조각. s = (길이 배율, 폭 배율)"""
    o = outline()
    return fmt(np.r_[np.c_[o * s0, np.full(len(o), z0)], np.c_[o * s1, np.full(len(o), z1)]])


def deck_mesh():
    o = outline(inset=0.06)
    n = len(o)
    v = np.r_[np.c_[o, np.full(n, 0.0)], np.c_[o, np.full(n, -0.05)]]
    f = []
    for i in range(n // 2 - 1):                           # 좌우를 잇는 띠 모양 삼각형
        a, b, c, e = i, i + 1, n - 2 - i, n - 1 - i
        f += [[a, b, c], [a, c, e], [n + a, n + c, n + b], [n + a, n + e, n + c]]
    for i in range(n):
        j = (i + 1) % n
        f += [[i, n + i, n + j], [i, n + j, j]]
    uv = np.r_[o, o] / 2.0
    return fmt(v), " ".join(map(str, np.ravel(f))), fmt(uv)


def wood_png():
    rng = np.random.default_rng(3)
    img = np.zeros((512, 512, 3))
    for k in range(16):                                   # 앞뒤로 긴 널빤지
        tone = np.array([176, 128, 82]) * rng.uniform(0.88, 1.08)
        grain = np.cumsum(rng.normal(0, 1, (32, 1)), 0) * 1.2 + rng.normal(0, 2.0, (32, 512))
        img[k * 32:(k + 1) * 32] = tone + grain[..., None]
        img[k * 32:k * 32 + 2] = (62, 44, 32)
    b = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(b, "PNG")
    return b.getvalue()


def rails():
    out, o = [], outline(n=12, inset=0.14)
    o = o[(o[:, 0] > -0.9) & (half_width(o[:, 0]) > 0.45)]      # 뱃머리 끝은 짧게 이어 닫는다
    for a, b in zip(o[:-1], o[1:]):
        if np.linalg.norm(a - b) < 1e-6:
            continue
        for h, r in ((0.72, 0.028), (0.38, 0.016)):
            out.append(f'<geom type="capsule" size="{r}" fromto="{fmt([*a, DECK_Z + h, *b, DECK_Z + h])}" material="white"/>')
    keep = [o[0]]
    for p in o[1:]:
        if np.linalg.norm(p - keep[-1]) > 0.55:
            keep.append(p)
    keep += [max(o[o[:, 1] * k > 0], key=lambda p: p[0]) for k in (-1, 1)]      # 뱃머리 양쪽 모서리
    for p in keep:
        out.append(f'<geom type="capsule" size="0.022" fromto="{fmt([*p, DECK_Z, *p, DECK_Z + 0.72])}" material="white"/>')
    return "\n".join(out)


def lifebuoy(x, y, z, r=0.24, n=20):
    """조타실 앞벽에 걸린 구명환 (주황/흰색)"""
    out, t = [], np.linspace(0, 2 * np.pi, n + 1)
    for i in range(n):
        p = [x, y + r * np.cos(t[i]), z + r * np.sin(t[i]), x, y + r * np.cos(t[i + 1]), z + r * np.sin(t[i + 1])]
        out.append(f'<geom type="capsule" size="0.05" fromto="{fmt(p)}" material="{"white" if i % 5 == 0 else "orange"}"/>')
    return "\n".join(out)


def wheel(side):
    x = 0.31 * side
    spokes = "".join(
        f'<geom type="box" size="0.052 0.013 0.13" euler="{a} 0 0" material="silver" class="vis"/>' for a in (0, 60, 120))
    return f"""
    <body name="wheel_{'r' if side > 0 else 'l'}" pos="{x} 0 0">
      <joint name="wheel_{'r' if side > 0 else 'l'}" type="hinge" axis="1 0 0" damping="0.02"/>
      <geom type="cylinder" size="{WHEEL_R} 0.045" euler="0 90 0" material="tire" mass="1.0"
            contype="1" conaffinity="1" friction="1.0 0.01 0.001"/>
      <geom type="cylinder" size="0.145 0.048" euler="0 90 0" material="dark" class="vis"/>
      {spokes}
      <geom type="cylinder" size="0.045 0.058" euler="0 90 0" material="orange" class="vis"/>
    </body>"""


def build_xml():
    dv, df, dt = deck_mesh()
    z = DECK_Z
    return f"""
<mujoco model="ship_robot">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="38"/>
    <quality shadowsize="8192" offsamples="8"/>
    <headlight ambient="0.34 0.36 0.40" diffuse="0.22 0.22 0.22" specular="0 0 0"/>
    <map znear="0.005" zfar="12" fogstart="2.0" fogend="5.2" shadowclip="1.2"/>
    <rgba fog="0.80 0.88 0.94 1"/>
  </visual>
  <statistic extent="13" center="0 0 1"/>
  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="vis"><geom contype="0" conaffinity="0" mass="0"/></default>
  </default>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.80 0.88 0.94" rgb2="0.25 0.50 0.80" width="512" height="3072"/>
    <texture name="wood" type="2d" file="wood.png"/>
    <material name="wood" texture="wood" specular="0.15" shininess="0.2"/>
    <material name="sea" rgba="0.05 0.27 0.40 1" specular="0.55" shininess="0.75"/>
    <material name="navy" rgba="0.07 0.15 0.30 1" specular="0.5" shininess="0.6"/>
    <material name="red" rgba="0.62 0.12 0.10 1" specular="0.3"/>
    <material name="white" rgba="0.94 0.95 0.96 1" specular="0.3"/>
    <material name="glass" rgba="0.08 0.14 0.20 1" specular="1" shininess="0.95"/>
    <material name="silver" rgba="0.72 0.74 0.78 1" specular="0.8" shininess="0.8"/>
    <material name="dark" rgba="0.16 0.17 0.20 1" specular="0.4"/>
    <material name="tire" rgba="0.05 0.05 0.06 1" specular="0.1"/>
    <material name="orange" rgba="0.98 0.42 0.08 1" specular="0.4"/>
    <material name="yellow" rgba="0.98 0.80 0.15 1" specular="0.2"/>
    <material name="glow" rgba="0.25 0.90 1.0 1" emission="0.9"/>
    <mesh name="hull_low" vertex="{hull_layer(-0.8, 0.12, [0.80, 0.55], [0.94, 0.90])}"/>
    <mesh name="hull_up" vertex="{hull_layer(0.12, z - 0.14, [0.94, 0.90], [1.0, 1.0])}"/>
    <mesh name="hull_rim" vertex="{hull_layer(z - 0.14, z - 0.02, [1.012, 1.02], [1.012, 1.02])}"/>
    <mesh name="deck" vertex="{dv}" face="{df}" texcoord="{dt}"/>
    <hfield name="sea" nrow="{SEA_N}" ncol="{SEA_N}" size="{SEA_HALF} {SEA_HALF} {SEA_H} 0.1"/>
  </asset>

  <worldbody>
    <light directional="true" pos="10 -14 18" dir="-0.45 0.60 -0.80" diffuse="0.78 0.74 0.66" specular="0.5 0.5 0.45" castshadow="true"/>
    <geom name="sea" type="hfield" hfield="sea" pos="0 0 {-SEA_H / 2}" material="sea"/>

    <body name="ship" gravcomp="1">
      <inertial pos="0 0 0" mass="8000" diaginertia="14000 60000 60000"/>
      <joint name="heave" type="slide" axis="0 0 1"/>
      <joint name="pitch" type="hinge" axis="0 1 0"/>
      <joint name="roll" type="hinge" axis="1 0 0"/>
      <geom type="mesh" mesh="hull_low" material="red"/>
      <geom type="mesh" mesh="hull_up" material="navy"/>
      <geom type="mesh" mesh="hull_rim" material="white"/>
      <geom type="mesh" mesh="deck" material="wood" pos="0 0 {z}"/>
      <geom name="deck_col" type="box" size="2.6 2.0 0.05" pos="1.3 0 {z - 0.05}" rgba="0 0 0 0"
            contype="1" conaffinity="1" friction="1.0 0.01 0.001"/>
      <!-- 로봇이 지켜야 할 위치 -->
      <geom type="cylinder" size="0.62 0.004" pos="{ROBOT_X} 0 {z + 0.002}" material="yellow"/>
      <geom type="cylinder" size="0.54 0.004" pos="{ROBOT_X} 0 {z + 0.005}" material="navy"/>
      <geom type="box" size="0.05 0.30 0.004" pos="{ROBOT_X} 0 {z + 0.008}" material="yellow"/>
      <geom type="box" size="0.30 0.05 0.004" pos="{ROBOT_X} 0 {z + 0.008}" material="yellow"/>
      {rails()}
      <!-- 조타실 -->
      <geom type="box" size="1.35 1.35 0.95" pos="-2.6 0 {z + 0.95}" material="white"/>
      <geom type="box" size="1.36 1.36 0.07" pos="-2.6 0 {z + 0.40}" material="navy"/>
      <geom type="box" size="0.02 0.34 0.26" pos="-1.25 -0.86 {z + 1.45}" material="glass"/>
      <geom type="box" size="0.02 0.34 0.26" pos="-1.25 0 {z + 1.45}" material="glass"/>
      <geom type="box" size="0.02 0.34 0.26" pos="-1.25 0.86 {z + 1.45}" material="glass"/>
      <geom type="box" size="0.42 0.02 0.26" pos="-2.05 -1.35 {z + 1.45}" material="glass"/>
      <geom type="box" size="0.42 0.02 0.26" pos="-3.15 -1.35 {z + 1.45}" material="glass"/>
      <geom type="box" size="0.42 0.02 0.26" pos="-2.05 1.35 {z + 1.45}" material="glass"/>
      <geom type="box" size="0.42 0.02 0.26" pos="-3.15 1.35 {z + 1.45}" material="glass"/>
      <geom type="box" size="1.55 1.5 0.06" pos="-2.5 0 {z + 1.96}" material="navy"/>
      {lifebuoy(-1.22, 0.75, z + 0.72)}
      <!-- 굴뚝, 마스트, 레이더 -->
      <geom type="cylinder" size="0.26 0.45" pos="-3.4 0.6 {z + 2.45}" material="orange"/>
      <geom type="cylinder" size="0.27 0.09" pos="-3.4 0.6 {z + 2.83}" material="dark"/>
      <geom type="capsule" size="0.045" fromto="-2.3 0 {z + 2} -2.3 0 {z + 3.7}" material="white"/>
      <geom type="capsule" size="0.025" fromto="-2.3 -0.55 {z + 3.2} -2.3 0.55 {z + 3.2}" material="white"/>
      <geom type="box" size="0.07 0.55 0.06" pos="-2.12 0 {z + 2.75}" euler="0 0 25" material="silver"/>
      <geom type="sphere" size="0.07" pos="-2.3 0 {z + 3.75}" material="red"/>
      <!-- 선수 장비 -->
      <geom type="cylinder" size="0.16 0.18" pos="4.1 0 {z + 0.18}" material="dark"/>
      <geom type="cylinder" size="0.22 0.03" pos="4.1 0 {z + 0.37}" material="silver"/>
    </body>

    <body name="robot" pos="{ROBOT_X} 0 {z + WHEEL_R}">
      <freejoint name="robot"/>
      <geom type="box" size="0.24 0.13 0.09" pos="0 0 0.03" material="dark" mass="5"/>
      <geom type="box" size="0.20 0.115 0.24" pos="0 0 0.36" material="white" mass="4"/>
      <geom type="capsule" size="0.06" fromto="-0.19 0 0.60 0.19 0 0.60" material="white" class="vis"/>
      <geom type="box" size="0.205 0.12 0.025" pos="0 0 0.20" material="orange" class="vis"/>
      <geom type="box" size="0.11 0.01 0.07" pos="0 -0.113 0.41" material="dark" class="vis"/>
      <geom type="box" size="0.075 0.01 0.010" pos="0 -0.118 0.41" material="glow" class="vis"/>
      <geom type="cylinder" size="0.045 0.06" pos="0 0 0.70" material="dark" class="vis"/>
      <geom type="box" size="0.17 0.11 0.10" pos="0 0 0.85" material="white" mass="1"/>
      <geom type="box" size="0.145 0.01 0.07" pos="0 -0.106 0.85" material="glass" class="vis"/>
      <geom type="sphere" size="0.028" pos="-0.06 -0.108 0.86" material="glow" class="vis"/>
      <geom type="sphere" size="0.028" pos="0.06 -0.108 0.86" material="glow" class="vis"/>
      <geom type="capsule" size="0.008" fromto="0.12 0 0.95 0.12 0 1.10" material="dark" class="vis"/>
      <geom type="sphere" size="0.022" pos="0.12 0 1.12" material="orange" class="vis"/>
      {wheel(+1)}
      {wheel(-1)}
    </body>
  </worldbody>
  <actuator>
    <motor joint="wheel_l" ctrlrange="-1 1" gear="10"/>
    <motor joint="wheel_r" ctrlrange="-1 1" gear="10"/>
  </actuator>
</mujoco>"""


def sea_height(x, y, t=0.0):
    """보기용 물결 [m]"""
    z = np.zeros(np.broadcast(x, y).shape)
    for a, lam, deg, ph in ((0.26, 13, 80, 0), (0.12, 7, 50, 1.3), (0.07, 4.1, 115, 2.1), (0.035, 2.3, 20, 0.4), (0.025, 1.7, 150, 4.0)):
        k = 2 * np.pi / lam
        th = np.deg2rad(deg)
        z = z + a * np.sin(k * (x * np.cos(th) + y * np.sin(th)) - np.sqrt(9.81 * k) * t + ph)
    return z


def load():
    m = mujoco.MjModel.from_xml_string(build_xml(), {"wood.png": wood_png()})
    g = np.linspace(-SEA_HALF, SEA_HALF, SEA_N)
    m.hfield_data[:] = np.clip(sea_height(g[None, :], g[:, None]) / SEA_H + 0.5, 0, 1).ravel()
    return m, mujoco.MjData(m)


def set_pose(m, d, roll=0.0, pitch=0.0, heave=0.0, robot_y=0.0, lean=0.0):
    """배의 기울기[도]와 로봇 위치를 직접 지정 (시안 이미지용, 물리 계산 아님)"""
    for name, v in (("roll", np.deg2rad(roll)), ("pitch", np.deg2rad(pitch)), ("heave", heave)):
        d.joint(name).qpos = v
    mujoco.mj_kinematics(m, d)
    R = d.body("ship").xmat.reshape(3, 3)
    p = d.body("ship").xpos + R @ np.array([ROBOT_X, robot_y, DECK_Z + 0.01]) + R[:, 2] * WHEEL_R
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.array([1.0, 0, 0]), np.deg2rad(lean))
    d.joint("robot").qpos = np.r_[p, q]
    mujoco.mj_forward(m, d)
