"""흔들리는 배 위에서 자리를 지키는 2륜 로봇 - Gymnasium 환경

import ship_env 을 하면 gym.make("ShipRobot-v0") 로 만들 수 있다.
"""
import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco
import numpy as np

import ship_robot_model as model

CONTROL_DT = 0.02                                    # 행동을 정하는 간격 [s]
EPISODE_STEPS = 1000                                 # 20초
RAMP = 3.0                                           # 파도가 다 커지는 데 걸리는 시간 [s]
CIRCLE_R = 0.62                                      # 노란 원 반지름 [m]
DECK_LIMIT = 1.9                                     # 이보다 멀어지면 갑판 이탈 [m]
FALL_ANGLE = 0.7                                     # 이보다 기울면 넘어짐 [rad]
SHIP_INERTIA = np.array([8000.0, 60000.0, 14000.0])  # 상하, 앞뒤, 좌우 흔들림
OBS_SCALE = np.array([1.0, 1.0, 0.3, 2.0, 1.0])      # 위치, 속도, 기울기, 회전 속도, 직전 행동


def physics_model():
    """보기용 부품을 뺀 가벼운 모델 (학습용)"""
    root = ET.fromstring(model.build_xml())
    for body in root.iter():
        if body.tag in ("body", "worldbody"):
            for g in body.findall("geom"):
                if g.get("mass") is None and g.get("name") != "deck_col":
                    body.remove(g)
    asset = root.find("asset")
    for e in list(asset):
        if e.tag != "material":
            asset.remove(e)
        else:
            e.attrib.pop("texture", None)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class ShipRobotEnv(gym.Env):
    """
    관측값: 로봇 자신의 센서값 5개 x 최근 history번 (배의 기울기는 주지 않는다)
    행동:   바퀴를 돌리는 힘 (-1 ~ 1). n_actions를 정하면 그 개수의 단계 중 하나를 고른다 (DQN용)
    wave:   파도 크기 (최소, 최대) [도]. 에피소드마다 이 범위에서 무작위로 정한다
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, wave=(5.0, 20.0), history=5, n_actions=None, render_mode=None):
        self.wave, self.history, self.render_mode = wave, history, render_mode
        self.m = physics_model()
        self.d = mujoco.MjData(self.m)
        self.substeps = round(CONTROL_DT / self.m.opt.timestep)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (5 * history,), np.float32)
        if n_actions is None:
            self.levels = None
            self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        else:
            self.levels = np.linspace(-1.0, 1.0, n_actions)
            self.action_space = gym.spaces.Discrete(n_actions)
        self.renderer = None

    # ---------- 배의 움직임 ----------
    def _new_wave(self):
        self.wave_deg = self.np_random.uniform(*self.wave)
        a = np.deg2rad(self.wave_deg)
        self.amp = np.array([0.02 * self.wave_deg, 0.7 * a, 0.3 * a])    # 상하 흔들림, 좌우 흔들림 2개
        self.freq = 2 * np.pi / 6.0 * np.array([0.8, 1.0, 1.37])         # 주기 약 6초
        self.phase = self.np_random.uniform(0, 2 * np.pi, 3)

    def _move_ship(self, t):
        """배의 위치, 속도, 가속도를 파도대로 정해 준다 (로봇은 배를 밀지 못한다)"""
        s = self.amp * np.sin(self.freq * t + self.phase)
        v = self.amp * self.freq * np.cos(self.freq * t + self.phase)
        a = -self.freq ** 2 * s
        # 배는 수평에서 출발해 RAMP초에 걸쳐 흔들리기 시작한다 (g: 0 -> 1)
        x = min(t / RAMP, 1.0)
        g, dg, ddg = x * x * (3 - 2 * x), 6 * x * (1 - x) / RAMP, (6 - 12 * x) / RAMP ** 2 * (x < 1)
        s, v, a = g * s, g * v + dg * s, g * a + 2 * dg * v + ddg * s
        self.d.qpos[:3] = s[0], 0.0, s[1] + s[2]
        self.d.qvel[:3] = v[0], 0.0, v[1] + v[2]
        self.d.qfrc_applied[:3] = SHIP_INERTIA * (a[0], 0.0, a[1] + a[2])

    # ---------- 로봇 상태 ----------
    def _state(self):
        """갑판 위 위치, 바퀴 속도, 몸통 기울기, 회전 속도. 앞으로 구르는 방향(-y)이 +"""
        d, ship, robot = self.d, self.d.body("ship"), self.d.body("robot")
        position = -(ship.xmat.reshape(3, 3).T @ (robot.xpos - ship.xpos))[1]
        rot = robot.xmat.reshape(3, 3)
        lean = np.arctan2(-rot[1, 2], rot[2, 2])
        lean_rate = d.joint("robot").qvel[3]
        wheel = (d.joint("wheel_l").qvel[0] + d.joint("wheel_r").qvel[0]) / 2
        return np.array([position, (wheel + lean_rate) * model.WHEEL_R, lean, lean_rate])

    def _observe(self, force):
        self.frames = np.roll(self.frames, -1, axis=0)
        self.frames[-1] = np.r_[self.state, force] / OBS_SCALE
        return self.frames.ravel().astype(np.float32)

    # ---------- Gymnasium ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        self._new_wave()
        self._move_ship(0.0)

        # 원 근처에 거의 똑바로 세운다
        y = self.np_random.uniform(-0.2, 0.2)
        lean = self.np_random.uniform(-0.05, 0.05)
        d.joint("robot").qpos = [model.ROBOT_X, y, model.DECK_Z + model.WHEEL_R, np.cos(lean / 2), np.sin(lean / 2), 0, 0]
        mujoco.mj_forward(m, d)

        self.steps, self.left_circle = 0, False
        self.state = self._state()
        self.frames = np.tile(np.r_[self.state, 0.0] / OBS_SCALE, (self.history, 1))
        return self.frames.ravel().astype(np.float32), self._info()

    def step(self, action):
        force = self.levels[action] if self.levels is not None else float(np.clip(action, -1, 1)[0])
        self.d.ctrl[:] = force
        for k in range(self.substeps):
            self._move_ship(self.steps * CONTROL_DT + k * self.m.opt.timestep)
            mujoco.mj_step(self.m, self.d)
        self.steps += 1
        self._move_ship(self.steps * CONTROL_DT)
        mujoco.mj_kinematics(self.m, self.d)

        self.state = self._state()
        position, speed, lean, lean_rate = self.state
        self.left_circle |= abs(position) > CIRCLE_R
        terminated = bool(abs(lean) > FALL_ANGLE or abs(position) > DECK_LIMIT)
        truncated = not terminated and self.steps >= EPISODE_STEPS

        # 원 중심에 가까울수록 +, 흔들리거나 힘을 많이 쓰면 -, 넘어지면 큰 -
        reward = 1.0 - abs(position) / DECK_LIMIT - 0.05 * speed ** 2 - 0.02 * lean_rate ** 2 - 0.05 * force ** 2
        if terminated:
            reward = -10.0

        info = self._info()
        if terminated or truncated:
            info["is_success"] = truncated and not self.left_circle
        return self._observe(force), float(reward), terminated, truncated, info

    def _info(self):
        return {"position": float(self.state[0]), "wave_deg": float(self.wave_deg)}

    def render(self):
        if self.renderer is None:
            self.full_m, self.full_d = model.load()
            self.renderer = mujoco.Renderer(self.full_m, 720, 1280)
            self.grid = np.linspace(-model.SEA_HALF, model.SEA_HALF, model.SEA_N)
            self.cam = mujoco.MjvCamera()
            self.cam.lookat[:] = 0.9, 0.0, 1.5
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 7.0, 128, -24
        sea = model.sea_height(self.grid[None, :], self.grid[:, None], self.steps * CONTROL_DT)
        self.full_m.hfield_data[:] = np.clip(sea / model.SEA_H + 0.5, 0, 1).ravel()
        self.renderer._gl_context.make_current()
        mujoco.mjr_uploadHField(self.full_m, self.renderer._mjr_context, 0)
        self.full_d.qpos[:] = self.d.qpos
        mujoco.mj_forward(self.full_m, self.full_d)
        self.renderer.update_scene(self.full_d, self.cam)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


gym.register(id="ShipRobot-v0", entry_point=ShipRobotEnv)
