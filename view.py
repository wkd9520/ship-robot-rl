"""환경을 실시간 창으로 본다. 창을 닫으면 끝난다.

python view.py SAC        학습한 SAC가 로봇을 움직인다 (PPO, DQN도 가능)
python view.py SAC 25     파도 크기를 25도로 고정한다 (생략하면 5~20도에서 무작위)
python view.py none       제어하지 않는다 (금방 넘어진다)
"""
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

import ship_robot_model as model
from ship_env import CONTROL_DT, ShipRobotEnv
from train import BEST, OUT, env_kwargs, load_model

algo = sys.argv[1] if len(sys.argv) > 1 else "SAC"
wave = (float(sys.argv[2]),) * 2 if len(sys.argv) > 2 else (5.0, 20.0)
agent = None if algo == "none" else load_model(algo, OUT / f"{algo}_{BEST[algo]}" / "final")

env = ShipRobotEnv(wave=wave, **env_kwargs(algo))
model.SEA_N = 150                                    # 창이 끊기지 않게 바다를 성기게 그린다
m, d = model.load()
m.vis.quality.shadowsize = 4096
grid = np.linspace(-model.SEA_HALF, model.SEA_HALF, model.SEA_N)

with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as viewer:
    viewer.cam.lookat[:] = 0.5, 0.0, 1.6
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 10.5, 128, -22
    viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
    print("window open", flush=True)
    while viewer.is_running():
        obs, info = env.reset()
        viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "Agent\nWave", f"{algo}\n{info['wave_deg']:.0f} deg"))
        print(f"wave {info['wave_deg']:.0f} deg", flush=True)
        done, frames, start = False, 0, time.perf_counter()
        next_time = start
        while viewer.is_running() and not done:
            action = agent.predict(obs, deterministic=True)[0] if agent else np.zeros(1)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            if time.perf_counter() < next_time + CONTROL_DT:          # 늦어지면 화면을 건너뛰어 실제 속도를 지킨다
                with viewer.lock():
                    d.qpos[:] = env.d.qpos
                    mujoco.mj_forward(m, d)
                    sea = model.sea_height(grid[None, :], grid[:, None], env.steps * CONTROL_DT)
                    m.hfield_data[:] = np.clip(sea / model.SEA_H + 0.5, 0, 1).ravel()
                viewer.update_hfield(0)
                viewer.sync()
                frames += 1
            next_time += CONTROL_DT
            time.sleep(max(0.0, next_time - time.perf_counter()))
        real = time.perf_counter() - start
        print(f"  {env.steps * CONTROL_DT:.1f} s (real {real:.1f} s, {frames / real:.0f} fps)", flush=True)
        time.sleep(1.0)
