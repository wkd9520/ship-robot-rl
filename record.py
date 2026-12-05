"""학습한 로봇을 20초짜리 mp4로 찍는다. 모든 영상은 같은 파도에서 찍는다.

python record.py PPO 0 step_10000        results/video/PPO_0_step_10000.mp4 로 저장
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ship_env import ShipRobotEnv
from train import OUT, TOTAL_STEPS, env_kwargs, load_model

WAVE, SECONDS, FPS = 15, 20, 25
VIDEO = Path(__file__).parent / "results" / "video"
BOLD = ImageFont.truetype("malgunbd.ttf", 34)
PLAIN = ImageFont.truetype("malgun.ttf", 26)


def label(frame, title, text, failed):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle((0, 0, 470, 104), fill=(10, 25, 50, 200))
    draw.text((20, 8), title, font=BOLD, fill="white")
    draw.text((20, 58), text, font=PLAIN, fill=(255, 190, 90) if failed else "white")
    return np.asarray(img)


def record(algo, seed, name, out=OUT):
    steps = TOTAL_STEPS if name == "final" else int(name.split("_")[1])
    title = f"{algo}  {'학습 완료' if name == 'final' else '학습 초반'} ({steps // 10000}만 스텝)"
    model = load_model(algo, out / f"{algo}_{seed}" / name)
    env = ShipRobotEnv(wave=(WAVE, WAVE), render_mode="rgb_array", **env_kwargs(algo))
    VIDEO.mkdir(parents=True, exist_ok=True)
    path = VIDEO / f"{algo}_{seed}_{name}.mp4"
    falls, frames, episode = 0, 0, 0
    with imageio.get_writer(path, fps=FPS, codec="libx264", quality=6, macro_block_size=16) as video:
        while frames < SECONDS * FPS:
            obs, _ = env.reset(seed=episode)                  # 넘어지면 다시 시작한다
            episode += 1
            done = False
            while not done and frames < SECONDS * FPS:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                if env.steps % (50 // FPS) == 0 or terminated:
                    falls += terminated
                    text = f"파도 {WAVE}도   실패 {falls}번"
                    frame = label(env.render(), title, text, terminated)
                    for _ in range(FPS // 2 if terminated else 1):      # 넘어진 순간은 0.5초 멈춘다
                        video.append_data(frame)
                        frames += 1
    env.close()
    print(path.name, f"실패 {falls}번", flush=True)


if __name__ == "__main__":
    record(sys.argv[1], int(sys.argv[2]), sys.argv[3])
