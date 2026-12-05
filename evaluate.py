"""학습한 로봇을 같은 파도에서 시험한다.

python evaluate.py        PPO, SAC, DQN을 파도 5~30도에서 50번씩 시험해 표로 보여 준다
"""
import numpy as np

from ship_env import ShipRobotEnv


def evaluate(agent, wave_deg, episodes=20, **env_kwargs):
    """파도 크기를 고정하고 여러 번 시험한 결과를 돌려준다"""
    env = ShipRobotEnv(wave=(wave_deg, wave_deg), **env_kwargs)
    out = []
    for seed in range(episodes):
        obs, _ = env.reset(seed=seed)
        errors, total, done = [], 0.0, False
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            errors.append(abs(info["position"]))
            total += reward
            done = terminated or truncated
        out.append([total, len(errors) / 50, truncated, info["is_success"], np.mean(errors), np.max(errors)])
    return dict(zip(("보상", "버틴 시간", "안 넘어짐", "성공률", "평균 오차", "최대 오차"), np.mean(out, axis=0)))


def test(job):
    import torch

    from train import BEST, OUT, env_kwargs, load_model
    torch.set_num_threads(1)
    algo, wave = job
    result = evaluate(load_model(algo, OUT / f"{algo}_{BEST[algo]}" / "final"), wave, 50, **env_kwargs(algo))
    return f"{result['성공률'] * 100:.0f}% / {result['평균 오차'] * 100:.0f}cm"


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    algos, waves = ("PPO", "SAC", "DQN"), (5, 10, 15, 20, 25, 27, 30)
    print("성공률 / 위치 오차 (몇 분 걸림)", flush=True)
    with ProcessPoolExecutor() as pool:
        cells = list(pool.map(test, [(a, w) for w in waves for a in algos]))
    print("파도 ", *(f"{a:>12}" for a in algos))
    for k, w in enumerate(waves):
        print(f"{w:>3}도", *(f"{c:>12}" for c in cells[3 * k:3 * k + 3]))
