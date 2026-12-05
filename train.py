"""본 학습: PPO, SAC, DQN을 같은 조건에서 3번씩 학습한다.

python train.py            9개를 동시에 학습
python train.py PPO 0      하나만 학습 (알고리즘, 시드)
"""
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

ALGOS, SEEDS = ("PPO", "SAC", "DQN"), (0, 1, 2)
TOTAL_STEPS = 1_000_000
SAVE_STEPS = (10_000, 50_000, 100_000, 250_000, 500_000)      # 중간 모델을 저장할 시점 (영상용)
OUT = Path(__file__).parent / "results" / "train"
BEST = {"PPO": 2, "SAC": 0, "DQN": 2}                         # 비교에 쓴 모델 (시험 보상이 가장 높은 시드)

# 세 알고리즘에 똑같이 맞춘 하이퍼파라미터. 나머지는 Stable-Baselines3 기본값
COMMON = dict(learning_rate=3e-4, gamma=0.99, batch_size=256, policy_kwargs=dict(net_arch=[256, 256]))


def env_kwargs(algo):
    return dict(n_actions=7) if algo == "DQN" else {}


def load_model(algo, path):
    import stable_baselines3 as sb3
    return getattr(sb3, algo).load(path, device="cpu")


def train(algo, seed, total_steps=TOTAL_STEPS, out=OUT):
    import stable_baselines3 as sb3
    import torch
    from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
    from stable_baselines3.common.monitor import Monitor

    from ship_env import ShipRobotEnv

    class SaveModels(BaseCallback):
        def _on_step(self):
            if self.num_timesteps in SAVE_STEPS:
                self.model.save(run / f"step_{self.num_timesteps}")
            return True

    torch.set_num_threads(1)
    run = out / f"{algo}_{seed}"
    run.mkdir(parents=True, exist_ok=True)
    env = Monitor(ShipRobotEnv(**env_kwargs(algo)), str(run / "train"), info_keywords=("is_success", "wave_deg"))
    eval_env = Monitor(ShipRobotEnv(**env_kwargs(algo)))
    eval_env.reset(seed=1000)                                 # 중간 평가의 파도는 모두 같게
    evaluation = EvalCallback(eval_env, n_eval_episodes=10, eval_freq=20_000, log_path=str(run), verbose=0)

    model = getattr(sb3, algo)("MlpPolicy", env, seed=seed, device="cpu", **copy.deepcopy(COMMON))
    start = time.time()
    model.learn(total_steps, callback=[SaveModels(), evaluation])
    model.save(run / "final")
    (run / "time.json").write_text(json.dumps({"minutes": (time.time() - start) / 60, "steps": model.num_timesteps}))
    print(f"{algo} {seed} 완료: {(time.time() - start) / 60:.0f}분", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        train(sys.argv[1], int(sys.argv[2]))
    else:
        jobs = [subprocess.Popen([sys.executable, "-X", "utf8", __file__, a, str(s)]) for s in SEEDS for a in ALGOS]
        codes = [j.wait() for j in jobs]
        print("모두 끝남. 종료 코드:", codes, flush=True)
