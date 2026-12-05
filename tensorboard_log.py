"""학습 기록과 시험 결과를 텐서보드 로그로 바꾼다.

python tensorboard_log.py          로그를 만들고 텐서보드를 켠다 (http://localhost:6006)
"""
import json
import shutil
import sys
import types

# 시스템의 TensorFlow가 이 폴더를 읽지 못해서, 텐서보드가 TensorFlow 없이 돌게 한다
sys.modules["tensorboard.compat.notf"] = types.ModuleType("notf")

import numpy as np
import pandas as pd
from tensorboard import program
from torch.utils.tensorboard import SummaryWriter

from train import BEST, OUT

LOGS = OUT.parent / "tensorboard"


def write(algo, seed, table):
    run = OUT / f"{algo}_{seed}"
    log = SummaryWriter(str(LOGS / run.name))
    with open(run / "train.monitor.csv") as f:
        start = json.loads(f.readline()[1:])["t_start"]
        ep = pd.read_csv(f)
    step, clock = ep["l"].cumsum(), start + ep["t"]

    # 학습 중 기록: Stable-Baselines3처럼 최근 100개 에피소드의 평균
    mean = ep[["r", "l", "is_success"]].astype(float).rolling(100, min_periods=1).mean()
    for s in range(5_000, 1_000_001, 5_000):
        i = min(np.searchsorted(step, s), len(ep) - 1)
        for tag, col in (("ep_rew_mean", "r"), ("ep_len_mean", "l"), ("success_rate", "is_success")):
            log.add_scalar(f"rollout/{tag}", mean[col][i], s, clock[i])

    # 2만 스텝마다 한 중간 평가
    ev = np.load(run / "evaluations.npz")
    for k, s in enumerate(ev["timesteps"]):
        t = np.interp(s, step, clock)
        for tag, key in (("mean_reward", "results"), ("mean_ep_length", "ep_lengths"), ("success_rate", "successes")):
            log.add_scalar(f"eval/{tag}", ev[key][k].mean(), s, t)

    # 학습이 끝난 모델의 시험: 가로축(step)은 파도 크기(도)
    for _, row in table[(table["알고리즘"] == algo) & (table["시드"] == seed)].iterrows():
        log.add_scalar("test_by_wave/success_rate", row["성공률"], int(row["파도"]), clock.iloc[-1])
        log.add_scalar("test_by_wave/position_error_m", row["평균 오차"], int(row["파도"]), clock.iloc[-1])
    log.close()


if __name__ == "__main__":
    shutil.rmtree(LOGS, ignore_errors=True)
    table = pd.read_csv(OUT.parent / "compare" / "평가표.csv", encoding="utf-8-sig")
    for a, s in BEST.items():
        write(a, s, table)
    board = program.TensorBoard()
    board.configure(logdir=str(LOGS), port=6006, load_fast="false")
    board.main()
