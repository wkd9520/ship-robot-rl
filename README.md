# 흔들리는 배 위 로봇의 자리 유지 강화학습

파도에 흔들리는 배 위에서 바퀴 2개 달린 로봇이 **넘어지지 않고 노란 원 안에 머물도록** 학습시킨 프로젝트입니다. MuJoCo로 환경을 직접 만들고 PPO, SAC, DQN을 비교했습니다.

![학습 전후 비교](results/demo.gif)

왼쪽부터 PPO, SAC, DQN입니다. 위는 학습 초반(1만 스텝), 아래는 학습 완료(100만 스텝)입니다.

## 학습된 로봇 실행하기

학습된 모델이 들어 있어서 **새로 학습하지 않고 바로 실행**할 수 있습니다. Windows 11과 Python 3.12에서 확인했습니다.

**1. 내려받기**

```
git clone https://github.com/wkd9520/ship-robot-rl.git
cd ship-robot-rl
```

Git이 없으면 이 페이지 위쪽의 **Code → Download ZIP**으로 받아 압축을 풀고, 그 폴더에서 터미널을 엽니다.

**2. 필요한 프로그램 설치** (처음 한 번)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

PowerShell에서 `activate`가 막히면 명령 프롬프트(cmd)에서 실행합니다. Mac과 Linux에서는 `source .venv/bin/activate`를 씁니다.

**3. 실행**

```
python view.py SAC
```

창이 열리고 로봇이 움직입니다. 처음에는 10초 넘게 걸릴 수 있습니다. 창을 닫으면 끝납니다.

| 명령 | 내용 |
|---|---|
| `python view.py SAC` | SAC 모델 (`PPO`, `DQN`으로 바꿀 수 있음) |
| `python view.py PPO 30` | 파도 크기를 30도로 고정 |
| `python view.py none` | 제어하지 않는 로봇 (금방 넘어짐) |

Mac에서는 `python` 대신 `mjpython`을 씁니다.

## 결과 확인하기

| 명령 | 내용 |
|---|---|
| `python evaluate.py` | 세 모델을 파도 크기마다 50번씩 시험해 아래 표의 값을 다시 계산 (몇 분 걸림) |
| `python tensorboard_log.py` | 학습 그래프를 http://localhost:6006 에 표시 (`Ctrl+C`로 종료) |

| 기준 | PPO | SAC | DQN |
|---|---|---|---|
| 성공률, 파도 5~20도 (학습한 범위) | 100% | 100% | 100% |
| 성공률, 파도 25도 | 72% | **100%** | 98% |
| 성공률, 파도 27도 | 6% | **98%** | 90% |
| 성공률, 파도 30도 | 0% | **66%** | 8% |
| 위치 오차, 파도 5~20도 | **1~3cm** | 3~6cm | 12~18cm |
| 학습 시간 | **28분** | 239분 | 33분 |

성공은 20초 동안 넘어지지 않고 원(반지름 0.62m) 안에 머문 경우입니다. 큰 파도에는 SAC가 가장 강하고, 학습 시간과 위치 정확도는 PPO가 가장 좋습니다.

## 폴더 구성

| 위치 | 내용 |
|---|---|
| [강화학습_텀프로젝트_발표.pptx](강화학습_텀프로젝트_발표.pptx) | 발표자료 |
| [notes](notes/강화학습%20텀프로젝트%20계획.md) | 프로젝트 기록 (문제 설정, 물리 모델, 하이퍼파라미터, 결과 분석) |
| `results/train` | 학습된 모델 (`final.zip`)과 학습 기록 |
| [results/video](results/video) | 학습 초반과 완료 영상 |
| `ship_env.py`, `ship_robot_model.py` | Gymnasium 환경, MuJoCo 로봇과 배 |
| `train.py` | 학습 코드와 하이퍼파라미터 |

## 다시 학습하기

```
python train.py PPO 10
```

알고리즘과 시드 번호를 적습니다. 결과는 `results/train/PPO_10`에 저장됩니다. 시드를 PPO 2, SAC 0, DQN 2로 하면 들어 있는 모델을 덮어씁니다.
