# Fault-Tolerant Quadruped Locomotion

**관절 토크 저하에 강건한 교사·학생 기반 강화학습**

한 관절의 모터 출력이 줄어들면, 평소와 같은 제어 명령을 보내도 로봇은 균형을 잃거나 경로를 벗어날 수 있습니다. 이 프로젝트는 **고장 관절과 저하율을 입력받지 않고도** 최근 1초의 관측 이력을 이용해 보행과 명령 추종을 유지하는 정책을 학습합니다. Unitree A1을 Isaac Gym에서 비교 평가했습니다.

[발표 포스터](#발표-포스터) · [논문 원고 PDF](https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/docs/submission/ieie2026/private/latex/preview/proceedings.pdf) · [평가 데이터](https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/datasets/ieie2026_fixed2112/README.md)

## 비교 영상

각 30초 영상은 자동으로 반복 재생됩니다. GIF를 누르면 MP4로도 볼 수 있습니다.

**학습 초기와 최종** · 계단 전진 · 왼쪽 앞다리 종아리 관절 토크 80% 저하

<p align="center">
  <a href="https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/docs/assets/comparison-learning.mp4"><img src="https://raw.githubusercontent.com/JIhunByonAJOU/fault_tolerant_legged_RL/main/docs/assets/comparison-learning.gif" width="920" alt="왼쪽 Student 43500, 오른쪽 Student 77500. 학습 초기와 최종 비교 영상."></a>
</p>

**계단 주행** · Normal과 Student · 왼쪽 앞다리 종아리 관절 토크 80% 저하

<p align="center">
  <a href="https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/docs/assets/comparison-stairs.mp4"><img src="https://raw.githubusercontent.com/JIhunByonAJOU/fault_tolerant_legged_RL/main/docs/assets/comparison-stairs.gif" width="920" alt="왼쪽 Normal 22500, 오른쪽 Student 77500. 계단 주행 비교 영상."></a>
</p>

**장애물 구간 주행** · Normal과 Student · 왼쪽 뒷다리 종아리 관절 토크 80% 저하

<p align="center">
  <a href="https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/docs/assets/comparison-obstacles.mp4"><img src="https://raw.githubusercontent.com/JIhunByonAJOU/fault_tolerant_legged_RL/main/docs/assets/comparison-obstacles.gif" width="920" alt="왼쪽 Normal 22500, 오른쪽 Student 77500. 장애물 구간 대각 주행 비교 영상."></a>
</p>

## 한 관절의 토크를 완전히 잃었을 때

| 지표 | 정상학습 교사 | 고장학습 교사 | 공동학습 학생 |
| --- | ---: | ---: | ---: |
| 생존율 ↑ | 52.08% | 92.36% | 89.27% |
| 완주율 ↑ | 23.84% | 91.32% | 86.84% |
| 경로 횡오차 RMSE ↓ | 0.225 m | 0.055 m | 0.077 m |

전진·대각·횡이동·사인파 경로에 0–100% 토크 저하를 적용했습니다. 정책마다 동일한 13,176개 조건을 사용했고, 표는 정책당 2,592개인 토크 100% 저하 조건의 결과입니다. 정상학습 교사는 기존 평가를 재집계했고, 고장학습 교사와 공동학습 학생은 같은 조건에서 다시 실행했습니다. 생존율은 낙상 없이 평가를 마친 비율이고, 완주율은 목표 지점에 도달할 때 경로 횡오차가 0.5 m 미만인 비율입니다.

### 토크 저하율별 성능 그래프

![정상학습 교사, 고장학습 교사, 공동학습 학생의 토크 저하율별 생존율과 완주율](https://raw.githubusercontent.com/JIhunByonAJOU/fault_tolerant_legged_RL/main/docs/assets/results/survival-completion.png)

![세 정책의 토크 저하율별 종방향 속도, 횡방향 속도, 요 각속도, 경로 횡오차 RMSE](https://raw.githubusercontent.com/JIhunByonAJOU/fault_tolerant_legged_RL/main/docs/assets/results/tracking-rmse.png)

60–100% 토크 저하에서 네 RMSE는 고장학습 교사, 공동학습 학생, 정상학습 교사 순으로 작았습니다. 100% 저하에서 학생은 고장 정보를 직접 입력받지 않고 정상학습 교사보다 경로 횡오차 RMSE를 65.9% 줄였습니다. 고장학습 교사와 학생은 고장 조건으로 학습한 동일한 43,000회 체크포인트에서 시작해 학습량을 맞췄습니다. 정상학습 교사는 별도 학습 계보를 사용했습니다.

[기존 평가의 관절별 낙상률](https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/datasets/ieie2026_fixed2112/figures/paper_student_fall_rate_heatmap.png) · [평가 조건과 지표 정의](https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/datasets/ieie2026_fixed2112/DATA_DETAILS.md)

## 고장 정보를 직접 입력하지 않는 정책

1. **고장 조건에서 보행을 학습합니다.** Isaac Gym의 4,096개 병렬 환경에서 한 관절의 PD 제어 토크에 잔존 비율 `1 − d`를 반영합니다. 학습 중에는 관절과 저하율을 무작위로 정하고, 2–10초 사이의 무작위 시점에 고장을 적용합니다.
2. **관측 이력으로 교사 특징을 학습합니다.** 교사는 모터 배율과 고장 표지 등 45차원 물리 정보로 8차원 특징을 만듭니다. 학생은 최근 50프레임의 48차원 관측으로 이 특징을 모방합니다. 10,000회의 공동학습 동안 학생 특징의 비중을 0%에서 100%로 높이고, 보행 정책은 PPO로 갱신합니다.
3. **평가에서는 학생 경로를 사용합니다.** Actor가 현재 관측 235차원과 학생 특징 8차원을 받아, 50 Hz로 12개 관절의 목표 각도를 출력합니다.

<p align="center">
  <img src="https://raw.githubusercontent.com/JIhunByonAJOU/fault_tolerant_legged_RL/main/docs/submission/ieie2026/paper_assets/paper_architecture.png" width="560" alt="교사 MLP와 학생 CNN이 8차원 특징을 만들고, 현재 관측 235차원과 결합해 Actor와 Critic의 입력을 구성하는 공동학습 구조">
</p>

[공동학습 보상과 교사·학생 특징 비중](https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/docs/submission/ieie2026/paper_assets/paper_learning.png) · [토크 모델·학습 설정·체크포인트](https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/docs/submission/ieie2026/paper_assets/MANUSCRIPT_EVIDENCE.md)

## 설치와 평가 재현

Isaac Gym Preview 4, Python 3.8, CUDA를 지원하는 PyTorch, `rsl_rl` v1.0.2 환경에서 저장소 루트를 기준으로 설치합니다.

```bash
python -m pip install -e /path/to/isaacgym/python
python -m pip install -e /path/to/rsl_rl
python -m pip install -e .
```

- **코드** · [A1 환경과 정책 설정](legged_gym/envs/a1_official_wim_teacher/) · [PPO 및 교사·학생 학습](legged_gym/learning/) · [평가와 뷰어](https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/tree/main/legged_gym/scripts)
- **결과 재현** · [원시 평가 데이터·CSV·그림 재생성 방법](https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/datasets/ieie2026_fixed2112/README.md) · [시뮬레이션 수집 설정](https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/datasets/ieie2026_fixed2112/reproducibility/README.md). 원시 궤적은 Git LFS로 제공하며, 정책 가중치는 [체크포인트 폴더](checkpoints/)에서 받을 수 있습니다.
- **이전 실험** · [Failure Teacher와 JT71500 비교](https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/docs/results/p5-tf43000-vs-jt71500.md). 아래 포스터는 정상학습 교사와 공동학습 학생의 기존 비교를 담고 있습니다.

## 발표 포스터

[2026 추계학술대회 최종 포스터 PDF](https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/docs/assets/ieie2026-poster-ko.pdf)

<p align="center">
  <a href="https://github.com/JIhunByonAJOU/fault_tolerant_legged_RL/blob/main/docs/assets/ieie2026-poster-ko.pdf"><img src="https://raw.githubusercontent.com/JIhunByonAJOU/fault_tolerant_legged_RL/main/docs/assets/ieie2026-poster-ko-preview.png" width="820" alt="안넘어지조의 2026 추계학술대회 최종 포스터"></a>
</p>

## 기반 연구와 라이선스

[Legged Gym](https://github.com/leggedrobotics/legged_gym)과 [Isaac Gym](https://arxiv.org/abs/2108.10470)을 기반으로, [Saving the Limping](https://arxiv.org/abs/2210.00474)의 교사·학생 공동학습과 [RMA](https://arxiv.org/abs/2107.04034)의 이력 기반 적응을 [ADAPT](https://doi.org/10.1145/3627676.3627686) 계열의 관절 토크 저하 모델에 적용했습니다. [병렬 강화학습](https://proceedings.mlr.press/v164/rudin22a.html)과 [PPO](https://arxiv.org/abs/1707.06347) 설정을 사용합니다.

라이선스는 [LICENSE](LICENSE)와 [타사 라이선스](licenses/)에서 확인할 수 있습니다.
