# Fault-Tolerant Quadruped Locomotion

**관절 토크 저하에 강건한 교사·학생 기반 강화학습**

한 관절의 모터 출력이 줄어들면, 평소와 같은 제어 명령을 보내도 로봇은 균형을 잃거나 경로를 벗어날 수 있습니다. 이 프로젝트는 **고장 관절과 저하율을 입력받지 않고도** 최근 1초의 관측 이력을 이용해 보행과 명령 추종을 유지하는 정책을 학습합니다. Unitree A1을 Isaac Gym에서 비교 평가했습니다.

[발표 포스터](#발표-포스터) · [논문 원고 PDF](docs/submission/ieie2026/private/latex/preview/proceedings.pdf) · [평가 데이터](datasets/ieie2026_fixed2112/README.md)

## 비교 영상

각 30초 영상은 자동으로 반복 재생됩니다. GIF를 누르면 MP4로도 볼 수 있습니다.

**학습 초기와 최종** · 계단 전진 · 왼쪽 앞다리 종아리 관절 토크 80% 저하

<p align="center">
  <a href="docs/assets/comparison-learning.mp4"><img src="docs/assets/comparison-learning.gif" width="920" alt="왼쪽 Student 43500, 오른쪽 Student 77500. 학습 초기와 최종 비교 영상."></a>
</p>

**계단 주행** · Normal과 Student · 왼쪽 앞다리 종아리 관절 토크 80% 저하

<p align="center">
  <a href="docs/assets/comparison-stairs.mp4"><img src="docs/assets/comparison-stairs.gif" width="920" alt="왼쪽 Normal 22500, 오른쪽 Student 77500. 계단 주행 비교 영상."></a>
</p>

**장애물 구간 주행** · Normal과 Student · 왼쪽 뒷다리 종아리 관절 토크 80% 저하

<p align="center">
  <a href="docs/assets/comparison-obstacles.mp4"><img src="docs/assets/comparison-obstacles.gif" width="920" alt="왼쪽 Normal 22500, 오른쪽 Student 77500. 장애물 구간 대각 주행 비교 영상."></a>
</p>

## 한 관절의 토크를 완전히 잃었을 때

| 지표 | Normal | Student | 변화 |
| --- | ---: | ---: | ---: |
| 생존율 ↑ | 52.08% | **89.24%** | +37.15%p |
| 완주율 ↑ | 23.84% | **86.73%** | +62.89%p |
| 경로 횡오차 RMSE ↓ | 0.225 m | **0.080 m** | −64.6% |

전체 평가는 **26,352개 시행**으로, 전진·대각·횡이동·사인파 경로에 0–100% 토크 저하를 적용했습니다. 표는 100% 저하 조건의 집계이며, 변화량은 반올림 전 값으로 계산했습니다. 생존율은 낙상 없이 평가를 마친 비율입니다. 완주율은 경로 횡오차 0.5 m 미만으로 목표에 도달한 비율입니다.

### 토크 저하율별 성능 그래프

<table>
  <tr>
    <td align="center" width="50%">
      <strong>완주율 ↑</strong><br>
      <a href="docs/assets/results/completion.svg"><img src="docs/assets/results/completion.svg" width="410" alt="토크 저하율별 Normal과 Student의 완주율 곡선"></a>
    </td>
    <td align="center" width="50%">
      <strong>생존율 ↑</strong><br>
      <a href="docs/assets/results/survival.svg"><img src="docs/assets/results/survival.svg" width="410" alt="토크 저하율별 Normal과 Student의 생존율 곡선"></a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>종방향 속도 RMSE ↓</strong><br>
      <a href="docs/assets/results/longitudinal-velocity-rmse.svg"><img src="docs/assets/results/longitudinal-velocity-rmse.svg" width="410" alt="토크 저하율별 종방향 속도 추종 오차, m/s"></a>
    </td>
    <td align="center" width="50%">
      <strong>횡방향 속도 RMSE ↓</strong><br>
      <a href="docs/assets/results/lateral-velocity-rmse.svg"><img src="docs/assets/results/lateral-velocity-rmse.svg" width="410" alt="토크 저하율별 횡방향 속도 추종 오차, m/s"></a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Yaw 각속도 RMSE ↓</strong><br>
      <a href="docs/assets/results/yaw-rate-rmse.svg"><img src="docs/assets/results/yaw-rate-rmse.svg" width="410" alt="토크 저하율별 Yaw 각속도 추종 오차, rad/s"></a>
    </td>
    <td align="center" width="50%">
      <strong>경로 횡오차 RMSE ↓</strong><br>
      <a href="docs/assets/results/cross-track-rmse.svg"><img src="docs/assets/results/cross-track-rmse.svg" width="410" alt="토크 저하율별 목표 경로와의 횡오차, m"></a>
    </td>
  </tr>
</table>

낮은 토크 저하율에서는 두 정책의 추종 오차가 대체로 비슷했고, 60–100% 저하에서는 Student의 속도·회전·경로 추종 오차가 모두 작았습니다. 이 결과는 학습 조건·입력·학습량이 다른 두 고정 정책의 시뮬레이션 비교이며, 정책별 학습 시드 1개와 평가 시드 3개를 사용했습니다.

[관절별 낙상률](datasets/ieie2026_fixed2112/figures/paper_student_fall_rate_heatmap.png) · [평가 조건과 지표 정의](datasets/ieie2026_fixed2112/DATA_DETAILS.md)

## 고장 정보를 직접 입력하지 않는 정책

1. **고장 조건에서 보행을 학습합니다.** Isaac Gym의 4,096개 병렬 환경에서 한 관절의 PD 제어 토크에 잔존 비율 `1 − d`를 반영합니다. 학습 중에는 관절과 저하율을 무작위로 정하고, 2–10초 사이의 무작위 시점에 고장을 적용합니다.
2. **관측 이력으로 교사 특징을 학습합니다.** 교사는 모터 배율과 고장 표지 등 45차원 물리 정보로 8차원 특징을 만듭니다. 학생은 최근 50프레임의 48차원 관측으로 이 특징을 모방합니다. 10,000회의 공동학습 동안 학생 특징의 비중을 0%에서 100%로 높이고, 보행 정책은 PPO로 갱신합니다.
3. **평가에서는 학생 경로를 사용합니다.** Actor가 현재 관측 235차원과 학생 특징 8차원을 받아, 50 Hz로 12개 관절의 목표 각도를 출력합니다.

<p align="center">
  <img src="docs/submission/ieie2026/paper_assets/paper_architecture.png" width="560" alt="교사 MLP와 학생 CNN이 8차원 특징을 만들고, 현재 관측 235차원과 결합해 Actor와 Critic의 입력을 구성하는 공동학습 구조">
</p>

[공동학습 보상과 교사·학생 특징 비중](docs/submission/ieie2026/paper_assets/paper_learning.png) · [토크 모델·학습 설정·체크포인트](docs/submission/ieie2026/paper_assets/MANUSCRIPT_EVIDENCE.md)

## 설치와 평가 재현

Isaac Gym Preview 4, Python 3.8, CUDA를 지원하는 PyTorch, `rsl_rl` v1.0.2 환경에서 저장소 루트를 기준으로 설치합니다.

```bash
python -m pip install -e /path/to/isaacgym/python
python -m pip install -e /path/to/rsl_rl
python -m pip install -e .
```

- **코드** · [A1 환경과 정책 설정](legged_gym/envs/a1_official_wim_teacher/) · [PPO 및 교사·학생 학습](legged_gym/learning/) · [평가와 뷰어](legged_gym/scripts/)
- **결과 재현** · [원시 평가 데이터·CSV·그림 재생성 방법](datasets/ieie2026_fixed2112/README.md) · [시뮬레이션 수집 설정](datasets/ieie2026_fixed2112/reproducibility/README.md). 원시 궤적은 Git LFS로 제공하며, 시뮬레이션 재실행에 필요한 정책 체크포인트는 별도로 준비해야 합니다.
- **이전 실험** · [Failure Teacher와 JT71500 비교](docs/results/p5-tf43000-vs-jt71500.md). 위 포스터와 결과 표는 Normal과 JT77500 Student의 비교입니다.

## 발표 포스터

[2026 추계학술대회 최종 포스터 PDF](docs/assets/ieie2026-poster-ko.pdf)

<p align="center">
  <a href="docs/assets/ieie2026-poster-ko.pdf"><img src="docs/assets/ieie2026-poster-ko-preview.png" width="820" alt="안넘어지조의 2026 추계학술대회 최종 포스터"></a>
</p>

## 기반 연구와 라이선스

[Legged Gym](https://github.com/leggedrobotics/legged_gym)과 [Isaac Gym](https://arxiv.org/abs/2108.10470)을 기반으로, [Saving the Limping](https://arxiv.org/abs/2210.00474)의 교사·학생 공동학습과 [RMA](https://arxiv.org/abs/2107.04034)의 이력 기반 적응을 [ADAPT](https://doi.org/10.1145/3627676.3627686) 계열의 관절 토크 저하 모델에 적용했습니다. [병렬 강화학습](https://proceedings.mlr.press/v164/rudin22a.html)과 [PPO](https://arxiv.org/abs/1707.06347) 설정을 사용합니다.

라이선스는 [LICENSE](LICENSE)와 [타사 라이선스](licenses/)에서 확인할 수 있습니다.
