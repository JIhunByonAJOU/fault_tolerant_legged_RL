# How to Launch

명령은 클론한 `code_submit` 저장소의 루트에서 실행합니다. 체크포인트는 `checkpoints/`, 새 학습 결과는 `logs/`에 있습니다.

## 설치

검증 환경은 Linux, Python 3.8, NVIDIA CUDA GPU, Isaac Gym Preview 4, PyTorch 1.13.1+cu117, NumPy 1.23.5, `rsl_rl` v1.0.2입니다. 뷰어를 사용하려면 그래픽 세션과 Python Tk가 필요합니다.

```bash
# Python 3.8 가상환경을 활성화한 뒤 실행합니다.
export PYTHONNOUSERSITE=1
python -m pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install numpy==1.23.5 ninja tensorboard
python -m pip install -e /path/to/isaacgym/python
git clone --branch v1.0.2 https://github.com/leggedrobotics/rsl_rl.git ../rsl_rl
python -m pip install -e ../rsl_rl
python -m pip install -e .
```

`/path/to/isaacgym/python`은 자신의 Isaac Gym 설치 위치로 바꿉니다. Conda에서 Isaac Gym이 `libpython3.8.so.1.0`을 찾지 못하면 `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"`를 실행합니다.

## 저장된 정책 실행

### 최종 학생

아래 예시는 로봇 한 대의 2번 관절(왼쪽 앞다리 종아리)에 80% 토크 저하를 적용합니다. 관절 인덱스는 0부터 시작합니다.

```bash
python -m legged_gym.scripts.view_teacher243_failure \
  --task a1_official_wim_jt_failure_fullrange_onset \
  --checkpoint-path checkpoints/joint_trained_student_77500.pt \
  --policy-mode student --num_envs 1 --seed 1 \
  --degradation-mode fixed --fixed-joint-index 2 --fixed-degradation-rate 0.8 \
  --sim_device cuda:0 --rl_device cuda:0
```

### 교사

같은 뷰어에서 교사 태스크와 `teacher` 모드를 선택합니다. 아래의 `TEACHER_CHECKPOINT`에 표의 파일명을 넣으면 해당 교사를 실행합니다.

| 파일명 | 역할 |
| --- | --- |
| `nominal_teacher_22500.pt` | 정상 상태에서 학습한 교사 |
| `fault_trained_teacher_pretrain_43000.pt` | 고장 환경에서 사전학습한 공통 체크포인트 |
| `fault_trained_teacher_matched_77500.pt` | 공통 체크포인트에서 교사 PPO를 계속 학습한 비교 정책 |

```bash
TEACHER_CHECKPOINT=nominal_teacher_22500.pt
python -m legged_gym.scripts.view_teacher243_failure \
  --task a1_official_wim_teacher243_failure_fullrange \
  --checkpoint-path "checkpoints/$TEACHER_CHECKPOINT" \
  --policy-mode teacher --num_envs 1 --seed 1 \
  --degradation-mode fixed --fixed-joint-index 2 --fixed-degradation-rate 0.8 \
  --sim_device cuda:0 --rl_device cuda:0
```

## 학습

아래 명령은 GPU 병렬 환경 4,096개, 시드 1을 사용합니다. 시작만 확인하려면 `--num_envs 64`와 `--max_iterations 1` 또는 `--updates 1`로 줄이고 새 출력 경로를 지정합니다.

### 정상학습 교사와 공통 고장학습 교사

```bash
python -m legged_gym.scripts.train \
  --task a1_official_wim_teacher243 \
  --headless --sim_device cuda:0 --rl_device cuda:0 \
  --num_envs 4096 --seed 1 --max_iterations 22500 --save_interval 50 \
  --log_dir logs/nominal_teacher

python -m legged_gym.scripts.train \
  --task a1_official_wim_teacher243_failure_fullrange_fromscratch \
  --headless --sim_device cuda:0 --rl_device cuda:0 \
  --num_envs 4096 --seed 1 --max_iterations 43000 --save_interval 500 \
  --log_dir logs/fault_teacher_pretrain
```

두 명령은 각각 `logs/nominal_teacher/model_22500.pt`와 `logs/fault_teacher_pretrain/model_43000.pt`를 남깁니다.

### 43,000회에서 학생과 교사로 분기

두 명령은 기본적으로 제공된 `checkpoints/fault_trained_teacher_pretrain_43000.pt`에서 시작하고 옵티마이저는 새로 만듭니다. 위에서 직접 학습한 체크포인트를 쓰려면 **두 명령 모두**에 `--source-checkpoint logs/fault_teacher_pretrain/model_43000.pt`를 추가합니다.

- **교사·학생 공동학습**은 관측 이력을 사용하는 학생 인코더를 추가하고, 공동학습 시작 후 10,000회에 걸쳐 Actor 입력에서 학생 특징의 비중을 높입니다.
- **고장학습 교사 계속 학습**은 동일한 고장 발생 환경과 PPO 설정에서 특권 물리 정보를 사용해 교사 정책을 학습합니다.

```bash
python -m legged_gym.scripts.train_jt_student_width_fresh \
  --student-width 64 --initial-learning-rate 1e-5 --updates 34501 \
  --headless --sim_device cuda:0 --rl_device cuda:0 \
  --num_envs 4096 --seed 1 --log_dir logs/joint_trained_student

python -m legged_gym.scripts.train_fault_teacher_matched \
  --updates 34501 --headless --sim_device cuda:0 --rl_device cuda:0 \
  --num_envs 4096 --seed 1 --log_dir logs/fault_trained_teacher_matched
```

두 경로의 비교 지점은 각 출력 폴더의 `model_77500.pt`입니다. 같은 업데이트를 마친 시점의 최종 저장본은 `model_77501.pt`입니다. 새 학습 결과를 시연하려면 실행 명령의 `--checkpoint-path`만 해당 파일로 바꿉니다.
