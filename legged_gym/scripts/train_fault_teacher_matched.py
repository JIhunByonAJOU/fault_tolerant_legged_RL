"""Continue the standalone fault-trained teacher from the shared TF43000."""
import argparse
import json
from pathlib import Path
import signal
import sys

import isaacgym  # Must precede torch.

from legged_gym.envs import task_registry
from legged_gym.learning.teacher_runner import TeacherOnPolicyRunner
from legged_gym.scripts.train_jt_student_width_fresh import EXPECTED_TF_SHA256, TASK, TF, digest
from legged_gym.utils import get_args

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "fault_trained_teacher_matched.json"


def apply_archive(target, values):
    """Preserve mapping fields such as joint-angle/stiffness dictionaries."""
    for key, value in values.items():
        current = getattr(target, key, None)
        if isinstance(value, dict) and current is not None and not isinstance(current, dict):
            apply_archive(current, value)
        else:
            setattr(target, key, value)



class CurrentObservationView:
    """Keep onset physics/history unchanged; expose only current235 to PPO."""
    num_obs = 235

    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    @property
    def episode_length_buf(self):
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.env.episode_length_buf = value

    def get_observations(self):
        return self.env.get_observations()[:, :235]

    def reset(self):
        result = self.env.reset()
        if isinstance(result, tuple):
            return (result[0][:, :235],) + result[1:]
        return result[:, :235]

    def step(self, actions):
        obs, privileged, rewards, dones, infos = self.env.step(actions)
        return obs[:, :235], privileged, rewards, dones, infos



def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--source-checkpoint", type=Path, help="Optional locally trained model_43000.pt")
    parser.add_argument("--updates", type=int, default=34501)
    options, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    args = get_args()
    if options.updates < 1:
        parser.error("--updates must be positive")
    if not args.log_dir:
        parser.error("--log_dir is required")
    if args.resume or args.load_run is not None or args.checkpoint is not None:
        parser.error("Use --source-checkpoint to start with a fresh optimizer")

    output = Path(args.log_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    source = (options.source_checkpoint or TF).resolve()
    if options.source_checkpoint is None and digest(source) != EXPECTED_TF_SHA256:
        raise RuntimeError("Bundled TF43000 checkpoint hash changed")

    config = json.loads(CONFIG.read_text())
    train = config["training"]
    train["runner"]["max_iterations"] = options.updates
    env_cfg, _ = task_registry.get_cfgs(TASK)
    apply_archive(env_cfg, config["environment"])
    args.task = TASK
    args.seed = 1 if args.seed is None else args.seed
    physical, _ = task_registry.make_env(TASK, args, env_cfg=env_cfg)
    runner = TeacherOnPolicyRunner(CurrentObservationView(physical), train,
                                   log_dir=str(output), device=args.rl_device)
    runner.load(str(source), load_optimizer=False)
    if runner.current_learning_iteration != 43000:
        raise ValueError("Expected an iteration-43000 teacher checkpoint")

    def stop(number, _frame):
        runner.request_stop("signal {}".format(number))

    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, stop)
    try:
        runner.learn(num_learning_iterations=options.updates, init_at_random_ep_len=True)
    finally:
        physical.gym.destroy_sim(physical.sim)


if __name__ == "__main__":
    main()
