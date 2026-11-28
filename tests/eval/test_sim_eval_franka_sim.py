"""Smoke test for evaluate_and_log (the live sim-eval loop the trainer runs
periodically during training) on franka_sim tasks: a single-target task with
the target-mask stream, and a long-horizon task with a per-episode nail count
(2-6, as recorded), in every action mode its dataset has labels for. Not
testing model quality -- only that the rollout loop runs to completion without
crashing, through FrankaSimTask's whole eval stack (FrankaSimObservation,
FrankaSimWrongTarget, seeded reset_env with franka_sim's benchmark options).

franka_sim is installed separately (see the README); skipped without it. The
env reads the dataset's Hub metadata (camera resolution, normalization), but
no episode data.
"""

import gymnasium as gym
import pytest
from policy_helpers import build_tiny_policy

from savannah.data.dataset import DataSetConfig
from savannah.tasks.franka_sim import (
    ACTION_KEY,
    ACTION_MODES,
    DELTA_ACTION_KEY,
    JOINT_ACTION_KEY,
    STATE_DIM,
    FrankaSimTask,
)
from savannah.utils.device import get_device
from savannah.utils.eval_and_log import evaluate_and_log
from savannah.utils.log import setup_logging
from savannah.utils.logger import ExperimentLogger

pytest.importorskip("franka_sim")

setup_logging(level="WARNING")

ACTION_HORIZON = 4

# Cap episode length so the smoke test stays fast -- franka_sim episodes run
# for hundreds of steps. We only care that the loop doesn't crash.
MAX_EPISODE_STEPS = 12

SINGLE = (
    "hammer_nails",
    "suhrudhsarathy/franka_sim_hammer_nails",
    ["front", "wrist", "target_mask"],
    None,
)
# Recorded with num_nails=(2, 6); the only export with delta_ee_pose labels.
LONG = (
    "hammer_nails_long",
    "suhrudhsarathy/franka_sim_hammer_nails_long_2-6",
    ["front", "wrist"],
    {"num_nails": (2, 6)},
)

CASES = [
    pytest.param(*SINGLE, ACTION_KEY, id="hammer_nails_mask-ee_pose"),
    pytest.param(*SINGLE, JOINT_ACTION_KEY, id="hammer_nails_mask-joint_pos"),
    pytest.param(*LONG, ACTION_KEY, id="hammer_nails_long-ee_pose"),
    pytest.param(*LONG, JOINT_ACTION_KEY, id="hammer_nails_long-joint_pos"),
    pytest.param(*LONG, DELTA_ACTION_KEY, id="hammer_nails_long-delta_ee_pose"),
]


@pytest.mark.parametrize(
    ("env_name", "repo_id", "cameras", "task_kwargs", "action_key"), CASES
)
def test_sim_eval_loop_does_not_crash(
    env_name, repo_id, cameras, task_kwargs, action_key
):
    device = get_device()
    action_dim = ACTION_MODES[action_key].action_dim

    config = DataSetConfig(
        repo_id=repo_id,  # metadata only
        env_name=env_name,
        fps=20,
        cameras=cameras,
        action_key=action_key,
        obs_horizon=1,  # build_tiny_policy is single-frame
        action_horizon=ACTION_HORIZON,
        image_size=64,
    )
    task = FrankaSimTask(
        config=config,
        device=device,
        action_dim=action_dim,
        task_kwargs=task_kwargs,
    )

    base_env = task.get_env(render_mode="rgb_array")
    franka_env = base_env.unwrapped.env  # franka_sim.env.FrankaEnv
    assert franka_env.action_dim == action_dim
    if task_kwargs:
        assert franka_env.task.nail_range == task_kwargs["num_nails"]
    task._env = gym.wrappers.TimeLimit(base_env, max_episode_steps=MAX_EPISODE_STEPS)

    policy = build_tiny_policy(
        state_dim=STATE_DIM,
        action_dim=action_dim,
        action_horizon=ACTION_HORIZON,
        num_cameras=len(cameras),
        device=device,
    )
    logger = ExperimentLogger(project_name="test", config={}, enable_logging=False)

    success_rate, mean_reward = evaluate_and_log(
        policy=policy,
        task=task,
        logger=logger,
        step=0,
        num_episodes=2,  # with a nail range: two different counts
        execute_steps=4,
    )

    assert 0.0 <= success_rate <= 1.0
    assert mean_reward == mean_reward  # not NaN

    task.get_env().close()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
