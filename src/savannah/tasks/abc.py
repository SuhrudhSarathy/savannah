"""Task for reading ABC's put-bottles-in-bin dataset (https://abc.bot).

ABC episodes (produced by `export_mcap.py` / `prepare.py` in the abc repo)
live in a flat per-episode layout, not a LeRobot dataset:

    <root>/episode_<uuid>/
        states_actions.bin              # (T, 28) float64: 14 states + 14 actions
        combined_camera-images-rgb.mp4  # cameras stacked vertically, 30 fps
        episode_metadata.json           # {"cameras": [...], "task_name": ..., "instruction": ...}

`norm_stats.json` (z-score mean/std for state and actions) is expected one
level above `root`, e.g. `<root>/../norm_stats.json` — this is where abc's
`prepare.py` places it relative to `train_real/`, `val_real/`, etc.

Because this isn't a LeRobot dataset, ABCPutBottlesTask reads episodes
directly (mirroring abc's own `abc_minimal/train_loop.py`) instead of going
through LerobotDatasetWrapper.

Eval runs against `abc_sim` (bundled with the `abc-minimal` package, see
https://github.com/amazon-far/abc), the sim package abc's own training loop
uses. `abc_sim.make_env(task=...)` builds a `MuJoCoYAMEnv` directly -- there
is no gym registry entry to `gym.make()` into. Its observations/actions use
abc's 14-dim policy-space layout (6 arm joints + 1 gripper, per arm), which
matches `states_actions.bin` exactly, so training and eval share the same
normalization stats (`norm_stats.json`, z-scored mean/std).
"""

import json
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from savannah.utils.device import configure_mujoco_gl

configure_mujoco_gl()

import abc_sim
import gymnasium as gym
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import v2

from savannah.data.dataset import LerobotDatasetWrapper
from savannah.tasks import BaseRobotTask
from savannah.utils.observation import ObservationKey

STATE_DIM = 14
ACTION_DIM = 14
ROW_DIM = STATE_DIM + ACTION_DIM

# Sim task resolved by abc_sim for this task's episodes (`config.env_name`
# overrides it) -- see abc_sim.task_specs.SimTaskSpec for the "put_bottles"
# env_task's evaluator ("put_bottles_in_bin") and canonical prompt.
DEFAULT_SIM_TASK = "put_bottles"

# Per-joint radian limits for one YAM arm (joint1..6), from
# abc_sim/models/assets/i2rt_yam/yam.xml. MuJoCoYAMEnv's 14D policy-space
# layout is [left_j1..6, left_grip, right_j1..6, right_grip] (see
# MuJoCoYAMEnv's docstring / _build_index_maps) with joints in real radians
# and the gripper scaled to [0, 1] (_GRIPPER_CTRL_MAX) -- unlike the other
# tasks in this package, this action space is not normalized to [-1, 1], so
# postprocess_action clips against these physical limits instead.
_YAM_JOINT_RANGES = (
    (-2.61799, 3.05433),
    (0.0, 3.66519),
    (0.0, 3.66519),
    (-1.5708, 1.5708),
    (-1.5708, 1.5708),
    (-2.0944, 2.0944),
)
_YAM_GRIPPER_RANGE = (0.0, 1.0)
_YAM_ARM_LOW = [lo for lo, _ in _YAM_JOINT_RANGES] + [_YAM_GRIPPER_RANGE[0]]
_YAM_ARM_HIGH = [hi for _, hi in _YAM_JOINT_RANGES] + [_YAM_GRIPPER_RANGE[1]]
ACTION_LOW = np.array(_YAM_ARM_LOW * 2, dtype=np.float32)
ACTION_HIGH = np.array(_YAM_ARM_HIGH * 2, dtype=np.float32)


def _task_name_to_prompt(task_name: str) -> str:
    """Falls back to abc's own `task_name_to_prompt` convention (underscores
    -> spaces) when an episode's metadata has no `instruction` field."""
    return " ".join(task_name.replace("-", " ").replace("_", " ").split())


def _load_norm_stats(root: Path) -> Dict[str, Dict[str, np.ndarray]]:
    raw = json.loads((root.parent / "norm_stats.json").read_text())
    stats = raw.get("norm_stats", raw)
    if "state" not in stats and "actions" not in stats:
        key = "xdof" if "xdof" in stats else next(iter(stats))
        stats = stats[key]
    return {
        split: {k: np.asarray(v, dtype=np.float32) for k, v in stats[split].items()}
        for split in ("state", "actions")
    }


def _normalize(x: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    return (x - stats["mean"]) / (stats["std"] + 1e-6)


def _unnormalize(x: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    return x * (stats["std"] + 1e-6) + stats["mean"]


def _normalize_tensor(x: torch.Tensor, stats: Dict[str, np.ndarray]) -> torch.Tensor:
    mean = torch.as_tensor(stats["mean"], device=x.device, dtype=x.dtype)
    std = torch.as_tensor(stats["std"], device=x.device, dtype=x.dtype)
    return (x - mean) / (std + 1e-6)


def _load_lerobot_meta(repo_id: str):
    """Loads a hub LeRobotDataset's metadata only (no video/parquet download).

    Used as the "lerobot" counterpart of `_load_norm_stats`/`_scan_episodes`:
    a converted dataset (see `scripts/data/convert_abc_to_lerobot.py`) stores
    raw, unnormalized state/action values plus its own auto-computed
    `meta/stats.json`, so norm stats and the language prompt are read from
    there instead of abc's `norm_stats.json` sidecar / episode metadata.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    return LeRobotDatasetMetadata(repo_id)


def _lerobot_norm_stats(repo_id: str) -> Dict[str, Dict[str, np.ndarray]]:
    stats = _load_lerobot_meta(repo_id).stats
    return {
        "state": {
            "mean": np.asarray(stats["observation.state"]["mean"], dtype=np.float32),
            "std": np.asarray(stats["observation.state"]["std"], dtype=np.float32),
        },
        "actions": {
            "mean": np.asarray(stats["action"]["mean"], dtype=np.float32),
            "std": np.asarray(stats["action"]["std"], dtype=np.float32),
        },
    }


def _lerobot_prompt(repo_id: str) -> str:
    return str(_load_lerobot_meta(repo_id).tasks.index[0])


def _scan_episodes(
    root: Path, chunk_length: int
) -> List[Tuple[Path, int, int, Tuple[str, ...], str]]:
    """Returns (episode_dir, length, usable_starts, source_cameras, prompt).

    `prompt` is each episode's natural-language instruction: metadata's own
    `instruction` field if present, else `task_name` prettified the same way
    abc's `task_name_to_prompt` does. Training (`ABCEpisodeDataset`) and eval
    (`ABCPutBottlesTask._get_prompt`) both read it from here, so they always
    agree on what language the policy was conditioned on.
    """
    episodes = []
    for ep_dir in sorted(root.iterdir()):
        bin_path = ep_dir / "states_actions.bin"
        if not bin_path.exists():
            continue
        length = bin_path.stat().st_size // (ROW_DIM * 8)
        usable = length - (chunk_length - 1)
        if usable <= 0:
            continue
        meta = {}
        meta_path = ep_dir / "episode_metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
        cameras = tuple(meta.get("cameras") or ())
        prompt = meta.get("instruction") or _task_name_to_prompt(
            meta.get("task_name", "")
        )
        episodes.append((ep_dir, length, usable, cameras, prompt))
    if not episodes:
        raise ValueError(f"no ABC episodes found under {root}")
    return episodes


def _read_state_action_rows(ep_dir: Path, start: int, end: int) -> np.ndarray:
    row_bytes = ROW_DIM * 8
    with open(ep_dir / "states_actions.bin", "rb") as f:
        f.seek(start * row_bytes)
        raw = f.read((end - start) * row_bytes)
    return np.frombuffer(raw, dtype=np.float64).reshape(-1, ROW_DIM)


def _open_decoder(ep_dir: Path, episode_length: int):
    """Opens a torchcodec VideoDecoder for an episode's combined mp4.

    Uses a synthesized CFR frame map (pts = 512*k, 1/15360 timebase) instead
    of per-file probing, matching abc's `train_loop.decode_frame`.
    """
    from torchcodec.decoders import VideoDecoder

    frames = [
        {"pts": 512 * i, "duration": 512, "key_frame": 1 if i % 30 == 0 else 0}
        for i in range(episode_length)
    ]
    mapping = json.dumps({"frames": frames})
    return VideoDecoder(
        str(ep_dir / "combined_camera-images-rgb.mp4"), custom_frame_mappings=mapping
    )


def _split_cameras(
    frame: torch.Tensor, source_cameras: Tuple[str, ...], cameras: List[str]
) -> Dict[str, torch.Tensor]:
    n_cams = len(source_cameras)
    h = frame.shape[1] // n_cams
    stacked = {
        name: frame[:, i * h : (i + 1) * h, :].float() / 255.0
        for i, name in enumerate(source_cameras)
    }
    return {cam: stacked[cam] for cam in cameras}


class ABCEpisodeDataset(Dataset):
    """Map-style dataset over all usable (episode, frame) pairs in `root`.

    Mirrors abc's own `EpisodeDataset` but returns LeRobot-style keys
    ("observation.state", "action", "observation.images.<cam>") so
    `ABCPutBottlesTask.format_batch` stays consistent with the other tasks
    in this package.
    """

    # Max number of open per-episode video decoders to keep alive at once
    # (per worker process). Episodes' mp4s have very sparse keyframes, so a
    # decoder that gets reused for its next (nearby/ascending) frame decodes
    # ~25-40x faster than one constructed fresh each call -- see
    # `_cached_decoder`. Bounded so memory/file-handle usage doesn't grow
    # unbounded on datasets with many episodes.
    _DECODER_CACHE_SIZE = 8

    # Raw decoded-frame cache (per worker), keyed by (episode_dir, frame
    # idx). Consecutive samples' obs-horizon windows overlap by
    # obs_horizon - 1 frames (item k wants frame k, item k+1 wants frames
    # k, k+1, ...), and re-requesting a frame the decoder already passed
    # counts as a backward seek -- exactly as expensive as a random one.
    # Caching recently decoded frames means each new sample only ever
    # decodes the one genuinely new frame, keeping the decoder moving
    # strictly forward.
    _FRAME_CACHE_SIZE = 64

    def __init__(
        self,
        root: str,
        cameras: List[str],
        obs_horizon: int,
        action_horizon: int,
        max_episodes: Optional[int] = None,
        image_size: Optional[int] = None,
    ):
        self.root = Path(root)
        self.cameras = list(cameras)
        self.obs_horizon = obs_horizon
        self.action_horizon = action_horizon
        # Episode mp4s decode at whatever resolution they were recorded at
        # (one camera's share of the combined frame's height), not
        # necessarily square or matching the vision backbone's expected
        # input -- resize the same way LerobotDatasetWrapper does for the
        # "lerobot" data_source, so both paths feed the model identically
        # sized images.
        self._resize = (
            v2.Resize((image_size, image_size), antialias=True)
            if image_size is not None
            else None
        )
        self.episodes = _scan_episodes(self.root, action_horizon)
        if max_episodes is not None:
            self.episodes = self.episodes[:max_episodes]
        self.norm_stats = _load_norm_stats(self.root)
        self.cum = np.cumsum([usable for _, _, usable, _, _ in self.episodes])
        # Populated lazily per worker process; not shared across workers.
        self._decoder_cache: "OrderedDict[Path, Any]" = OrderedDict()
        self._frame_cache: "OrderedDict[Tuple[Path, int], torch.Tensor]" = OrderedDict()

    def __len__(self) -> int:
        return int(self.cum[-1])

    def _cached_decoder(self, ep_dir: Path, episode_length: int):
        decoder = self._decoder_cache.get(ep_dir)
        if decoder is None:
            if len(self._decoder_cache) >= self._DECODER_CACHE_SIZE:
                self._decoder_cache.popitem(last=False)
            decoder = _open_decoder(ep_dir, episode_length)
            self._decoder_cache[ep_dir] = decoder
        else:
            self._decoder_cache.move_to_end(ep_dir)
        return decoder

    def _get_frame(self, ep_dir: Path, idx: int, episode_length: int) -> torch.Tensor:
        key = (ep_dir, idx)
        frame = self._frame_cache.get(key)
        if frame is None:
            decoder = self._cached_decoder(ep_dir, episode_length)
            frame = decoder[idx]  # (C, n_cams * H, W) uint8
            if len(self._frame_cache) >= self._FRAME_CACHE_SIZE:
                self._frame_cache.popitem(last=False)
            self._frame_cache[key] = frame
        else:
            self._frame_cache.move_to_end(key)
        return frame

    def __getitem__(self, global_idx: int) -> dict:
        ep_idx = int(np.searchsorted(self.cum, global_idx, side="right"))
        offset = int(self.cum[ep_idx - 1]) if ep_idx > 0 else 0
        k = global_idx - offset
        ep_dir, length, _, source_cameras, prompt = self.episodes[ep_idx]

        # Observation window of obs_horizon frames ending at k, oldest first.
        # Left-pad by repeating frame 0 when k is near the episode start --
        # same convention as preprocess_observation_history at eval time.
        obs_indices = [
            max(0, k - self.obs_horizon + 1 + i) for i in range(self.obs_horizon)
        ]
        start = obs_indices[0]

        # Single contiguous read covering both the obs-horizon state window
        # and the action chunk (one file open instead of one per frame).
        rows = _read_state_action_rows(ep_dir, start, k + self.action_horizon)
        actions = _normalize(
            rows[k - start : k - start + self.action_horizon, STATE_DIM:],
            self.norm_stats["actions"],
        ).astype(np.float32)
        state_rows = np.stack([rows[idx - start, :STATE_DIM] for idx in obs_indices])
        state = _normalize(state_rows, self.norm_stats["state"]).astype(
            np.float32
        )  # (T, 14)

        frames = [
            _split_cameras(
                self._get_frame(ep_dir, idx, length), source_cameras, self.cameras
            )
            for idx in obs_indices
        ]

        item = {
            "observation.state": torch.from_numpy(state),  # (T, 14)
            "action": torch.from_numpy(actions),  # (action_horizon, 14)
            "task": prompt,
        }
        for cam in self.cameras:
            images = torch.stack([frame[cam] for frame in frames])  # (T, C, H, W)
            if self._resize is not None:
                images = self._resize(images)
            item[f"observation.images.{cam}"] = images
        return item


class _EpisodeChunkSampler(Sampler[int]):
    """Shuffles training samples in contiguous per-episode chunks instead of
    individually.

    ABC episode mp4s have very sparse keyframes (often ~2 for a whole
    ~700-frame episode), so torchcodec has to replay forward from the
    nearest keyframe on every random-access decode -- ~25-40x slower than
    the next frame on an already-open, already-positioned decoder (see
    `ABCEpisodeDataset._cached_decoder`). Fully random per-sample shuffling
    means every `__getitem__` call pays that seek cost. Shuffling
    `chunk_size`-frame chunks instead keeps consecutive samples within a
    chunk sequential (cheap to decode) while chunk order -- and so overall
    training order -- is still reshuffled every epoch.
    """

    def __init__(self, dataset: "ABCEpisodeDataset", chunk_size: int):
        self.dataset = dataset
        self.chunk_size = chunk_size

    def __iter__(self):
        chunks = []
        offset = 0
        for _, _, usable, _, _ in self.dataset.episodes:
            for start in range(0, usable, self.chunk_size):
                end = min(start + self.chunk_size, usable)
                chunks.append((offset + start, offset + end))
            offset += usable
        for ci in torch.randperm(len(chunks)).tolist():
            start, end = chunks[ci]
            yield from range(start, end)

    def __len__(self) -> int:
        return len(self.dataset)


class _CameraRenderEnv(gym.Wrapper):
    """Adds gym's `.render()` convention on top of `MuJoCoYAMEnv`.

    abc_sim's own rollout API (see abc_sim/example_api_rollout.py) reads
    camera images out of the observation dict (`obs["images"][cam]`) instead
    of a `render()` method, but `savannah.utils.evaluation.run_rollout` calls
    `env.render()` to capture eval video frames. Reuses each step/reset's
    already-rendered images instead of rendering an extra frame.
    """

    def __init__(self, env: gym.Env, camera: str):
        super().__init__(env)
        self._camera = camera
        self._last_obs: Optional[Dict[str, Any]] = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_obs = obs
        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        if self._last_obs is None:
            return None
        frame = self._last_obs["images"][self._camera]  # (3, H, W) uint8
        return frame.transpose(1, 2, 0)  # (H, W, 3)


class ABCPutBottlesTask(BaseRobotTask):
    """Reads ABC's put-bottles-in-bin data (real or sim split) for training.

    `config.data_source` selects which layout is read:

    - "native" (default): `config.root` must point at a split directory
      produced by abc's `prepare.py` / `export_hf_task.py`, e.g.
      `<ABC_CACHE>/train_real`. The matching validation split is assumed to
      sit alongside it with the first `train` replaced by `val`
      (`train_real` -> `val_real`, `train_sim` -> `val_sim`), matching abc's
      cache layout. `config.root` is also used at eval time to locate
      `norm_stats.json` (one level up) and to derive the language prompt
      from the training episodes' own metadata.
    - "lerobot": `config.repo_id` must point at a LeRobot dataset pushed to
      the HF Hub by `scripts/data/convert_abc_to_lerobot.py` (e.g.
      "suhrudhsarathy/abc-put-bottle"), which stores raw (unnormalized)
      state/action values. Norm stats and the language prompt are instead
      read from that dataset's own auto-computed `meta/stats.json` and
      `meta/tasks`.

    Either way, state/action normalization and language conditioning are
    identical between training and rollout.
    """

    action_space = "joint_position"

    def __init__(self, config, device: torch.device):
        super().__init__(config, device)
        self._norm_stats: Optional[Dict[str, Dict[str, np.ndarray]]] = None
        self._prompt: Optional[str] = None

    def action_limits(self) -> Tuple[List[float], List[float]]:
        return ACTION_LOW.tolist(), ACTION_HIGH.tolist()

    def normalization_stats(self) -> Dict[str, Any]:
        return {
            split: {
                "type": "z_score",
                "mean": stats["mean"].tolist(),
                "std": stats["std"].tolist(),
            }
            for split, stats in self._get_norm_stats().items()
        }

    def _get_norm_stats(self) -> Dict[str, Dict[str, np.ndarray]]:
        if self._norm_stats is None:
            if self.config.data_source == "lerobot":
                if not self.config.repo_id:
                    raise ValueError(
                        "ABCPutBottlesTask with data_source='lerobot' requires "
                        "config.repo_id to be set"
                    )
                self._norm_stats = _lerobot_norm_stats(self.config.repo_id)
            else:
                if not self.config.root:
                    raise ValueError(
                        "ABCPutBottlesTask requires config.root to be set (used to "
                        "locate norm_stats.json for state/action normalization)"
                    )
                self._norm_stats = _load_norm_stats(Path(self.config.root))
        return self._norm_stats

    def _get_prompt(self) -> str:
        """The language instruction used for eval-time conditioning.

        Read from the training data's own metadata (same field
        `ABCEpisodeDataset`/`LeRobotDataset` uses for `item["task"]`), so
        eval always matches whatever language the policy was actually
        trained on -- no separate hardcoded prompt to drift out of sync.
        """
        if self._prompt is None:
            if self.config.data_source == "lerobot":
                if not self.config.repo_id:
                    raise ValueError(
                        "ABCPutBottlesTask with data_source='lerobot' requires "
                        "config.repo_id to be set"
                    )
                self._prompt = _lerobot_prompt(self.config.repo_id)
            else:
                if not self.config.root:
                    raise ValueError(
                        "ABCPutBottlesTask requires config.root to be set (used to "
                        "derive the eval-time language prompt from training episodes)"
                    )
                episodes = _scan_episodes(
                    Path(self.config.root), self.config.action_horizon
                )
                self._prompt = episodes[0][-1]
        return self._prompt

    def get_train_loader(self) -> DataLoader:
        if self._train_loader is None:
            self._train_loader, self._val_loader = self._create_loaders()
        return self._train_loader

    def get_val_loader(self) -> DataLoader:
        if self._val_loader is None:
            self.get_train_loader()  # Forces creation of both
        return self._val_loader

    def _create_loaders(self) -> Tuple[DataLoader, DataLoader]:
        if self.config.data_source == "lerobot":
            if not self.config.repo_id:
                raise ValueError(
                    "ABCPutBottlesTask with data_source='lerobot' requires "
                    "config.repo_id to be set"
                )
            # Same delta_timestamps/camera-resize/language/train-val-split
            # machinery the other (non-ABC) tasks use for LeRobot datasets --
            # state/action come back raw, normalized in format_batch below.
            return LerobotDatasetWrapper.create_loaders(self.config, self.device)

        if not self.config.root:
            raise ValueError("ABCPutBottlesTask requires config.root to be set")

        train_root = Path(self.config.root)
        val_root = train_root.with_name(train_root.name.replace("train", "val", 1))

        train_dataset = ABCEpisodeDataset(
            str(train_root),
            self.config.cameras,
            self.config.obs_horizon,
            self.config.action_horizon,
            max_episodes=self.config.num_episodes,
            image_size=self.config.image_size,
        )
        val_dataset = ABCEpisodeDataset(
            str(val_root),
            self.config.cameras,
            self.config.obs_horizon,
            self.config.action_horizon,
            max_episodes=self.config.val_episodes,
            image_size=self.config.image_size,
        )

        loader_kwargs = {}
        if self.config.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 4

        # Chunk size trades off decode locality (bigger -> fewer, cheaper
        # seeks) against per-batch diversity (bigger -> each batch drawn
        # from fewer episodes/positions). 16 keeps a batch_size=32 batch
        # spanning ~2 chunks while still cutting seek frequency ~16x.
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            sampler=_EpisodeChunkSampler(train_dataset, chunk_size=16),
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
            **loader_kwargs,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
            **loader_kwargs,
        )
        return train_loader, val_loader

    def format_batch(
        self, batch: Dict[str, Any], step: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        state = batch["observation.state"].to(self.device)  # (B, obs_horizon, D)
        actions = batch["action"].to(self.device)  # (B, action_horizon, D)

        if self.config.data_source == "lerobot":
            # Unlike the native ABCEpisodeDataset (which normalizes in
            # __getitem__), a LeRobot hub dataset stores raw values -- see
            # `_get_norm_stats`.
            stats = self._get_norm_stats()
            state = _normalize_tensor(state, stats["state"])
            actions = _normalize_tensor(actions, stats["actions"])

        images = [
            batch[f"observation.images.{cam}"].to(
                self.device
            )  # (B, obs_horizon, C, H, W)
            for cam in self.config.cameras
        ]

        if step is not None:
            images = self._augmenter.augment_images(images, step)
            state = self._augmenter.augment_state(state, step)

        result = {
            ObservationKey.images: images,
            ObservationKey.state: state,
            ObservationKey.gt_actions: actions,
        }
        if self.config.use_language:
            result[ObservationKey.language] = batch["task"]
        return result

    def _make_env(self, render_mode: str) -> gym.Env:
        kwargs: Dict[str, Any] = {"render_cameras": True}
        if self.config.image_size is not None:
            kwargs["camera_height"] = self.config.image_size
            kwargs["camera_width"] = self.config.image_size
        env = abc_sim.make_env(
            task=self.config.env_name or DEFAULT_SIM_TASK,
            # Matches whatever language the policy was actually trained on --
            # see _get_prompt -- rather than the sim task's own default prompt.
            prompt=self._get_prompt(),
            **kwargs,
        )
        render_camera = self.config.cameras[0] if self.config.cameras else "top"
        return _CameraRenderEnv(env, render_camera)

    def _obs_to_tensors(self, obs_list: List[Dict[str, Any]]) -> dict:
        stats = self._get_norm_stats()
        states = np.stack(
            [_normalize(o["state"], stats["state"]) for o in obs_list]
        ).astype(np.float32)  # (T, 14)
        state_tensor = (
            torch.from_numpy(states).unsqueeze(0).to(self.device)
        )  # (1, T, 14)

        images = []
        for cam in self.config.cameras:
            imgs = np.stack([o["images"][cam] for o in obs_list])  # (T, C, H, W) uint8
            img_tensor = (
                torch.from_numpy(imgs)
                .float()
                .divide(255.0)
                .unsqueeze(0)
                .to(self.device)
            )  # (1, T, C, H, W)
            images.append(img_tensor)

        result = {ObservationKey.images: images, ObservationKey.state: state_tensor}
        if self.config.use_language:
            result[ObservationKey.language] = [self._get_prompt()]
        return result

    def preprocess_observation(self, obs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        return self._obs_to_tensors([obs])

    def preprocess_observation_history(self, obs_history: deque) -> dict:
        obs_horizon = self.config.obs_horizon
        obs_list = list(obs_history)

        if len(obs_list) < obs_horizon:
            pad = [obs_list[0]] * (obs_horizon - len(obs_list))
            obs_list = pad + obs_list

        return self._obs_to_tensors(obs_list)

    def postprocess_chunk(self, actions: torch.Tensor) -> None:
        # ActionChunkVisualizer expects 2D pixel coords (pusht-only); ABC's
        # actions are 14-dim joint/gripper values, so there's nothing to draw.
        return None

    def postprocess_action(self, action_tensor: torch.Tensor) -> np.ndarray:
        stats = self._get_norm_stats()
        action = action_tensor.detach().cpu().numpy().reshape(-1).astype(np.float32)
        action = _unnormalize(action, stats["actions"])
        return np.clip(action, ACTION_LOW, ACTION_HIGH).astype(np.float32)

    def is_success(self, info: Dict[str, Any]) -> bool:
        # MuJoCoYAMEnv.step's info carries "task_success" at the top level and
        # the full evaluator metrics nested under "task_eval" -- see
        # abc_sim.env.MuJoCoYAMEnv._task_step_info.
        return bool(info.get("task_success", False))

    def get_metrics(self, info: Dict[str, Any]) -> str:
        task_eval = info.get("task_eval") or {}
        return (
            f"bottles_in_bin: {task_eval.get('num_bottles_in_bin', 0)}"
            f"/{task_eval.get('num_active_bottles', 0)}"
        )
