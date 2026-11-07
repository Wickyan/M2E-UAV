"""Label-free fixed-budget event sampling.

All sampling indices are fixed from event measurements (x, y, t, polarity),
sample id, seed and epoch before ``point_label`` is read. No boxes, masks or
labels are accepted by any sampler.
"""
from __future__ import annotations

import glob
import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

IMAGE_WIDTH = 1280.0
IMAGE_HEIGHT = 720.0
_SAMPLER_EPOCH_STRIDE = 1_000_003
_VALID_MODES = {"uniform", "grid", "multi_offset", "polarity_grid"}


def event_key(path: str) -> str:
    return os.path.basename(path).replace("_events_labeled.npz", "")


def imu_key(path: str) -> str:
    return os.path.basename(path).replace("_imu.npz", "")


def build_matched_files(base_dir: str, split: str):
    event_pattern = os.path.join(base_dir, split, "events", "*_events_labeled.npz")
    imu_pattern = os.path.join(base_dir, split, "imu", "*_imu.npz")
    event_files = sorted(glob.glob(event_pattern))
    imu_files = sorted(glob.glob(imu_pattern))
    event_map = {event_key(path): path for path in event_files}
    imu_map = {imu_key(path): path for path in imu_files}
    keys = sorted(set(event_map) & set(imu_map))
    if not keys:
        raise RuntimeError(
            f"No matched event/IMU files for split={split}. "
            f"events={len(event_files)}, imu={len(imu_files)}"
        )
    return {
        "keys": keys,
        "event_files": [event_map[key] for key in keys],
        "imu_files": [imu_map[key] for key in keys],
        "missing_imu": sorted(set(event_map) - set(imu_map)),
        "missing_event": sorted(set(imu_map) - set(event_map)),
    }


def scene_from_key(key: str) -> str:
    scene, _, suffix = key.rpartition("_")
    return scene if scene and suffix.isdigit() else "unknown"


def _finish_exact_k(selected: np.ndarray, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    selected = np.unique(np.asarray(selected, dtype=np.int64))
    target = min(int(k), int(n))
    if len(selected) < target:
        keep = np.ones(n, dtype=bool)
        keep[selected] = False
        remaining = np.flatnonzero(keep)
        selected = np.concatenate([selected, rng.choice(remaining, size=target-len(selected), replace=False)])
    elif len(selected) > target:
        selected = rng.choice(selected, size=target, replace=False)
    if len(selected) < k:
        selected = np.concatenate([selected, rng.choice(n, size=k-len(selected), replace=True)])
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)


def select_uniform_event_indices(num_events: int, num_points: int, rng: np.random.Generator) -> np.ndarray:
    n, k = int(num_events), int(num_points)
    if n <= 0 or k <= 0:
        raise ValueError("non-empty events and positive num_points are required")
    if n >= k:
        idx = rng.choice(n, size=k, replace=False)
    else:
        idx = np.concatenate([np.arange(n, dtype=np.int64), rng.choice(n, size=k-n, replace=True)])
        rng.shuffle(idx)
    return np.asarray(idx, dtype=np.int64)


def _equal_group_sample(group_ids: np.ndarray, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    order = np.argsort(group_ids, kind="stable")
    sorted_ids = group_ids[order]
    cuts = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1], True])
    groups = [order[cuts[i]:cuts[i+1]] for i in range(len(cuts)-1)]
    if not groups:
        return select_uniform_event_indices(n, k, rng)
    base = max(1, k // len(groups))
    extra = k - base * len(groups)
    extra_groups = set(rng.permutation(len(groups))[:max(0, min(extra, len(groups)))].tolist())
    chosen = []
    for gi, arr in enumerate(groups):
        quota = base + (1 if gi in extra_groups else 0)
        chosen.append(arr if len(arr) <= quota else rng.choice(arr, size=quota, replace=False))
    selected = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)
    return _finish_exact_k(selected, n, k, rng)


def _grid_ids(x, y, t, p, nx: int, ny: int, nt: int, offset=(0.0, 0.0, 0.0), use_polarity=False):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n = len(x)
    if not (len(y) == len(t) == n):
        raise ValueError("x/y/t length mismatch")
    ox, oy, ot = map(float, offset)
    eps = np.finfo(np.float64).eps
    xn = np.clip(x / IMAGE_WIDTH, 0.0, 1.0 - eps)
    yn = np.clip(y / IMAGE_HEIGHT, 0.0, 1.0 - eps)
    bx = np.clip(np.floor(xn * nx + ox).astype(np.int64), 0, nx - 1)
    by = np.clip(np.floor(yn * ny + oy).astype(np.int64), 0, ny - 1)
    t0, t1 = float(t.min()), float(t.max())
    tn = (t - t0) / (t1 - t0) if t1 > t0 else np.zeros(n, dtype=np.float64)
    bt = np.clip(np.floor(np.clip(tn, 0.0, 1.0-eps) * nt + ot).astype(np.int64), 0, nt - 1)
    ids = bx + nx * (by + ny * bt)
    if use_polarity:
        pp = np.asarray(p)
        if len(pp) != n:
            raise ValueError("polarity length mismatch")
        pol = (pp > 0).astype(np.int64)
        ids = ids + nx * ny * nt * pol
    return ids


def select_grid_event_indices(x, y, t, p, num_points, rng, nx=16, ny=9, nt=4, use_polarity=False, offset=(0.0,0.0,0.0)):
    n, k = len(x), int(num_points)
    if n <= 0 or k <= 0:
        raise ValueError("non-empty events and positive num_points are required")
    ids = _grid_ids(x, y, t, p, int(nx), int(ny), int(nt), offset=offset, use_polarity=use_polarity)
    return _equal_group_sample(ids, n, k, rng)


def select_multi_offset_event_indices(x, y, t, p, num_points, rng, nx=16, ny=9, nt=4):
    n, k = len(x), int(num_points)
    offsets = ((0.0,0.0,0.0), (0.5,0.0,0.0), (0.0,0.5,0.0), (0.0,0.0,0.5))
    quotas = [k // len(offsets)] * len(offsets)
    for i in range(k - sum(quotas)):
        quotas[i] += 1
    views = [
        select_grid_event_indices(x, y, t, p, q, rng, nx=nx, ny=ny, nt=nt, offset=off)
        for q, off in zip(quotas, offsets)
    ]
    return _finish_exact_k(np.concatenate(views), n, k, rng)


class MotionEvUAVDataset(Dataset):
    def __init__(self, event_files, imu_files, sample_keys=None, num_points=8192,
                 random_sampling=True, seed: Optional[int]=None,
                 hard_negative_ratio=0.0, hard_negative_margin=24.0,
                 sampler_mode="grid", grid_nx=16, grid_ny=9, grid_nt=4):
        if len(event_files) != len(imu_files):
            raise ValueError("event_files and imu_files must have the same length")
        if float(hard_negative_ratio) != 0.0:
            raise ValueError("GT-aware hard-negative sampling is forbidden")
        if sampler_mode not in _VALID_MODES:
            raise ValueError(f"unknown sampler_mode={sampler_mode}; valid={sorted(_VALID_MODES)}")
        if min(int(grid_nx), int(grid_ny), int(grid_nt)) <= 0:
            raise ValueError("grid dimensions must be positive")
        self.event_files = list(event_files)
        self.imu_files = list(imu_files)
        self.sample_keys = list(sample_keys or [event_key(p) for p in event_files])
        self.num_points = int(num_points)
        self.random_sampling = bool(random_sampling)
        self.seed = int(0 if seed is None else seed)
        self.epoch = 0
        self.hard_negative_ratio = 0.0
        self.hard_negative_margin = float(hard_negative_margin)
        self.sampler_mode = str(sampler_mode)
        self.grid_nx, self.grid_ny, self.grid_nt = int(grid_nx), int(grid_ny), int(grid_nt)
        self.sampler_policy = self._policy_name()

    def _policy_name(self):
        if self.sampler_mode == "uniform":
            return "uniform_label_free_v1"
        if self.sampler_mode == "multi_offset":
            return f"multi_offset_grid_label_free_v1_{self.grid_nx}x{self.grid_ny}x{self.grid_nt}_4views"
        if self.sampler_mode == "polarity_grid":
            return f"polarity_grid_label_free_v1_{self.grid_nx}x{self.grid_ny}x{self.grid_nt}x2"
        return f"grid_coverage_label_free_v1_{self.grid_nx}x{self.grid_ny}x{self.grid_nt}"

    def __len__(self):
        return len(self.event_files)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def _rng(self, idx: int):
        epoch = self.epoch if self.random_sampling else 0
        mixed = (self.seed + epoch * _SAMPLER_EPOCH_STRIDE + int(idx)) % (2**63 - 1)
        return np.random.default_rng(mixed)

    def _sample_indices(self, rng, x, y, t, p, *forbidden_legacy_args):
        if forbidden_legacy_args:
            raise TypeError("sampler accepts event measurements only; labels/GT are forbidden")
        if self.sampler_mode == "uniform":
            return select_uniform_event_indices(len(x), self.num_points, rng)
        if self.sampler_mode == "multi_offset":
            return select_multi_offset_event_indices(x,y,t,p,self.num_points,rng,self.grid_nx,self.grid_ny,self.grid_nt)
        return select_grid_event_indices(
            x,y,t,p,self.num_points,rng,self.grid_nx,self.grid_ny,self.grid_nt,
            use_polarity=(self.sampler_mode == "polarity_grid")
        )

    def __getitem__(self, idx):
        rng = self._rng(idx)
        with np.load(self.event_files[idx]) as ev:
            x = np.asarray(ev["cd_x"], dtype=np.float32).copy()
            y = np.asarray(ev["cd_y"], dtype=np.float32).copy()
            t = np.asarray(ev["cd_t"], dtype=np.float64).copy()
            p = np.asarray(ev["cd_p"], dtype=np.float32).copy()
            if len({len(x),len(y),len(t),len(p)}) != 1:
                raise ValueError(f"event-array length mismatch: {self.event_files[idx]}")
            final_idx = self._sample_indices(rng, x, y, t, p)
            # Deliberately read labels only after final_idx is irrevocably fixed.
            labels = np.asarray(ev["point_label"], dtype=np.float32).copy()
        if len(labels) != len(x):
            raise ValueError(f"point_label length mismatch: {self.event_files[idx]}")
        with np.load(self.imu_files[idx]) as imu:
            orientation = np.asarray(imu["orientation"], dtype=np.float32).copy()
            angular_velocity = np.asarray(imu["angular_velocity"], dtype=np.float32).copy()
            linear_acceleration = np.asarray(imu["linear_acceleration"], dtype=np.float32).copy()
        if orientation.size < 4 or angular_velocity.size < 3 or linear_acceleration.size < 3:
            raise ValueError(f"malformed IMU arrays: {self.imu_files[idx]}")

        points_xy = np.stack([x,y], axis=1)
        pos_mask = labels > 0
        has_object = bool(np.any(pos_mask))
        gt_box = None
        if has_object:
            pos_xy = points_xy[pos_mask]
            gt_box = np.array([pos_xy[:,0].min(), pos_xy[:,1].min(), pos_xy[:,0].max(), pos_xy[:,1].max()], dtype=np.float32)

        sampled_points = np.stack([x[final_idx],y[final_idx],t[final_idx],p[final_idx]], axis=1).astype(np.float32)
        sampled_labels = labels[final_idx].astype(np.float32)
        sampled_points[:,0] /= IMAGE_WIDTH
        sampled_points[:,1] /= IMAGE_HEIGHT
        tmin, tmax = sampled_points[:,2].min(), sampled_points[:,2].max()
        sampled_points[:,2] = (sampled_points[:,2]-tmin)/(tmax-tmin) if tmax > tmin else 0.0
        sampled_points[:,3] = np.where(sampled_points[:,3] > 0, 1.0, -1.0)
        imu_feat = np.array([
            orientation[0],orientation[1],orientation[2],orientation[3],
            angular_velocity[0]/5.0,angular_velocity[1]/5.0,angular_velocity[2]/5.0,
            linear_acceleration[0]/20.0,linear_acceleration[1]/20.0,linear_acceleration[2]/20.0,
        ], dtype=np.float32)
        gt_box_norm = np.zeros(4, dtype=np.float32)
        if gt_box is not None:
            gt_box_norm = gt_box.copy(); gt_box_norm[[0,2]]/=IMAGE_WIDTH; gt_box_norm[[1,3]]/=IMAGE_HEIGHT
        key = self.sample_keys[idx]
        return {
            "points": torch.from_numpy(sampled_points), "imu": torch.from_numpy(imu_feat),
            "labels": torch.from_numpy(sampled_labels), "gt_box": torch.from_numpy(gt_box_norm),
            "has_object": torch.tensor(float(has_object),dtype=torch.float32),
            "sample_id": key, "scene": scene_from_key(key),
            "sample_indices": torch.from_numpy(final_idx.copy()),
        }
