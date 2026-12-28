"""torch DataLoader construction for FundusDataset (the only supported way to batch it for training).

    from src.data.loader import make_loader, to_device
    loader = make_loader(ds, batch_size=16, shuffle=True, seed=0, epoch=e, num_workers=4)
    for batch in loader:
        batch = to_device(batch, device)

Determinism contract:
- Augmentation randomness lives in FundusDataset (`default_rng([seed, epoch, index])`), so an
  item's augmentation depends only on (seed, epoch, index): not on worker count, worker
  assignment or batch order.
- Shuffle order comes from a `torch.Generator` seeded with `seed * 1_000_003 + epoch`, so the
  order is reproducible per (seed, epoch) and changes every epoch.
- Workers are not persistent: each `make_loader` call pickles the dataset *after*
  `set_epoch(epoch)`, so workers always see the current epoch. Persistent workers would keep
  a stale epoch and are refused.
- `worker_init_fn` seeds Python `random`, NumPy's legacy global RNG and torch in each worker
  from (seed, epoch, worker id), so any library randomness inside workers is reproducible.
  The project's own transforms do not use these global RNGs.
- No samples are dropped (`drop_last=False`); the final batch may be partial.
"""

from __future__ import annotations

import random
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.datasets import FundusDataset, collate_torch


def seed_worker(worker_id: int, seed: int, epoch: int) -> None:
    """Module-level (picklable under spawn/forkserver start methods) worker seeding."""
    s = (seed * 1_000_003 + epoch * 1_009 + worker_id) % (2 ** 32)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def make_loader(ds: FundusDataset, *, batch_size: int, shuffle: bool, seed: int, epoch: int = 0,
                num_workers: int = 0, pin_memory: bool = False, persistent_workers: bool = False,
                prefetch_factor: int | None = None) -> DataLoader:
    if persistent_workers:
        raise ValueError("persistent workers would keep a stale augmentation epoch; build a new loader per epoch")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    ds.set_epoch(epoch)
    generator = torch.Generator()
    generator.manual_seed(seed * 1_000_003 + epoch)
    kwargs = {}
    if num_workers > 0 and prefetch_factor is not None:
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=collate_torch, pin_memory=pin_memory, drop_last=False,
                      generator=generator, worker_init_fn=partial(seed_worker, seed=seed, epoch=epoch),
                      persistent_workers=False, **kwargs)


def to_device(batch: dict, device: torch.device | str, non_blocking: bool = True) -> dict:
    """Move every tensor (including nested mask dicts) to `device`; other fields are unchanged."""
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=non_blocking)
        elif isinstance(v, dict) and v and all(isinstance(x, torch.Tensor) for x in v.values()):
            out[k] = {kk: vv.to(device, non_blocking=non_blocking) for kk, vv in v.items()}
        else:
            out[k] = v
    return out
