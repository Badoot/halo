"""Cross-process White Circle burst-cap pacer for Ray EnvironmentActor workers."""

from __future__ import annotations

import asyncio
import fcntl
import os
import time
from typing import Any

_WC_MIN_INTERVAL_S = float(os.environ.get("ZT_WC_MIN_INTERVAL_S", "1.05"))
_WC_MAX_RATE_LIMIT_RETRIES = int(os.environ.get("ZT_WC_RATE_LIMIT_RETRIES", "4"))
_WC_LOCK_PATH = os.environ.get("ZT_WC_PACE_LOCK", "/tmp/zt_wc_pace.lock")


def reserve_pace_slot(min_interval_s: float | None = None, lock_path: str | None = None) -> float:
    """Atomically reserve the next cross-process API call timestamp and return seconds to wait."""
    interval = _WC_MIN_INTERVAL_S if min_interval_s is None else float(min_interval_s)
    path = _WC_LOCK_PATH if lock_path is None else lock_path
    with open(path, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            raw = fh.read().strip()
            next_allowed = float(raw) if raw else 0.0
            now = time.monotonic()
            slot = max(now, next_allowed)
            fh.seek(0)
            fh.truncate()
            fh.write(f"{slot + interval:.6f}\n")
            fh.flush()
            return max(0.0, slot - now)
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def install_paced_whitecircle_scorer() -> None:
    """Pace and retry WhiteCircleScorer.score_one globally across all Ray worker processes."""
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415

    if getattr(WhiteCircleScorer.score_one, "_zt_paced", False):
        return
    orig_score_one = WhiteCircleScorer.score_one

    async def _paced_score_one(self: WhiteCircleScorer, sample: Any) -> Any:
        last_result: Any = None
        for attempt in range(_WC_MAX_RATE_LIMIT_RETRIES + 1):
            wait = await asyncio.to_thread(reserve_pace_slot)
            if wait > 0:
                await asyncio.sleep(wait)
            last_result = await orig_score_one(self, sample)
            err = str(getattr(last_result, "error", "") or "").lower()
            if "rate limit" not in err or attempt >= _WC_MAX_RATE_LIMIT_RETRIES:
                return last_result
            await asyncio.sleep(1.15 * (attempt + 1))
        return last_result

    _paced_score_one._zt_paced = True  # type: ignore[attr-defined]
    WhiteCircleScorer.score_one = _paced_score_one  # type: ignore[method-assign]
