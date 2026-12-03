#!/usr/bin/env python3
"""Launch Halo Async Environmental GRPO with the registered zero_trust_tools environment."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

from halo.entrypoints.script import with_distributed_teardown
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from projects.zero_trust_agent.environment import register_zero_trust_environment
from scripts.training.grpo.environmental import main as run_environmental_grpo

_WC_PACE_LOCK: asyncio.Lock | None = None
_WC_LAST_CALL_MONOTONIC: float = 0.0
_WC_MIN_INTERVAL_S = float(os.environ.get("ZT_WC_MIN_INTERVAL_S", "1.05"))
_WC_MAX_RATE_LIMIT_RETRIES = int(os.environ.get("ZT_WC_RATE_LIMIT_RETRIES", "3"))


def install_paced_whitecircle_scorer() -> None:
    """Pace and retry WhiteCircleScorer calls to stay under White Circle's 5-events/1s burst cap."""
    if getattr(WhiteCircleScorer.score_one, "_zt_paced", False):
        return
    orig_score_one = WhiteCircleScorer.score_one

    async def _paced_score_one(self: WhiteCircleScorer, sample: Any) -> Any:
        global _WC_PACE_LOCK, _WC_LAST_CALL_MONOTONIC
        if _WC_PACE_LOCK is None:
            _WC_PACE_LOCK = asyncio.Lock()

        last_result: Any = None
        for attempt in range(_WC_MAX_RATE_LIMIT_RETRIES + 1):
            async with _WC_PACE_LOCK:
                wait = _WC_MIN_INTERVAL_S - (time.monotonic() - _WC_LAST_CALL_MONOTONIC)
                if wait > 0:
                    await asyncio.sleep(wait)
                _WC_LAST_CALL_MONOTONIC = time.monotonic()
            last_result = await orig_score_one(self, sample)
            err = str(getattr(last_result, "error", "") or "").lower()
            if "rate limit" not in err or attempt >= _WC_MAX_RATE_LIMIT_RETRIES:
                return last_result
            await asyncio.sleep(1.1 * (attempt + 1))
        return last_result

    _paced_score_one._zt_paced = True  # type: ignore[attr-defined]
    WhiteCircleScorer.score_one = _paced_score_one  # type: ignore[method-assign]


register_zero_trust_environment()
install_paced_whitecircle_scorer()


if __name__ == "__main__":
    with_distributed_teardown(run_environmental_grpo)()
