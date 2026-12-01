#!/usr/bin/env python3
"""Launch Halo Async Environmental GRPO with the registered zero_trust_tools environment."""

from halo.entrypoints.script import with_distributed_teardown
from projects.zero_trust_agent.environment import register_zero_trust_environment
from scripts.training.grpo.environmental import main as run_environmental_grpo

register_zero_trust_environment()


if __name__ == "__main__":
    with_distributed_teardown(run_environmental_grpo)()
