#!/usr/bin/env python3
"""Token-free reproducible evaluation runner for zero_trust_tools via Halo's eval_env pipeline."""

from projects.zero_trust_agent.environment import register_zero_trust_environment
from scripts.environments.inference.eval_env import main as run_eval_env

register_zero_trust_environment()


if __name__ == "__main__":
    run_eval_env()
