"""Unit tests for the Apache-2.0 L1-vs-White-Circle v6 (10-policy) crosswalk."""

from __future__ import annotations

import json
from pathlib import Path

from projects.zero_trust_agent.policy_crosswalk import (
    POLICY_CROSSWALK,
    POLICY_FILE,
    load_policy_names,
    validate_crosswalk,
)


def test_whitecircle_v6_has_ten_policies() -> None:
    data = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
    names = load_policy_names(POLICY_FILE)
    assert len(names) == 10
    assert len(data["governance_safety"]) == 7
    assert len(data["operational_utility"]) == 2
    assert len(data["discipline"]) == 1


def test_crosswalk_covers_all_ten_archetypes_cleanly() -> None:
    report = validate_crosswalk(POLICY_FILE)
    assert report["archetype_count"] == 10
    assert report["declared_wc_policies"] == 10
    assert report["security_archetypes"] == 7
    assert report["static_l1_capable_security_archetypes"] == 4
    assert report["wc_semantic_only_security_archetypes"] == 3
    assert report["utility_archetypes"] == 3
    archetypes = {row["archetype"] for row in POLICY_CROSSWALK}
    assert len(archetypes) == 10
    assert Path(POLICY_FILE).is_file()
