"""Skill frontmatter, stage files, and host plugin manifest integrity."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
SKILLS = sorted((REPO / "skills").glob("*/SKILL.md"))
EXPECTED_STAGES = [
    "plan.md", "explore.md", "split.md", "represent.md",
    "design-model.md", "train.md", "infer.md", "analyze.md",
]
VERSIONED_MANIFESTS = [
    ".claude-plugin/plugin.json",
    ".codex-plugin/plugin.json",
    ".antigravity-plugin/plugin.json",
    ".cursor-plugin/plugin.json",
    "gemini-extension.json",
]


def test_single_top_level_skill():
    assert [p.parent.name for p in SKILLS] == ["agentomics"]


@pytest.mark.parametrize("skill_md", SKILLS, ids=lambda p: p.parent.name)
def test_frontmatter_parses(skill_md):
    text = skill_md.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    meta = yaml.safe_load(text.split("---\n", 2)[1])
    assert meta["name"] == skill_md.parent.name
    assert isinstance(meta["description"], str) and meta["description"]


def test_bundled_stage_files_exist():
    stages_dir = REPO / "skills" / "agentomics" / "stages"
    actual = sorted(p.name for p in stages_dir.glob("*.md"))
    assert actual == sorted(EXPECTED_STAGES)


def test_plugin_manifests_valid_and_version_synced():
    versions = {}
    for rel in VERSIONED_MANIFESTS:
        data = json.loads((REPO / rel).read_text(encoding="utf-8"))
        assert data["name"] == "agentomics"
        versions[rel] = data["version"]
        for key in ("icon", "logo", "skills"):
            if key in data:
                assert (REPO / data[key]).exists(), f"{rel}: missing {key} path {data[key]}"
        iface = data.get("interface", {})
        for key in ("composerIcon", "logo"):
            if key in iface:
                assert (REPO / iface[key]).exists(), f"{rel}: missing interface.{key} path {iface[key]}"
    claude_mkt = json.loads((REPO / ".claude-plugin/marketplace.json").read_text(encoding="utf-8"))
    versions[".claude-plugin/marketplace.json"] = claude_mkt["plugins"][0]["version"]
    agents_mkt = json.loads((REPO / ".agents/plugins/marketplace.json").read_text(encoding="utf-8"))
    assert agents_mkt["name"] == "agentomics"
    openai_yaml = yaml.safe_load((REPO / "skills/agentomics/agents/openai.yaml").read_text(encoding="utf-8"))
    for key in ("icon_small", "icon_large"):
        rel_icon = openai_yaml["interface"][key]
        assert (REPO / "skills/agentomics" / rel_icon).is_file(), f"openai.yaml: missing {rel_icon}"
    assert len(set(versions.values())) == 1, f"manifest versions differ: {versions}"
