"""Every skill's frontmatter must be valid YAML, or installers and agents skip the skill."""
from pathlib import Path

import pytest
import yaml

SKILLS = sorted((Path(__file__).resolve().parents[1] / "skills").glob("*/SKILL.md"))


@pytest.mark.parametrize("skill_md", SKILLS, ids=lambda p: p.parent.name)
def test_frontmatter_parses(skill_md):
    text = skill_md.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    meta = yaml.safe_load(text.split("---\n", 2)[1])
    assert meta["name"] == skill_md.parent.name
    assert isinstance(meta["description"], str) and meta["description"]
