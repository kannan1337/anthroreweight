"""The examples in the README and the guide run and print what they show."""

import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def blocks(path, heading):
    """The python and text blocks under one level-two heading."""
    section = path.read_text(encoding="utf-8").split(f"\n## {heading}\n")[1]
    section = section.split("\n## ")[0]
    found = re.findall(r"^```(python|text)\n(.*?)^```", section, re.M | re.S)
    code = [text for kind, text in found if kind == "python"]
    return code, [text for kind, text in found if kind == "text"]


def tables(folder):
    """Invented scans.csv and survey.csv with the columns the documents use."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)

    def people(n, mean):
        sex = np.repeat(["male", "female"], n)
        stature = rng.normal(np.where(sex == "male", mean, mean - 13), 7)
        mass = 0.9 * stature - 75 + rng.normal(0, 12, 2 * n)
        bmi = mass / (stature / 100) ** 2
        return pd.DataFrame(
            {"sex": sex, "stature_cm": stature, "mass_kg": mass, "bmi": bmi}
        )

    scans = people(100, 178)
    scans["hip_breadth_mm"] = 210 + 2 * scans["mass_kg"]
    scans["popliteal_mm"] = 2.5 * scans["stature_cm"]
    scans.loc[[3, 150], "hip_breadth_mm"] = np.nan
    survey = people(400, 175).assign(survey_weight=rng.uniform(500, 1500, 800))
    scans.to_csv(folder / "scans.csv", index=False)
    survey.to_csv(folder / "survey.csv", index=False)


def test_readme_example(capsys):
    code, shown = blocks(ROOT / "README.md", "Example")
    names = {}
    for block, output in zip(code, shown, strict=True):
        exec(block, names)
        assert capsys.readouterr().out == output


def test_guide_own_data(tmp_path, monkeypatch, capsys):
    pd = pytest.importorskip("pandas")
    tables(tmp_path)
    monkeypatch.chdir(tmp_path)
    scans = pd.read_csv("scans.csv")
    scans.loc[7, "stature_cm"] = np.nan
    scans.to_csv("scans.csv", index=False)
    names = {}
    for block in blocks(ROOT / "docs" / "guide.md", "Your own data")[0]:
        exec(block, names)
    assert "of 99 kept\nReweightResult\n" in capsys.readouterr().out
    total = names["survey"]["survey_weight"].sum()
    assert names["weighted"]["sample_weight"].sum() == pytest.approx(total)
    assert len(names["drawn"]) == 1000
