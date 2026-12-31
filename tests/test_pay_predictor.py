import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import train_salary  # noqa: E402

from app.services.pay_predictor import PayModel, PayPredictor, count_words, make_ad  # noqa: E402


def ad(title="Baker", text="", company="Acme", city="Leeds", region="England", category=14, contract="Full-time", remote=False):
    return make_ad(title, text, company, city, region, category, contract, remote)


def test_stated_pay_and_numbers_are_not_read():
    a = ad("Baker £12.50", "<p>Pay: £12.50 per hour, 40 hours a week.</p><p>Bake&nbsp;bread</p>")
    assert a.title.split() == ["Baker"]
    assert "Bake bread" in a.text
    assert not {"£", "Pay", "hour", "12", "40"} & set(a.text.replace(",", " ").replace(".", " ").split())


def test_spellings_of_a_contract_are_one():
    assert ad(contract="FULL_TIME").contract == ad(contract="Full-time").contract == ad(contract="Full time").contract
    assert ad(company=None, city=None, region=None, category=None, contract=None).company == ""


@pytest.fixture(scope="module")
def artifact():
    """A small market: engineers earn twice as much as bakers, and London pays a fifth more."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(3000):
        job, city = ("Engineer", "Baker")[i % 2], ("London", "Leeds")[i // 2 % 2]
        pay = (60000 if job == "Engineer" else 30000) * (1.2 if city == "London" else 1) * np.exp(rng.normal(0, 0.05))
        rows.append((ad(f"{job} wanted", f"We need a {job.lower()}", f"Firm {i}", city), np.log(pay), pd.Timestamp("2026-01-01") + pd.Timedelta(days=i // 10)))
    df = pd.DataFrame(rows, columns=["ad", "y", "published_on"])
    df["key"] = [f"{a.title}|{a.company}" for a in df.ad]
    df["length"] = [len(a.text) for a in df.ad]
    return train_salary.train(df, count_words(list(df.ad)))


def test_learns_job_and_place(artifact):
    pay, error = PayModel(artifact).estimate([ad("Engineer wanted", "We need a engineer", city="London"), ad("Baker wanted", "We need a baker", city="Leeds")])
    assert pay == pytest.approx([72000, 30000], rel=0.1)
    assert max(error) < 0.15


def test_answers(artifact, tmp_path):
    for name, limit in (("GB", 1.0), ("SG", 1.0), ("US", 0.0)):
        (tmp_path / f"{name}.pkl").write_bytes(pickle.dumps(artifact | {"limit": limit}))
    predictor = PayPredictor(str(tmp_path))
    year, month = predictor.predict("gb", ad()), predictor.predict("SG", ad())
    assert year.period == "yearly" and year.low < year.high and year.low % 500 == 0
    assert month.period == "monthly" and month.high < year.low / 6 and month.low % 50 == 0
    assert predictor.predict("US", ad()) is None, "not sure enough"
    assert predictor.predict("FR", ad()) is None and predictor.predict(None, ad()) is None
    # the city, employer and region may be missing
    assert predictor.predict("GB", make_ad("Baker", None, None, None, None, None, None, False))


def test_no_models(tmp_path):
    assert not PayPredictor(str(tmp_path)).is_ready()
