import pytest

from src.config import CLASSES, FEATURES, TARGET
from src.data_generator import generate
from src.preprocessing import split_data, validate_student
from src.skill_gap import analyse
from src.train import candidate_models


@pytest.fixture(scope="module")
def bundle():
    X_train, _, y_train, _ = split_data(generate(800))
    model = candidate_models()["ANN (1 hidden layer)"].fit(X_train, y_train)
    ready = X_train[y_train == CLASSES.index("Ready")]
    return {"model": model, "name": "test", "benchmarks": ready.median().to_dict()}


def student(**changes):
    values = {name: spec[3] for name, spec in FEATURES.items()}
    values.update(changes)
    return values


def test_data_is_valid():
    df = generate(500)
    assert set(df[TARGET]) == set(CLASSES)
    for name, (_, low, high, _, _) in FEATURES.items():
        assert df[name].between(low, high).all(), name


def test_same_seed_gives_same_data():
    assert generate(100).equals(generate(100))


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        validate_student(student(cgpa=12.0))
    with pytest.raises(ValueError):
        validate_student({"cgpa": 8.0})


def test_probabilities_sum_to_one(bundle):
    result = analyse(student(), bundle)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["prediction"] in CLASSES


def test_weak_skill_is_reported(bundle):
    skills = [g["feature"] for g in analyse(student(dsa=0), bundle)["gaps"]]
    assert "dsa" in skills


def test_backlogs_reported_as_gap(bundle):
    gaps = {g["feature"]: g for g in analyse(student(active_backlogs=4), bundle)["gaps"]}
    assert gaps["active_backlogs"]["target"] == 0
