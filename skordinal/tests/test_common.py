"""Run the common tests over every public estimator."""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVR
from sklearn.utils.estimator_checks import parametrize_with_checks

import skordinal
from skordinal.discriminant_analysis import KDLOR
from skordinal.ensemble import EBANO, ORBoost, OrdinalXGBClassifier
from skordinal.linear_model import POM, LogisticAT, LogisticIT
from skordinal.neural_network import (
    ELMOP,
    NNOP,
    NNPOM,
    MLPCLMClassifier,
    MLPSoftmaxClassifier,
    MLPTriangularClassifier,
)
from skordinal.reduction import (
    OPBE,
    CostSensitiveClassifier,
    OrdinalDecompositionClassifier,
    RegressionClassifier,
)
from skordinal.svm import SVOR
from skordinal.tree import OrdinalDecisionTreeClassifier

INIT_PARAMS: dict[type, list[dict]] = {
    CostSensitiveClassifier: [dict(estimator=LogisticRegression())],
    EBANO: [
        dict(
            estimators=[
                ("lr1", LogisticRegression(max_iter=300, C=0.5)),
                ("lr2", LogisticRegression(max_iter=300, C=2.0)),
            ],
            n_iter=5,
            cv=3,
            random_state=0,
        )
    ],
    ELMOP: [
        dict(n_hidden=10, random_state=0),
        dict(n_hidden=10, activation="hardlim", random_state=0),
    ],
    MLPCLMClassifier: [
        dict(max_iter=100, random_state=0),
        dict(max_iter=100, link_function="cloglog", random_state=0),
    ],
    MLPSoftmaxClassifier: [dict(max_iter=100, random_state=0)],
    MLPTriangularClassifier: [dict(max_iter=100, random_state=0)],
    NNOP: [dict(n_hidden=5, max_iter=100, random_state=0)],
    NNPOM: [dict(n_hidden=5, max_iter=100, random_state=0)],
    OPBE: [dict(estimator=SVOR())],
    ORBoost: [dict(), dict(loss_form="full")],
    OrdinalDecisionTreeClassifier: [
        dict(random_state=0),
        dict(criterion="gini", random_state=0),
    ],
    OrdinalDecompositionClassifier: [
        dict(estimator=LogisticRegression()),
        dict(
            estimator=LogisticRegression(),
            decomposition="adjacent",
            decision_method="exponential_loss",
        ),
    ],
    OrdinalXGBClassifier: [
        dict(n_estimators=10, n_jobs=1, random_state=0),
        dict(n_estimators=10, n_jobs=1, threshold_solver="sgd", random_state=0),
        dict(
            n_estimators=10, n_jobs=1, threshold_update="input_median", random_state=0
        ),
    ],
    RegressionClassifier: [dict(estimator=SVR())],
}

ESTIMATORS = [
    Estimator(**params)
    for module in [import_module(f"skordinal.{name}") for name in skordinal.__all__]
    for Estimator in [getattr(module, name) for name in module.__all__]
    if isinstance(Estimator, type) and issubclass(Estimator, BaseEstimator)
    for params in INIT_PARAMS.get(Estimator, [{}])
]

PER_ESTIMATOR_XFAIL_CHECKS = {
    KDLOR: {
        "check_classifiers_train": (
            "predict counts the thresholds that the projection exceeds, not "
            "argmax(predict_proba)"
        ),
    },
    LogisticAT: {
        "check_classifiers_train": (
            "the single projection of the threshold model does not separate the "
            "unordered blobs of the check, and predict counts the thresholds that "
            "the projection exceeds, not argmax(predict_proba)"
        ),
    },
    LogisticIT: {
        "check_classifiers_train": (
            "the single projection of the threshold model does not separate the "
            "unordered blobs of the check, and predict counts the thresholds that "
            "the projection exceeds, not argmax(predict_proba)"
        ),
    },
    NNOP: {
        "check_classifiers_train": (
            "predict takes the first class whose raw output exceeds 0.5, not "
            "argmax(predict_proba)"
        ),
    },
    OrdinalXGBClassifier: {
        "check_classifiers_train": (
            "predict counts the thresholds that the projection exceeds, not "
            "argmax(predict_proba)"
        ),
    },
    POM: {
        "check_classifiers_train": (
            "the single projection of the threshold model does not separate the "
            "unordered blobs of the check"
        ),
    },
}

ENGINES = {OrdinalXGBClassifier: "xgboost"}


def _get_expected_failed_checks(estimator):
    """Map each scikit-learn check the estimator fails to the reason it fails."""
    return {
        "check_classifiers_classes": "check_ordinal_targets rejects string labels",
        **PER_ESTIMATOR_XFAIL_CHECKS.get(type(estimator), {}),
    }


@pytest.mark.filterwarnings(
    "ignore::FutureWarning",
    "ignore::sklearn.exceptions.ConvergenceWarning",
    "ignore::UserWarning",
    "ignore::scipy.linalg.LinAlgWarning",
)
@parametrize_with_checks(
    ESTIMATORS,
    expected_failed_checks=_get_expected_failed_checks,
    xfail_strict=True,
)
def test_estimators(estimator, check):
    """Each estimator passes the scikit-learn checks, filtered as in scikit-learn."""
    if type(estimator) in ENGINES:
        pytest.importorskip(ENGINES[type(estimator)])
    check(estimator)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize(
    "labels, unused",
    [(["low", "medium", "high"], "none"), ([1, 3, 2], 4)],
    ids=["text", "numeric"],
)
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_ordered_categorical_target(estimator, labels, unused):
    """Each classifier takes the order of an ordered Categorical and gives labels."""
    if type(estimator) in ENGINES:
        pytest.importorskip(ENGINES[type(estimator)])
    estimator = clone(estimator)
    if "class_weight" in estimator.get_params(deep=False):
        estimator.set_params(class_weight="balanced")

    X = np.arange(30).reshape(-1, 1) / 10
    positions = np.repeat([0, 1, 2], 10)
    y = pd.Categorical(
        np.asarray(labels)[positions],
        categories=[labels[0], unused, *labels[1:]],
        ordered=True,
    )
    expected = np.asarray(labels)[clone(estimator).fit(X, positions).predict(X)]

    for target in (y, pd.Series(y, index=range(100, 130))):
        clf = clone(estimator).fit(X, target)
        assert clf.classes_.tolist() == labels
        np.testing.assert_array_equal(clf.predict(X), expected)

    y[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        clone(estimator).fit(X, y)
