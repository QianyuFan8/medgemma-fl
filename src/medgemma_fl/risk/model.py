"""CPU baselines; source-only evaluation and explicitly unvalidated ARMS scores."""
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import load_cache


class CoverageVarianceSelector(TransformerMixin, BaseEstimator):
    """Feature coverage and variance learned exclusively from the passed training rows."""
    def __init__(self, top_k=1000, coverage=.95):
        self.top_k, self.coverage = top_k, coverage

    def fit(self, x, y=None):
        finite = np.isfinite(x)
        counts = finite.sum(axis=0)
        values = np.where(finite, x, 0).astype(np.float64)
        mean = values.sum(axis=0) / np.maximum(counts, 1)
        variance = np.maximum((values * values).sum(axis=0) / np.maximum(counts, 1) - mean * mean, 0)
        eligible = np.flatnonzero((counts >= max(2, int(np.ceil(len(x) * self.coverage)))) & (variance > 1e-12))
        if not len(eligible):
            raise ValueError("No variable features pass training-fold coverage")
        ranked = eligible[np.argsort(-variance[eligible], kind="stable")]
        self.indices_ = ranked[:self.top_k] if self.top_k is not None else eligible
        self.n_features_in_, self.n_fit_samples_ = x.shape[1], len(x)
        return self

    def transform(self, x):
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature universe changed")
        return np.where(np.isfinite(x[:, self.indices_]), x[:, self.indices_], np.nan)


def estimator(modality, top_k=1000, c=.1, seed=20261129):
    return Pipeline([
        ("select", CoverageVarianceSelector(top_k=top_k if modality == "cpg" else None)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(C=c, solver="lbfgs", class_weight="balanced",
                                           max_iter=3000, random_state=seed)),
    ])


def validate_roles(rows):
    if not rows.patient_id.is_unique or not set(rows.role) <= {"train", "target"}:
        raise ValueError("Duplicate patients or invalid roles")
    train = np.flatnonzero(rows.role.eq("train"))
    target = np.flatnonzero(rows.role.eq("target"))
    source = rows.iloc[train]
    if not set(source.subtype) <= {"ERMS", "Spindle"}:
        raise ValueError("Only ERMS/Spindle may train this transfer experiment")
    if not set(source.clinical_risk) <= {"High", "Low"}:
        raise ValueError("Training requires observed clinical High/Low")
    y = source.label.to_numpy(dtype=int)
    if not np.array_equal(y, source.clinical_risk.eq("High").astype(int)):
        raise ValueError("Risk label encoding mismatch")
    if not rows.iloc[target].subtype.eq("ARMS").all() or not rows.iloc[target].clinical_risk.eq("Missing").all():
        raise ValueError("Targets must be unlabeled ARMS")
    if not rows.iloc[target].label.eq("").all():
        raise ValueError("ARMS must not carry synthetic ground-truth labels")
    counts = np.bincount(y, minlength=2)
    if (counts < 2).any():
        raise ValueError(f"Need at least two source patients per class for OOF feasibility; got Low/High {counts.tolist()}")
    return train, target, y


def metrics(y, score):
    pred = score >= .5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n_patients=len(y), high=int(sum(y)), low=int(len(y) - sum(y)), threshold=.5,
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                roc_auc=float(roc_auc_score(y, score)), average_precision=float(average_precision_score(y, score)),
                sensitivity=float(tp / (tp + fn)), specificity=float(tn / (tn + fp)),
                confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])


def fit(cache, output, repeats=5, seed=20261129, top_k=1000, c=.1):
    if repeats < 1 or top_k < 1 or c <= 0:
        raise ValueError("repeats, top_k and C must be positive")
    rows, x, names, receipt = load_cache(cache)
    expected = set(receipt["provenance"]["expected_train_patients"])
    observed = set(rows.loc[rows.role.eq("train"), "patient_id"])
    if expected != observed:
        raise ValueError(f"Missing source features for {len(expected - observed)} patients; complete the training assets before fitting")
    tr, target, y = validate_roles(rows)
    folds = min(4, int(np.bincount(y).min()))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    scores = np.zeros((repeats, len(tr)))
    fold_target, assignments = [], []
    for rep in range(repeats):
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed + rep)
        for fold, (a, b) in enumerate(splitter.split(tr, y)):
            model = estimator(receipt["modality"], top_k, c, seed + rep)
            model.fit(x[tr[a]], y[a])
            scores[rep, b] = model.predict_proba(x[tr[b]])[:, 1]
            if len(target):
                fold_target.append(model.predict_proba(x[target])[:, 1])
            for i in b:
                assignments.append(dict(patient_id=rows.iloc[tr[i]].patient_id, repeat=rep, fold=fold,
                                        score_high=float(scores[rep, i]), clinical_risk="High" if y[i] else "Low"))
    final = estimator(receipt["modality"], top_k, c, seed)
    final.fit(x[tr], y)
    joblib.dump(final, out / "model.joblib")
    pd.DataFrame(assignments).to_csv(out / "source_oof_by_repeat.csv", index=False)
    source = rows.iloc[tr][["patient_id", "subtype", "clinical_risk"]].copy()
    source["score_high"] = scores.mean(axis=0)
    source["score_sd_across_repeats"] = scores.std(axis=0)
    source.to_csv(out / "source_oof_predictions.csv", index=False)
    selected = final.named_steps["select"].indices_
    (out / "selected_features.json").write_text(json.dumps([names[i] for i in selected]))
    z_source = final[:-1].transform(x[tr])
    z_target = final[:-1].transform(x[target]) if len(target) else np.zeros((0, z_source.shape[1]))
    np.savez_compressed(out / "visualization_features.npz", source=z_source, target=z_target)
    result = rows.iloc[target][["patient_id", "subtype"]].copy()
    if len(target):
        score = final.predict_proba(x[target])[:, 1]
        ensemble = np.stack(fold_target)
        nearest = NearestNeighbors(n_neighbors=2).fit(z_source)
        source_loo = nearest.kneighbors(z_source)[0][:, 1]
        target_distance = nearest.kneighbors(z_target, n_neighbors=1)[0][:, 0]
        result["score_high"] = score
        result["predicted_risk"] = np.where(score >= .5, "High", "Low")
        result["fold_model_score_min"] = ensemble.min(axis=0)
        result["fold_model_score_max"] = ensemble.max(axis=0)
        result["fraction_fold_models_high"] = (ensemble >= .5).mean(axis=0)
        result["nearest_source_distance"] = target_distance
        result["beyond_source_loo_95pct"] = target_distance > np.quantile(source_loo, .95)
    result["label_status"] = "Prediction only; ARMS clinical risk unavailable"
    result.to_csv(out / "arms_predictions.csv", index=False)
    expected_target = set(receipt["provenance"]["expected_target_patients"])
    summary = dict(endpoint="clinical_high_low", modality=receipt["modality"],
        training_population="ERMS/Spindle", prediction_population="ARMS",
        source_oof=metrics(y, scores.mean(axis=0)),
        source_oof_per_repeat=[metrics(y, s) for s in scores],
        majority_baseline=dict(balanced_accuracy=.5, accuracy=float(np.bincount(y).max() / len(y))),
        arms_performance=None, arms_scored=len(target), arms_eligible=len(expected_target),
        arms_missing_feature_patients=sorted(expected_target - set(rows.iloc[target].patient_id)),
        folds=folds, repeats=repeats, seed=seed, C=c, top_k=top_k,
        hyperparameter_policy="Predeclared fixed C and panel size; no selection using OOF or ARMS",
        score_interpretation="Class-balanced classifier score; not a calibrated clinical risk probability",
        stability_interpretation="Fold-model range is a sensitivity diagnostic, not a confidence interval",
        support_flag_interpretation="Nearest-source distance heuristic from a tiny source sample; not validated OOD detection",
        limitations=["Cross-subtype transfer has no labeled ARMS validation",
                     "Few source High patients; unstable exploratory OOF estimates",
                     "Repeated OOF predictions are not independent patients"],
        elapsed_seconds=time.monotonic() - started, cache_receipt=receipt,
        versions={p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn", "joblib"]},
        python=platform.python_version())
    (out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def plot(output, seed=20261129):
    """Fit an unsupervised source-only UMAP; transform ARMS without labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap

    out = Path(output)
    source = pd.read_csv(out / "source_oof_predictions.csv")
    target = pd.read_csv(out / "arms_predictions.csv")
    data = np.load(out / "visualization_features.npz", allow_pickle=False)
    reducer = umap.UMAP(n_neighbors=min(10, len(source) - 1), min_dist=.3,
                        n_components=2, init="random", random_state=seed, transform_seed=seed, n_jobs=1)
    source_xy = reducer.fit_transform(data["source"])
    target_xy = reducer.transform(data["target"]) if len(target) else np.empty((0, 2))
    joblib.dump(reducer, out / "umap.joblib")
    coords = pd.concat([
        pd.DataFrame(dict(patient_id=source.patient_id, role="source", x=source_xy[:, 0], y=source_xy[:, 1])),
        pd.DataFrame(dict(patient_id=target.patient_id, role="target", x=target_xy[:, 0], y=target_xy[:, 1])),
    ], ignore_index=True)
    coords.to_csv(out / "umap_coordinates.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    colors = {"Low": "#2878B5", "High": "#D1495B"}
    for risk in ["Low", "High"]:
        mask = source.clinical_risk.eq(risk).to_numpy()
        axes[0].scatter(*source_xy[mask].T, c=colors[risk], label=f"Source {risk} (observed)", s=42)
    axes[0].scatter(*target_xy.T, c="#999999", marker="^", s=30, alpha=.65, label="ARMS (unlabeled)")
    axes[0].set_title("Observed source labels")
    axes[0].legend(fontsize=7)
    for ax in axes[1:]:
        ax.scatter(*source_xy.T, facecolors="none", edgecolors="#777777", s=35, label="ERMS/Spindle reference")
    if len(target):
        points = axes[1].scatter(*target_xy.T, c=target.score_high, cmap="coolwarm", vmin=0, vmax=1, marker="^", s=40)
        fig.colorbar(points, ax=axes[1], label="Uncalibrated High score")
        for risk in ["Low", "High"]:
            mask = target.predicted_risk.eq(risk).to_numpy()
            axes[2].scatter(*target_xy[mask].T, c=colors[risk], marker="^", s=40, label=f"ARMS predicted {risk}")
    axes[1].set_title("ARMS prediction score")
    axes[2].set_title("ARMS predicted class (threshold 0.5)")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.set(xlabel="UMAP 1", ylabel="UMAP 2")
    fig.suptitle("Exploratory cross-subtype transfer; ARMS colors are predictions, not verified risk labels", fontsize=11)
    fig.savefig(out / "risk_umap.pdf")
    fig.savefig(out / "risk_umap.png", dpi=180)
    plt.close(fig)
    (out / "umap_settings.json").write_text(json.dumps(dict(fit_population="source only", supervised=False,
        target_operation="transform only", seed=seed, n_neighbors=min(10, len(source) - 1), min_dist=.3,
        interpretation="Coordinates and predicted-color separation do not establish ARMS risk accuracy",
        umap_version=importlib.metadata.version("umap-learn")), indent=2) + "\n")
