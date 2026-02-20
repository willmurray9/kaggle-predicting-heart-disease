"""
Kaggle Playground Series S6E2 – Predicting Heart Disease (v2)
Pipeline: original data + target/frequency encoding + Optuna 3-fold CV tuning
        + seed-averaged XGB/LGB/CB/ExtraTrees + rank averaging + stacking
Metric: AUC-ROC
Optimised for Apple Silicon (M3 Pro) local execution.
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import optuna
import warnings
import time
import os

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# ── Config ─────────────────────────────────────────────────────────────────────
SEEDS = [42, 123, 456]
FINAL_FOLDS = 5
TUNE_FOLDS = 3
TUNE_SAMPLE = 80_000
N_OPTUNA_TRIALS = 35
N_ET_TRIALS = 20
EARLY_STOP = 100
TE_SMOOTHING = 50
np.random.seed(SEEDS[0])


def log(msg):
    print(msg, flush=True)


# ── 1. Load Data ───────────────────────────────────────────────────────────────
log("Loading data...")
train_full = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
test_ids = test["id"].values

if os.path.exists("original.csv"):
    original = pd.read_csv("original.csv")
    log(f"Adding {len(original)} original UCI rows → total {len(train_full) + len(original)}")
    train_full = pd.concat([train_full, original], ignore_index=True)

train_full["target"] = (train_full["Heart Disease"] == "Presence").astype(int)

CAT_COLS = ["Sex", "Chest pain type", "FBS over 120", "EKG results",
            "Exercise angina", "Slope of ST", "Number of vessels fluro", "Thallium"]
INTERACTION_PAIRS = [
    ("Sex", "Chest pain type"),
    ("Thallium", "Number of vessels fluro"),
    ("EKG results", "Slope of ST"),
]


# ── 2. Feature Engineering ─────────────────────────────────────────────────────
def add_features(df):
    df = df.copy()
    df["HR_Age_ratio"] = df["Max HR"] / (df["Age"] + 1)
    df["BP_Chol_ratio"] = df["BP"] / (df["Cholesterol"] + 1)
    df["BP_HR_ratio"] = df["BP"] / (df["Max HR"] + 1)
    df["ST_HR"] = df["ST depression"] * df["Max HR"]
    df["ST_Age"] = df["ST depression"] * df["Age"]
    df["BP_Age"] = df["BP"] * df["Age"]
    df["Chol_Age_ratio"] = df["Cholesterol"] / (df["Age"] + 1)
    df["Vessels_Thallium"] = df["Number of vessels fluro"] * df["Thallium"]
    df["Angina_ST"] = df["Exercise angina"] * df["ST depression"]
    df["Angina_Vessels"] = df["Exercise angina"] * df["Number of vessels fluro"]
    df["ChestPain_Angina"] = df["Chest pain type"] * df["Exercise angina"]
    df["Slope_ST"] = df["Slope of ST"] * df["ST depression"]
    df["Age_sq"] = df["Age"] ** 2
    df["HR_sq"] = df["Max HR"] ** 2
    df["ST_sq"] = df["ST depression"] ** 2
    df["Age_bin"] = pd.cut(df["Age"], bins=[0, 40, 50, 55, 60, 65, 100], labels=False)
    df["HR_bin"] = pd.cut(df["Max HR"], bins=[0, 100, 120, 140, 160, 220], labels=False)
    df["BP_bin"] = pd.cut(df["BP"], bins=[0, 110, 120, 130, 140, 160, 300], labels=False)
    df["Chol_bin"] = pd.cut(df["Cholesterol"], bins=[0, 200, 240, 280, 600], labels=False)
    df["risk_score"] = (
        df["Exercise angina"]
        + (df["Chest pain type"] == 4).astype(int)
        + (df["ST depression"] > 1).astype(int)
        + (df["Slope of ST"] == 2).astype(int)
        + df["Number of vessels fluro"]
        + (df["Thallium"] == 7).astype(int)
    )
    return df


log("Engineering features...")
train_full = add_features(train_full)
test = add_features(test)

n_train = len(train_full)
combined = pd.concat([train_full, test], ignore_index=True)
for c1, c2 in INTERACTION_PAIRS:
    name = f"{c1}_{c2}"
    combined[name] = LabelEncoder().fit_transform(
        combined[c1].astype(str) + "_" + combined[c2].astype(str)
    )
train_full = combined.iloc[:n_train].copy().reset_index(drop=True)
test = combined.iloc[n_train:].copy().reset_index(drop=True)
del combined


# ── 3. Target Encoding (CV-based to avoid leakage) ────────────────────────────
log("Target encoding (5-fold CV)...")
global_mean = train_full["target"].mean()
te_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEEDS[0])

for col in CAT_COLS:
    train_full[f"te_{col}"] = 0.0
    for tr_idx, va_idx in te_skf.split(train_full, train_full["target"]):
        agg = train_full.iloc[tr_idx].groupby(col)["target"].agg(["mean", "count"])
        smooth = (agg["mean"] * agg["count"] + global_mean * TE_SMOOTHING) / (
            agg["count"] + TE_SMOOTHING
        )
        train_full.iloc[va_idx, train_full.columns.get_loc(f"te_{col}")] = (
            train_full.iloc[va_idx][col].map(smooth).fillna(global_mean).values
        )
    agg_full = train_full.groupby(col)["target"].agg(["mean", "count"])
    smooth_full = (agg_full["mean"] * agg_full["count"] + global_mean * TE_SMOOTHING) / (
        agg_full["count"] + TE_SMOOTHING
    )
    test[f"te_{col}"] = test[col].map(smooth_full).fillna(global_mean)


# ── 4. Frequency Encoding ─────────────────────────────────────────────────────
log("Frequency encoding...")
for col in CAT_COLS:
    freq = train_full[col].value_counts(normalize=True)
    train_full[f"freq_{col}"] = train_full[col].map(freq).fillna(0)
    test[f"freq_{col}"] = test[col].map(freq).fillna(0)


# ── 5. Prepare Arrays ─────────────────────────────────────────────────────────
feature_cols = [c for c in train_full.columns if c not in ["id", "Heart Disease", "target"]]
log(f"Features: {len(feature_cols)}")

X_all = train_full[feature_cols].values.astype(np.float32)
y_all = train_full["target"].values
X_test = test[feature_cols].values.astype(np.float32)

rng = np.random.RandomState(SEEDS[0])
tidx = rng.choice(len(X_all), size=min(TUNE_SAMPLE, len(X_all)), replace=False)
X_tune, y_tune = X_all[tidx], y_all[tidx]
log(f"Tune set: {len(X_tune)} rows, {TUNE_FOLDS}-fold CV")


# ── 6. Optuna Tuning (3-fold CV) ──────────────────────────────────────────────

def tune_xgb():
    log(f"\nTuning XGBoost ({N_OPTUNA_TRIALS} trials, {TUNE_FOLDS}-fold)...")
    t0 = time.time()

    def obj(trial):
        p = {
            "objective": "binary:logistic", "eval_metric": "auc",
            "tree_method": "hist", "verbosity": 0, "seed": SEEDS[0],
            "n_estimators": 2000, "early_stopping_rounds": EARLY_STOP,
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-8, 2.0, log=True),
        }
        skf = StratifiedKFold(n_splits=TUNE_FOLDS, shuffle=True, random_state=SEEDS[0])
        scores = []
        for tr, va in skf.split(X_tune, y_tune):
            m = xgb.XGBClassifier(**p)
            m.fit(X_tune[tr], y_tune[tr], eval_set=[(X_tune[va], y_tune[va])], verbose=False)
            scores.append(roc_auc_score(y_tune[va], m.predict_proba(X_tune[va])[:, 1]))
        return np.mean(scores)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEEDS[0])
    )
    study.optimize(obj, n_trials=N_OPTUNA_TRIALS)
    log(f"  Best XGB AUC: {study.best_value:.6f}  ({time.time()-t0:.0f}s)")
    return study.best_params


def tune_lgb():
    log(f"\nTuning LightGBM ({N_OPTUNA_TRIALS} trials, {TUNE_FOLDS}-fold)...")
    t0 = time.time()

    def obj(trial):
        p = {
            "objective": "binary", "metric": "auc", "verbosity": -1,
            "seed": SEEDS[0], "n_estimators": 2000,
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }
        skf = StratifiedKFold(n_splits=TUNE_FOLDS, shuffle=True, random_state=SEEDS[0])
        scores = []
        for tr, va in skf.split(X_tune, y_tune):
            m = lgb.LGBMClassifier(**p)
            m.fit(
                X_tune[tr], y_tune[tr], eval_set=[(X_tune[va], y_tune[va])],
                callbacks=[lgb.log_evaluation(0), lgb.early_stopping(EARLY_STOP)],
            )
            scores.append(roc_auc_score(y_tune[va], m.predict_proba(X_tune[va])[:, 1]))
        return np.mean(scores)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEEDS[0])
    )
    study.optimize(obj, n_trials=N_OPTUNA_TRIALS)
    log(f"  Best LGB AUC: {study.best_value:.6f}  ({time.time()-t0:.0f}s)")
    return study.best_params


def tune_cb():
    log(f"\nTuning CatBoost ({N_OPTUNA_TRIALS} trials, {TUNE_FOLDS}-fold)...")
    t0 = time.time()

    def obj(trial):
        p = {
            "loss_function": "Logloss", "eval_metric": "AUC",
            "random_seed": SEEDS[0], "verbose": 0,
            "iterations": 2000, "early_stopping_rounds": EARLY_STOP,
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "random_strength": trial.suggest_float("random_strength", 1e-3, 10.0, log=True),
            "border_count": trial.suggest_int("border_count", 32, 255),
        }
        skf = StratifiedKFold(n_splits=TUNE_FOLDS, shuffle=True, random_state=SEEDS[0])
        scores = []
        for tr, va in skf.split(X_tune, y_tune):
            m = CatBoostClassifier(**p)
            m.fit(X_tune[tr], y_tune[tr], eval_set=(X_tune[va], y_tune[va]), verbose=0)
            scores.append(roc_auc_score(y_tune[va], m.predict_proba(X_tune[va])[:, 1]))
        return np.mean(scores)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEEDS[0])
    )
    study.optimize(obj, n_trials=N_OPTUNA_TRIALS)
    log(f"  Best CB AUC: {study.best_value:.6f}  ({time.time()-t0:.0f}s)")
    return study.best_params


def tune_et():
    log(f"\nTuning ExtraTrees ({N_ET_TRIALS} trials, {TUNE_FOLDS}-fold)...")
    t0 = time.time()

    def obj(trial):
        p = {
            "n_estimators": 1000, "random_state": SEEDS[0], "n_jobs": -1,
            "max_depth": trial.suggest_int("max_depth", 10, 50),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_float("max_features", 0.3, 0.8),
        }
        skf = StratifiedKFold(n_splits=TUNE_FOLDS, shuffle=True, random_state=SEEDS[0])
        scores = []
        for tr, va in skf.split(X_tune, y_tune):
            m = ExtraTreesClassifier(**p)
            m.fit(X_tune[tr], y_tune[tr])
            scores.append(roc_auc_score(y_tune[va], m.predict_proba(X_tune[va])[:, 1]))
        return np.mean(scores)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEEDS[0])
    )
    study.optimize(obj, n_trials=N_ET_TRIALS)
    log(f"  Best ET AUC: {study.best_value:.6f}  ({time.time()-t0:.0f}s)")
    return study.best_params


# ── 7. Final Training with Seed Averaging ──────────────────────────────────────

def train_with_seeds(name, make_model, fit_fn):
    """Train model across multiple seeds × K folds, average predictions."""
    log(f"\n{name} ({FINAL_FOLDS}-fold × {len(SEEDS)} seeds)...")
    t0 = time.time()
    oof_seeds, tp_seeds = [], []

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=FINAL_FOLDS, shuffle=True, random_state=seed)
        oof = np.zeros(len(X_all))
        tp = np.zeros(len(X_test))

        for fi, (tr, va) in enumerate(skf.split(X_all, y_all)):
            m = make_model(seed)
            fit_fn(m, X_all[tr], y_all[tr], X_all[va], y_all[va])
            oof[va] = m.predict_proba(X_all[va])[:, 1]
            tp += m.predict_proba(X_test)[:, 1] / FINAL_FOLDS

        auc = roc_auc_score(y_all, oof)
        log(f"  Seed {seed}: OOF AUC = {auc:.6f}")
        oof_seeds.append(oof)
        tp_seeds.append(tp)

    oof_avg = np.mean(oof_seeds, axis=0)
    tp_avg = np.mean(tp_seeds, axis=0)
    auc = roc_auc_score(y_all, oof_avg)
    log(f"  {name} seed-avg OOF AUC: {auc:.6f} ({time.time()-t0:.0f}s)")
    return oof_avg, tp_avg, auc


# ── 8. Ensemble Utilities ──────────────────────────────────────────────────────

def rank_average(predictions_list):
    """Average rank-transformed predictions across models."""
    return np.mean([rankdata(p) for p in predictions_list], axis=0)


def stack_models(oof_list, test_list, y_true):
    """Logistic regression meta-learner on OOF predictions."""
    X_meta = np.column_stack(oof_list)
    X_meta_test = np.column_stack(test_list)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEEDS[0])
    meta_oof = np.zeros(len(y_true))
    meta_test = np.zeros(len(X_meta_test))

    for tr, va in skf.split(X_meta, y_true):
        lr = LogisticRegression(C=1.0, max_iter=1000, random_state=SEEDS[0])
        lr.fit(X_meta[tr], y_true[tr])
        meta_oof[va] = lr.predict_proba(X_meta[va])[:, 1]
        meta_test += lr.predict_proba(X_meta_test)[:, 1] / 5

    auc = roc_auc_score(y_true, meta_oof)
    log(f"  Stacking OOF AUC: {auc:.6f}")
    return meta_oof, meta_test, auc


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    start = time.time()

    # ── Phase 1: Tune ──────────────────────────────────────────────────────────
    xgb_bp = tune_xgb()
    lgb_bp = tune_lgb()
    cb_bp = tune_cb()
    et_bp = tune_et()

    # ── Phase 2: Train with seed averaging ─────────────────────────────────────

    def fit_xgb(m, Xtr, ytr, Xva, yva):
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)

    def fit_lgb(m, Xtr, ytr, Xva, yva):
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
              callbacks=[lgb.log_evaluation(0), lgb.early_stopping(EARLY_STOP)])

    def fit_cb(m, Xtr, ytr, Xva, yva):
        m.fit(Xtr, ytr, eval_set=(Xva, yva), verbose=0)

    def fit_et(m, Xtr, ytr, _Xva, _yva):
        m.fit(Xtr, ytr)

    xgb_oof, xgb_tp, xgb_auc = train_with_seeds(
        "XGBoost",
        lambda s: xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="auc", tree_method="hist",
            verbosity=0, seed=s, n_estimators=3000,
            early_stopping_rounds=EARLY_STOP, **xgb_bp),
        fit_xgb)

    lgb_oof, lgb_tp, lgb_auc = train_with_seeds(
        "LightGBM",
        lambda s: lgb.LGBMClassifier(
            objective="binary", metric="auc", verbosity=-1,
            seed=s, n_estimators=5000, **lgb_bp),
        fit_lgb)

    cb_oof, cb_tp, cb_auc = train_with_seeds(
        "CatBoost",
        lambda s: CatBoostClassifier(
            loss_function="Logloss", eval_metric="AUC", random_seed=s,
            verbose=0, iterations=3000,
            early_stopping_rounds=EARLY_STOP, **cb_bp),
        fit_cb)

    et_oof, et_tp, et_auc = train_with_seeds(
        "ExtraTrees",
        lambda s: ExtraTreesClassifier(
            n_estimators=2000, random_state=s, n_jobs=-1, **et_bp),
        fit_et)

    # ── Phase 3: Ensemble ──────────────────────────────────────────────────────
    log("\n" + "=" * 60)
    log("ENSEMBLE")
    log("=" * 60)

    oofs = [xgb_oof, lgb_oof, cb_oof, et_oof]
    tps = [xgb_tp, lgb_tp, cb_tp, et_tp]

    # Rank averaging
    log("\nRank averaging (4 models)...")
    rank_oof = rank_average(oofs)
    rank_tp = rank_average(tps)
    rank_auc = roc_auc_score(y_all, rank_oof)
    log(f"  Rank-avg OOF AUC: {rank_auc:.6f}")

    # Stacking
    log("\nStacking (LogisticRegression on OOF)...")
    stack_oof, stack_tp, stack_auc = stack_models(oofs, tps, y_all)

    # Blend rank-avg and stacking (search in rank space for AUC optimality)
    log("\nBlending rank-avg + stacking...")
    best_blend_auc, best_alpha = 0, 0.5
    for alpha in np.linspace(0, 1, 101):
        blend = alpha * rankdata(stack_oof) + (1 - alpha) * rank_oof
        auc = roc_auc_score(y_all, blend)
        if auc > best_blend_auc:
            best_blend_auc, best_alpha = auc, alpha
    log(f"  Best alpha = {best_alpha:.2f} (stack={best_alpha:.0%}, rank={1 - best_alpha:.0%})")
    log(f"  Blend OOF AUC: {best_blend_auc:.6f}")

    final_tp = best_alpha * rankdata(stack_tp) + (1 - best_alpha) * rank_tp
    final_tp = (final_tp - final_tp.min()) / (final_tp.max() - final_tp.min())

    # ── Phase 4: Save ──────────────────────────────────────────────────────────
    sub = pd.DataFrame({"id": test_ids, "Heart Disease": final_tp})
    sub.to_csv("submission.csv", index=False)
    log(f"\nSubmission saved! Preview:")
    log(sub.head(10).to_string())

    elapsed = time.time() - start
    log(f"\n{'=' * 60}")
    log(f"DONE in {elapsed / 60:.1f} min")
    log(f"{'=' * 60}")
    log(f"  XGB  seed-avg OOF AUC: {xgb_auc:.6f}")
    log(f"  LGB  seed-avg OOF AUC: {lgb_auc:.6f}")
    log(f"  CB   seed-avg OOF AUC: {cb_auc:.6f}")
    log(f"  ET   seed-avg OOF AUC: {et_auc:.6f}")
    log(f"  Rank-avg      OOF AUC: {rank_auc:.6f}")
    log(f"  Stacking      OOF AUC: {stack_auc:.6f}")
    log(f"  Final blend   OOF AUC: {best_blend_auc:.6f}")

