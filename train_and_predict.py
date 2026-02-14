"""
Kaggle Playground Series S6E2 - Predicting Heart Disease
Pipeline: feature engineering -> Optuna-tuned XGB/LGB/CatBoost -> weighted ensemble
Metric: AUC-ROC
Optimised for Apple Silicon (M3 Pro) local execution.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import optuna
import warnings
import time

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

SEED = 42
FINAL_FOLDS = 5
TUNE_SAMPLE = 80_000   # subsample for Optuna tuning
N_OPTUNA_TRIALS = 30    # per model
EARLY_STOP = 50
np.random.seed(SEED)


def log(msg):
    print(msg, flush=True)


# ── Load Data ──────────────────────────────────────────────────────────────────
log("Loading data...")
train_full = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

train_full["target"] = (train_full["Heart Disease"] == "Presence").astype(int)


# ── Feature Engineering ────────────────────────────────────────────────────────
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
    for c1, c2 in [("Sex", "Chest pain type"), ("Thallium", "Number of vessels fluro"), ("EKG results", "Slope of ST")]:
        name = f"{c1}_{c2}"
        df[name] = LabelEncoder().fit_transform(df[c1].astype(str) + "_" + df[c2].astype(str))
    return df


log("Engineering features...")
train_full = add_features(train_full)
test = add_features(test)
feature_cols = [c for c in train_full.columns if c not in ["id", "Heart Disease", "target"]]
log(f"Features: {len(feature_cols)}")

X_all = train_full[feature_cols].values.astype(np.float32)
y_all = train_full["target"].values
X_test = test[feature_cols].values.astype(np.float32)


# ── Subsample for tuning ──────────────────────────────────────────────────────
rng = np.random.RandomState(SEED)
tidx = rng.choice(len(X_all), size=TUNE_SAMPLE, replace=False)
X_t, y_t = X_all[tidx], y_all[tidx]
X_tr, X_va, y_tr, y_va = train_test_split(X_t, y_t, test_size=0.25, random_state=SEED, stratify=y_t)
log(f"Tune set: train={len(X_tr)}, val={len(X_va)}")


# ── Optuna Tuning (single split, not k-fold, for speed) ───────────────────────

def tune_xgb():
    log(f"\nTuning XGBoost ({N_OPTUNA_TRIALS} trials)...")
    t0 = time.time()

    def obj(trial):
        p = {
            "objective": "binary:logistic", "eval_metric": "auc",
            "tree_method": "hist", "verbosity": 0, "seed": SEED,
            "n_estimators": 1500, "early_stopping_rounds": EARLY_STOP,
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-8, 2.0, log=True),
        }
        m = xgb.XGBClassifier(**p)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(obj, n_trials=N_OPTUNA_TRIALS)
    log(f"  Best XGB AUC: {study.best_value:.6f}  ({time.time()-t0:.0f}s)")
    return study.best_params


def tune_lgb():
    log(f"\nTuning LightGBM ({N_OPTUNA_TRIALS} trials)...")
    t0 = time.time()

    def obj(trial):
        p = {
            "objective": "binary", "metric": "auc", "verbosity": -1,
            "seed": SEED, "n_estimators": 1500,
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }
        m = lgb.LGBMClassifier(**p)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.log_evaluation(0), lgb.early_stopping(EARLY_STOP)])
        return roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(obj, n_trials=N_OPTUNA_TRIALS)
    log(f"  Best LGB AUC: {study.best_value:.6f}  ({time.time()-t0:.0f}s)")
    return study.best_params


def tune_cb():
    log(f"\nTuning CatBoost ({N_OPTUNA_TRIALS} trials)...")
    t0 = time.time()

    def obj(trial):
        p = {
            "loss_function": "Logloss", "eval_metric": "AUC",
            "random_seed": SEED, "verbose": 0,
            "iterations": 1500, "early_stopping_rounds": EARLY_STOP,
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "random_strength": trial.suggest_float("random_strength", 1e-3, 10.0, log=True),
            "border_count": trial.suggest_int("border_count", 32, 255),
        }
        m = CatBoostClassifier(**p)
        m.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=0)
        return roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(obj, n_trials=N_OPTUNA_TRIALS)
    log(f"  Best CB AUC: {study.best_value:.6f}  ({time.time()-t0:.0f}s)")
    return study.best_params


# ── Final 5-Fold Training ─────────────────────────────────────────────────────

def train_final_xgb(bp):
    log("\nFinal XGBoost (5-fold)...")
    t0 = time.time()
    skf = StratifiedKFold(n_splits=FINAL_FOLDS, shuffle=True, random_state=SEED)
    oof, tp = np.zeros(len(X_all)), np.zeros(len(X_test))
    for i, (tr, va) in enumerate(skf.split(X_all, y_all)):
        m = xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="auc", tree_method="hist",
            verbosity=0, seed=SEED, n_estimators=2000, early_stopping_rounds=EARLY_STOP, **bp)
        m.fit(X_all[tr], y_all[tr], eval_set=[(X_all[va], y_all[va])], verbose=False)
        oof[va] = m.predict_proba(X_all[va])[:, 1]
        tp += m.predict_proba(X_test)[:, 1] / FINAL_FOLDS
        log(f"  Fold {i+1}: AUC={roc_auc_score(y_all[va], oof[va]):.6f} iter={m.best_iteration}")
    auc = roc_auc_score(y_all, oof)
    log(f"  XGB OOF AUC: {auc:.6f} ({time.time()-t0:.0f}s)")
    return oof, tp, auc


def train_final_lgb(bp):
    log("\nFinal LightGBM (5-fold)...")
    t0 = time.time()
    skf = StratifiedKFold(n_splits=FINAL_FOLDS, shuffle=True, random_state=SEED)
    oof, tp = np.zeros(len(X_all)), np.zeros(len(X_test))
    for i, (tr, va) in enumerate(skf.split(X_all, y_all)):
        m = lgb.LGBMClassifier(
            objective="binary", metric="auc", verbosity=-1,
            seed=SEED, n_estimators=2000, **bp)
        m.fit(X_all[tr], y_all[tr], eval_set=[(X_all[va], y_all[va])],
              callbacks=[lgb.log_evaluation(0), lgb.early_stopping(EARLY_STOP)])
        oof[va] = m.predict_proba(X_all[va])[:, 1]
        tp += m.predict_proba(X_test)[:, 1] / FINAL_FOLDS
        log(f"  Fold {i+1}: AUC={roc_auc_score(y_all[va], oof[va]):.6f} iter={m.best_iteration_}")
    auc = roc_auc_score(y_all, oof)
    log(f"  LGB OOF AUC: {auc:.6f} ({time.time()-t0:.0f}s)")
    return oof, tp, auc


def train_final_cb(bp):
    log("\nFinal CatBoost (5-fold)...")
    t0 = time.time()
    skf = StratifiedKFold(n_splits=FINAL_FOLDS, shuffle=True, random_state=SEED)
    oof, tp = np.zeros(len(X_all)), np.zeros(len(X_test))
    for i, (tr, va) in enumerate(skf.split(X_all, y_all)):
        m = CatBoostClassifier(
            loss_function="Logloss", eval_metric="AUC", random_seed=SEED,
            verbose=0, iterations=2000, early_stopping_rounds=EARLY_STOP, **bp)
        m.fit(X_all[tr], y_all[tr], eval_set=(X_all[va], y_all[va]), verbose=0)
        oof[va] = m.predict_proba(X_all[va])[:, 1]
        tp += m.predict_proba(X_test)[:, 1] / FINAL_FOLDS
        log(f"  Fold {i+1}: AUC={roc_auc_score(y_all[va], oof[va]):.6f} iter={m.best_iteration_}")
    auc = roc_auc_score(y_all, oof)
    log(f"  CB OOF AUC: {auc:.6f} ({time.time()-t0:.0f}s)")
    return oof, tp, auc


# ── Ensemble Weights ───────────────────────────────────────────────────────────

def find_weights(oofs, y_true):
    best_auc, best_w = 0, None
    for w1 in np.linspace(0, 1, 51):
        for w2 in np.linspace(0, 1 - w1, 51):
            w3 = 1 - w1 - w2
            auc = roc_auc_score(y_true, w1*oofs[0] + w2*oofs[1] + w3*oofs[2])
            if auc > best_auc:
                best_auc, best_w = auc, (w1, w2, w3)
    return best_w, best_auc


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    start = time.time()

    # 1. Tune (fast: single train/val split on 80K subsample)
    xgb_bp = tune_xgb()
    lgb_bp = tune_lgb()
    cb_bp = tune_cb()

    # 2. Final models (5-fold on full 630K)
    xgb_oof, xgb_tp, xgb_auc = train_final_xgb(xgb_bp)
    lgb_oof, lgb_tp, lgb_auc = train_final_lgb(lgb_bp)
    cb_oof, cb_tp, cb_auc = train_final_cb(cb_bp)

    # 3. Blend
    log("\nFinding ensemble weights...")
    w, ens_auc = find_weights([xgb_oof, lgb_oof, cb_oof], y_all)
    log(f"  Weights: XGB={w[0]:.3f} LGB={w[1]:.3f} CB={w[2]:.3f}")
    log(f"  Ensemble OOF AUC: {ens_auc:.6f}")

    # 4. Submit
    preds = w[0]*xgb_tp + w[1]*lgb_tp + w[2]*cb_tp
    sub = pd.DataFrame({"id": test["id"], "Heart Disease": preds})
    sub.to_csv("submission.csv", index=False)
    log(f"\nSubmission saved! Preview:")
    log(sub.head(10).to_string())

    elapsed = time.time() - start
    log(f"\n{'='*60}")
    log(f"DONE in {elapsed/60:.1f} min")
    log(f"{'='*60}")
    log(f"  XGB  OOF AUC: {xgb_auc:.6f}")
    log(f"  LGB  OOF AUC: {lgb_auc:.6f}")
    log(f"  CB   OOF AUC: {cb_auc:.6f}")
    log(f"  ENS  OOF AUC: {ens_auc:.6f}")
