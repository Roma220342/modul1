"""
pipeline.py  –  Variant 04
Task   : regression
Feature: save residuals plot (matplotlib) → artifacts/reports/residuals.png
"""

import json
import platform
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — works without a display
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import Config
from .logger import setup_logger
from .io import ensure_dirs, load_csv, save_csv
from .preprocess import build_preprocessor
from .train import build_model
from .evaluate import evaluate


# ──────────────────────────────────────────────────────────────────────────────
# VARIANT 04 FEATURE
# ──────────────────────────────────────────────────────────────────────────────

def save_residuals_plot(y_true, y_pred, output_path: str) -> None:
    """
    Build and save a 2-panel residuals figure:
      Left  — Residuals vs Predicted  (scatter + zero-line)
      Right — Distribution of residuals  (histogram + KDE)
    """
    residuals = np.array(y_true) - np.array(y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Residuals Analysis (Variant 04)", fontsize=14, fontweight="bold")

    # --- left panel: residuals vs predicted ---
    ax = axes[0]
    ax.scatter(y_pred, residuals, alpha=0.45, s=20, color="steelblue", edgecolors="none")
    ax.axhline(0, color="red", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Predicted values")
    ax.set_ylabel("Residuals  (y_true − y_pred)")
    ax.set_title("Residuals vs Predicted")
    ax.grid(True, alpha=0.3)

    # --- right panel: residual distribution ---
    ax2 = axes[1]
    ax2.hist(residuals, bins=30, color="steelblue", edgecolor="white", alpha=0.8, density=True)
    # overlay a simple Gaussian KDE
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(residuals)
    x_range = np.linspace(residuals.min(), residuals.max(), 300)
    ax2.plot(x_range, kde(x_range), color="red", linewidth=2, label="KDE")
    ax2.axvline(0, color="black", linewidth=1.2, linestyle="--")
    ax2.set_xlabel("Residual value")
    ax2.set_ylabel("Density")
    ax2.set_title("Distribution of Residuals")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline(config_path: str) -> None:
    cfg = Config.load(config_path)

    seed = int(cfg.get("project", "seed", default=42))
    np.random.seed(seed)

    run_id_mode = cfg.get("project", "run_id_mode", default="timestamp")
    run_id = cfg.get("project", "run_id", default="run_local")
    if run_id_mode == "timestamp":
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    artifacts_dir = cfg.get("output", "artifacts_dir", default="artifacts")
    logs_dir      = cfg.get("output", "logs_dir",      default="logs")

    run_dir = Path(artifacts_dir) / f"run_{run_id}"
    ensure_dirs(
        str(run_dir / "models"),
        str(run_dir / "predictions"),
        str(run_dir / "metrics"),
        str(run_dir / "reports"),
        logs_dir,
    )

    logger, log_file = setup_logger(logs_dir, run_id)
    logger.info("=" * 60)
    logger.info(f"Run ID  : {run_id}")
    logger.info(f"Python  : {platform.python_version()} | {platform.platform()}")
    logger.info(f"Config  : {config_path}")
    logger.info(f"Log     : {log_file}")

    # ── read config ─────────────────────────────────────────────────────────
    input_csv  = cfg.get("data", "input_csv")
    target     = cfg.get("data", "target")
    num_cols   = cfg.get("data", "num_cols",  default=[])
    cat_cols   = cfg.get("data", "cat_cols",  default=[])
    test_size  = float(cfg.get("data", "test_size", default=0.2))
    task       = cfg.get("model", "task")
    model_name = cfg.get("model", "name")
    params     = cfg.get("model", "params", default={}) or {}
    params["seed"] = seed

    logger.info(f"Seed    : {seed}")
    logger.info(f"Task    : {task} | Model: {model_name}")
    logger.info(f"Target  : {target}")

    # ── load ─────────────────────────────────────────────────────────────────
    logger.info("STAGE load")
    df = load_csv(input_csv)
    logger.info(f"Loaded  : {df.shape[0]} rows × {df.shape[1]} cols from '{input_csv}'")
    before = len(df)
    df = df.drop_duplicates().copy()
    logger.info(f"Deduplication: {before} → {len(df)} rows")

    # ── validate columns ─────────────────────────────────────────────────────
    needed  = set([target] + num_cols + cat_cols)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    # ── split ─────────────────────────────────────────────────────────────────
    logger.info("STAGE split")
    X = df[num_cols + cat_cols].copy()
    y = df[target].copy()

    strat = y if task == "classification" and y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=strat
    )
    logger.info(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    # ── preprocess + train ───────────────────────────────────────────────────
    logger.info("STAGE train")
    pre   = build_preprocessor(num_cols, cat_cols)
    model = build_model(task, model_name, params)
    pipe  = Pipeline([("preprocess", pre), ("model", model)])
    pipe.fit(X_train, y_train)
    logger.info("Model trained.")

    # ── evaluate ─────────────────────────────────────────────────────────────
    logger.info("STAGE evaluate")
    y_pred  = pipe.predict(X_test)
    y_proba = None
    if task == "classification" and hasattr(pipe.named_steps["model"], "predict_proba"):
        y_proba = pipe.predict_proba(X_test)[:, 1]

    metrics = evaluate(task, y_test, y_pred, y_proba)
    logger.info(f"Metrics : {metrics}")

    # ── VARIANT 04 FEATURE ───────────────────────────────────────────────────
    logger.info("STAGE residuals plot  [Variant 04 feature]")
    residuals_path = str(run_dir / "reports" / "residuals.png")
    save_residuals_plot(y_test.values, y_pred, residuals_path)
    logger.info(f"Residuals plot saved → {residuals_path}")

    # ── save model ────────────────────────────────────────────────────────────
    model_path = run_dir / "models" / "model.joblib"
    joblib.dump(pipe, model_path)
    logger.info(f"Model saved → {model_path}")

    # ── save metrics ─────────────────────────────────────────────────────────
    metrics_path = run_dir / "metrics" / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Metrics saved → {metrics_path}")

    # ── save predictions ──────────────────────────────────────────────────────
    pred_df = X_test.copy()
    pred_df["y_true"] = y_test.values
    pred_df["y_pred"] = y_pred
    pred_csv = str(run_dir / "predictions" / "predictions.csv")
    save_csv(pred_df, pred_csv)
    logger.info(f"Predictions saved → {pred_csv}")

    # ── save report ───────────────────────────────────────────────────────────
    residuals = y_test.values - y_pred
    report_lines = [
        f"# Report: run_{run_id}",
        "",
        "## Project info",
        f"- Input      : {input_csv}",
        f"- Task       : {task}",
        f"- Target     : {target}",
        f"- Num cols   : {num_cols}",
        f"- Cat cols   : {cat_cols}",
        f"- Model      : {model_name}",
        f"- Seed       : {seed}",
        f"- Test size  : {test_size}",
        "",
        "## Metrics",
        *[f"- {k}: {v:.4f}" for k, v in metrics.items()],
        "",
        "## Residuals summary (Variant 04 feature)",
        f"- mean residual : {residuals.mean():.2f}",
        f"- std residual  : {residuals.std():.2f}",
        f"- min residual  : {residuals.min():.2f}",
        f"- max residual  : {residuals.max():.2f}",
        f"- Plot saved    : {residuals_path}",
        "",
        "## Artifacts",
        f"- model.joblib   : {model_path}",
        f"- metrics.json   : {metrics_path}",
        f"- predictions.csv: {pred_csv}",
        f"- residuals.png  : {residuals_path}",
        "",
        "## Notes (fill by student)",
        "- Data quality, assumptions, and next steps.",
    ]
    report_path = run_dir / "reports" / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    logger.info(f"Report saved → {report_path}")

    # ── save config snapshot ──────────────────────────────────────────────────
    (run_dir / "reports" / "config_snapshot.yaml").write_text(
        Path(config_path).read_text(encoding="utf-8"), encoding="utf-8"
    )

    logger.info(f"All artifacts in: {run_dir}")
    logger.info("=" * 60)
