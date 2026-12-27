import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import model_probe as model


ROOT = Path(__file__).resolve().parent
OUTPUT = Path(
    r"C:\Users\1\Documents\Codex\2026-10-12\zhe\outputs\Titanic_LogReg"
)
SEED = model.SEED
REGULARIZATION_GRID = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
VARIANTS = ["base", "interactions", "deck", "combined"]
OPTIMIZERS = [
    ("batch", 0.2),
    ("stochastic", 0.004),
    ("mini_batch", 0.02),
]
EPOCHS = 500
DECAY = 0.02
COMPARISON_LEARNING_RATE = 0.2
COMPARISON_DECAY = 0.0
COMPARISON_BATCH_SIZE = 32


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def json_records(frame):
    return json_safe(frame.astype(object).where(pd.notna(frame), None).to_dict("records"))


def stratified_holdout(y, fraction=0.2, seed=SEED):
    rng = np.random.default_rng(seed)
    train, valid = [], []
    for label in np.unique(y):
        indexes = rng.permutation(np.flatnonzero(y == label))
        cut = int(round(len(indexes) * (1 - fraction)))
        train.extend(indexes[:cut])
        valid.extend(indexes[cut:])
    return np.array(sorted(train)), np.array(sorted(valid))


def fit_score(train_raw, y_train, valid_raw, y_valid, variant, reg, method, rate, decay):
    prep = model.Preprocessor(variant).fit(train_raw)
    x_train, _ = prep.transform(train_raw)
    x_valid, _ = prep.transform(valid_raw)
    w, b, _, _ = model.train_gd(
        x_train,
        y_train,
        method,
        reg,
        epochs=EPOCHS,
        seed=SEED,
        learning_rate=rate,
        decay=decay,
    )
    probability = model.sigmoid(x_valid @ w + b)
    return probability


def cv_grid(raw, y, folds, variants, regs, method="batch", rate=0.2, decay=0.01):
    results = []
    for variant in variants:
        for reg in regs:
            accuracy, logloss = [], []
            for valid in folds:
                train = np.setdiff1d(np.arange(len(y)), valid)
                probability = fit_score(
                    raw.iloc[train],
                    y[train],
                    raw.iloc[valid],
                    y[valid],
                    variant,
                    reg,
                    method,
                    rate,
                    decay,
                )
                scores = model.metrics(y[valid], probability)
                accuracy.append(scores["accuracy"])
                logloss.append(scores["logloss"])
            results.append(
                {
                    "Feature set": variant,
                    "L2 lambda": reg,
                    "Mean accuracy": float(np.mean(accuracy)),
                    "Accuracy SD": float(np.std(accuracy)),
                    "Mean log loss": float(np.mean(logloss)),
                }
            )
    return sorted(
        results, key=lambda row: (-row["Mean accuracy"], row["Mean log loss"])
    )


def optimizer_cv(raw, y, folds, variant, reg):
    results = []
    for method, rate in OPTIMIZERS:
        accuracy, logloss = [], []
        for valid in folds:
            train = np.setdiff1d(np.arange(len(y)), valid)
            probability = fit_score(
                raw.iloc[train],
                y[train],
                raw.iloc[valid],
                y[valid],
                variant,
                reg,
                method,
                rate,
                DECAY,
            )
            scores = model.metrics(y[valid], probability)
            accuracy.append(scores["accuracy"])
            logloss.append(scores["logloss"])
        results.append(
            {
                "Optimizer": method,
                "Learning rate": rate,
                "Mean accuracy": float(np.mean(accuracy)),
                "Accuracy SD": float(np.std(accuracy)),
                "Mean log loss": float(np.mean(logloss)),
            }
        )
    return results


def oof_probabilities(raw, y, folds, variant, reg, method, rate):
    probability = np.zeros(len(y), dtype=float)
    for valid in folds:
        train = np.setdiff1d(np.arange(len(y)), valid)
        probability[valid] = fit_score(
            raw.iloc[train],
            y[train],
            raw.iloc[valid],
            y[valid],
            variant,
            reg,
            method,
            rate,
            DECAY,
        )
    return probability


def common_rate_oof_probabilities(raw, y, folds, variant, reg):
    probabilities = {}
    for method, _ in OPTIMIZERS:
        probability = np.zeros(len(y), dtype=float)
        for valid in folds:
            train = np.setdiff1d(np.arange(len(y)), valid)
            probability[valid] = fit_score(
                raw.iloc[train],
                y[train],
                raw.iloc[valid],
                y[valid],
                variant,
                reg,
                method,
                COMPARISON_LEARNING_RATE,
                COMPARISON_DECAY,
            )
        probabilities[method] = probability
    return probabilities


def choose_threshold(y, probability):
    rows = []
    for threshold in np.round(np.arange(0.35, 0.601, 0.01), 2):
        scores = model.metrics(y, probability, float(threshold))
        rows.append(
            {
                "Threshold": float(threshold),
                "Accuracy": scores["accuracy"],
                "Precision": scores["precision"],
                "Recall": scores["recall"],
                "F1": scores["f1"],
            }
        )
    best = sorted(
        rows,
        key=lambda row: (
            -row["Accuracy"],
            -row["F1"],
            abs(row["Threshold"] - 0.5),
        ),
    )[0]
    return best, rows


def cleaning_audit(raw, name):
    data = model.normalize(raw)
    rows = []
    changed = np.zeros(len(raw), dtype=bool)

    def add(field, issue, affected, action, changed_rows=None):
        affected = int(affected)
        rows.append(
            {
                "Dataset": name,
                "Field": field,
                "Issue": issue,
                "Affected cells": affected,
                "Treatment": action,
            }
        )
        if changed_rows is not None:
            changed[:] |= np.asarray(changed_rows, dtype=bool)

    pclass_text = raw["Pclass"].astype("string").str.strip().str.casefold()
    pclass_alias = pclass_text.isin(["first", "second", "third"])
    pclass_invalid = data["Pclass"].isna()
    add(
        "Pclass",
        "等级文字别名或超出 1-3",
        pclass_alias.sum() + pclass_invalid.sum(),
        "First/Second/Third 映射为 1/2/3；其他值转缺失后用训练众数",
        pclass_alias | pclass_invalid,
    )

    sex_original = raw["Sex"].astype("string")
    sex_changed = sex_original.ne(data["Sex"]).fillna(True)
    add(
        "Sex",
        "大小写、空格或男女别名",
        sex_changed.sum(),
        "去空格并统一 male/man/M 与 female/woman/F",
        sex_changed,
    )

    age_raw = pd.to_numeric(raw["Age"], errors="coerce")
    age_invalid = age_raw.notna() & data["Age"].isna()
    age_missing = raw["Age"].isna()
    add(
        "Age",
        "缺失或超出 0-100 岁",
        age_missing.sum() + age_invalid.sum(),
        "异常先转缺失；按舱位等级×性别中位数填补，缺组时用全局中位数",
        age_missing | age_invalid,
    )

    for field in ["SibSp", "Parch"]:
        raw_numeric = pd.to_numeric(raw[field], errors="coerce")
        invalid = raw_numeric.notna() & data[field].isna()
        missing = raw[field].isna() | raw_numeric.isna()
        add(
            field,
            "缺失、负数或大于 10",
            (invalid | missing).sum(),
            "异常先转缺失，再用训练集中位数填补",
            invalid | missing,
        )

    fare_raw = pd.to_numeric(raw["Fare"], errors="coerce")
    fare_invalid = fare_raw.notna() & data["Fare"].isna()
    fare_missing = raw["Fare"].isna() | fare_raw.isna()
    add(
        "Fare",
        "缺失、负数或大于 1000",
        (fare_invalid | fare_missing).sum(),
        "异常先转缺失；按舱位等级中位数填补，缺组时用全局中位数",
        fare_invalid | fare_missing,
    )

    cabin_raw = raw["Cabin"].astype("string")
    cabin_changed = cabin_raw.ne(data["Cabin"]).fillna(True)
    add(
        "Cabin",
        "空值、UNKNOWN 标记或格式不统一",
        cabin_changed.sum(),
        "去空格并统一大写；无舱位信息记为 Unknown",
        cabin_changed,
    )

    embarked_raw = raw["Embarked"].astype("string")
    embarked_changed = embarked_raw.ne(data["Embarked"]).fillna(True)
    add(
        "Embarked",
        "港口别名、非法代码或缺失",
        embarked_changed.sum(),
        "港口名称统一为 S/C/Q；其他值用训练众数填补",
        embarked_changed,
    )

    for row in rows:
        row["Dataset"] = name
    return rows, int(changed.sum())


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    train = model.TRAIN.copy()
    test = model.TEST.copy()
    y = train["Survived"].to_numpy(dtype=int)
    raw_train = train.drop(columns="Survived")
    feature_columns = list(raw_train.columns)

    # Reserve a final holdout before all tuning used for the algorithm comparison.
    train_index, valid_index = stratified_holdout(y)
    outer_train = raw_train.iloc[train_index]
    y_outer_train = y[train_index]
    outer_valid = raw_train.iloc[valid_index]
    y_outer_valid = y[valid_index]
    inner_folds = model.make_folds(y_outer_train, k=4, seed=SEED)

    inner_grid = cv_grid(
        outer_train,
        y_outer_train,
        inner_folds,
        VARIANTS,
        REGULARIZATION_GRID,
        method="batch",
        rate=0.2,
        decay=0.01,
    )
    holdout_variant = inner_grid[0]["Feature set"]
    holdout_reg = inner_grid[0]["L2 lambda"]
    inner_optimizer_results = optimizer_cv(
        outer_train, y_outer_train, inner_folds, holdout_variant, holdout_reg
    )
    holdout_optimizer = sorted(
        inner_optimizer_results,
        key=lambda row: (-row["Mean accuracy"], row["Mean log loss"]),
    )[0]["Optimizer"]
    comparison_oof_by_method = common_rate_oof_probabilities(
        outer_train,
        y_outer_train,
        inner_folds,
        holdout_variant,
        holdout_reg,
    )
    inner_comparison_oof = np.mean(
        np.vstack(list(comparison_oof_by_method.values())), axis=0
    )
    holdout_threshold, inner_threshold_grid = choose_threshold(
        y_outer_train, inner_comparison_oof
    )
    comparison_threshold = holdout_threshold["Threshold"]

    holdout_prep = model.Preprocessor(holdout_variant).fit(outer_train)
    x_outer_train, _ = holdout_prep.transform(outer_train)
    x_outer_valid, _ = holdout_prep.transform(outer_valid)
    holdout_metrics = []
    loss_histories = {}
    for method, _ in OPTIMIZERS:
        rate = COMPARISON_LEARNING_RATE
        w, b, train_loss, valid_loss = model.train_gd(
            x_outer_train,
            y_outer_train,
            method,
            holdout_reg,
            epochs=EPOCHS,
            seed=SEED,
            learning_rate=rate,
            batch_size=COMPARISON_BATCH_SIZE,
            decay=COMPARISON_DECAY,
            eval_data=(x_outer_valid, y_outer_valid),
        )
        probability = model.sigmoid(x_outer_valid @ w + b)
        scores_050 = model.metrics(y_outer_valid, probability, 0.5)
        scores_selected = model.metrics(
            y_outer_valid, probability, comparison_threshold
        )
        holdout_metrics.append(
            {
                "Optimizer": method,
                "Learning rate": rate,
                "Epochs": EPOCHS,
                "Batch size": 1
                if method == "stochastic"
                else (
                    len(y_outer_train)
                    if method == "batch"
                    else COMPARISON_BATCH_SIZE
                ),
                "Updates per epoch": 1
                if method == "batch"
                else len(range(0, len(y_outer_train), COMPARISON_BATCH_SIZE))
                if method == "mini_batch"
                else len(y_outer_train),
                "Final batch size": 1
                if method == "batch"
                else 1
                if method == "stochastic"
                else len(y_outer_train) % COMPARISON_BATCH_SIZE
                or COMPARISON_BATCH_SIZE,
                "Initialization": "All weights and bias = 0",
                "Shuffle seed": SEED,
                "Learning rate schedule": "Constant 0.20; no decay",
                "Train objective at epoch 0": float(train_loss[0]),
                "Train objective at final epoch": float(train_loss[-1]),
                "Validation objective at final epoch": float(valid_loss[-1]),
                "Train objective min": float(train_loss.min()),
                "Train objective max": float(train_loss.max()),
                "Train objective increases": int(
                    np.sum(np.diff(train_loss) > 1e-10)
                ),
                "Validation objective increases": int(
                    np.sum(np.diff(valid_loss) > 1e-10)
                ),
                "Validation log loss": scores_050["logloss"],
                "Validation AUC": model.auc_score(y_outer_valid, probability),
                "Accuracy at 0.50": scores_050["accuracy"],
                "Accuracy at tuned threshold": scores_selected["accuracy"],
                "Precision at tuned threshold": scores_selected["precision"],
                "Recall at tuned threshold": scores_selected["recall"],
                "F1 at tuned threshold": scores_selected["f1"],
                "True positives": scores_selected["tp"],
                "False positives": scores_selected["fp"],
                "True negatives": scores_selected["tn"],
                "False negatives": scores_selected["fn"],
            }
        )
        loss_histories[method] = {
            "train": train_loss.tolist(),
            "validation": valid_loss.tolist(),
        }

    # Use all labeled rows for the final configuration search.
    full_folds = model.make_folds(y, k=5, seed=SEED)
    full_grid = cv_grid(
        raw_train,
        y,
        full_folds,
        VARIANTS,
        REGULARIZATION_GRID,
        method="batch",
        rate=0.2,
        decay=0.01,
    )
    final_variant = full_grid[0]["Feature set"]
    final_reg = full_grid[0]["L2 lambda"]
    full_optimizer_results = optimizer_cv(
        raw_train, y, full_folds, final_variant, final_reg
    )
    final_optimizer = sorted(
        full_optimizer_results,
        key=lambda row: (-row["Mean accuracy"], row["Mean log loss"]),
    )[0]["Optimizer"]
    final_rate = dict(OPTIMIZERS)[final_optimizer]
    final_oof = oof_probabilities(
        raw_train,
        y,
        full_folds,
        final_variant,
        final_reg,
        final_optimizer,
        final_rate,
    )
    final_threshold, final_threshold_grid = choose_threshold(y, final_oof)

    final_prep = model.Preprocessor(final_variant).fit(raw_train)
    x_full, clean_train_features = final_prep.transform(raw_train)
    x_test, clean_test_features = final_prep.transform(test)
    final_w, final_b, final_train_loss, _ = model.train_gd(
        x_full,
        y,
        final_optimizer,
        final_reg,
        epochs=EPOCHS,
        seed=SEED,
        learning_rate=final_rate,
        decay=DECAY,
    )
    test_probability = model.sigmoid(x_test @ final_w + final_b)
    test_prediction = (test_probability >= final_threshold["Threshold"]).astype(int)

    clean_train = clean_train_features[feature_columns].copy()
    clean_train.insert(0, "Survived", y)
    clean_test = clean_test_features[feature_columns].copy()
    clean_train.to_csv(OUTPUT / "cleaned_train.csv", index=False, encoding="utf-8-sig")
    clean_test.to_csv(OUTPUT / "cleaned_test.csv", index=False, encoding="utf-8-sig")
    (OUTPUT / "submit.txt").write_text(
        "\n".join(str(int(value)) for value in test_prediction) + "\n",
        encoding="ascii",
    )

    prediction_table = pd.DataFrame(
        {
            "Test row": np.arange(1, len(test) + 1),
            "Survival probability": test_probability,
            "Predicted Survived": test_prediction,
        }
    )
    prediction_table.to_csv(
        OUTPUT / "predictions.csv", index=False, encoding="utf-8-sig"
    )

    loss_rows = []
    for epoch in range(EPOCHS + 1):
        loss_rows.append(
            {
                "Epoch": epoch,
                "BGD train": loss_histories["batch"]["train"][epoch],
                "SGD train": loss_histories["stochastic"]["train"][epoch],
                "Mini-batch train": loss_histories["mini_batch"]["train"][epoch],
                "BGD validation": loss_histories["batch"]["validation"][epoch],
                "SGD validation": loss_histories["stochastic"]["validation"][epoch],
                "Mini-batch validation": loss_histories["mini_batch"]["validation"][epoch],
            }
        )
    loss_frame = pd.DataFrame(loss_rows)
    loss_frame.to_csv(OUTPUT / "loss_curve.csv", index=False, encoding="utf-8-sig")

    audit_train, changed_train = cleaning_audit(raw_train, "训练集")
    audit_test, changed_test = cleaning_audit(test, "测试集")
    audit_rows = audit_train + audit_test
    audit_frame = pd.DataFrame(audit_rows)
    audit_frame.to_csv(
        OUTPUT / "cleaning_log.csv", index=False, encoding="utf-8-sig"
    )

    feature_columns_for_dupes = list(raw_train.columns)
    profile_groups = (
        train.groupby(feature_columns_for_dupes, dropna=False)["Survived"]
        .agg(["size", "nunique"])
        .reset_index(drop=True)
    )
    duplicate_info = {
        "Exact full-row duplicate excess": int(train.duplicated().sum()),
        "Repeated feature-profile groups": int((profile_groups["size"] > 1).sum()),
        "Feature-profile duplicate excess": int(
            (profile_groups["size"] - 1).clip(lower=0).sum()
        ),
        "Conflicting-label feature-profile groups": int(
            ((profile_groups["size"] > 1) & (profile_groups["nunique"] > 1)).sum()
        ),
        "Training rows with any cleaning action": changed_train,
        "Test rows with any cleaning action": changed_test,
    }

    full_grid_frame = pd.DataFrame(full_grid)
    full_grid_frame.to_csv(
        OUTPUT / "cv_model_selection.csv", index=False, encoding="utf-8-sig"
    )
    full_optimizer_frame = pd.DataFrame(full_optimizer_results)
    full_optimizer_frame.to_csv(
        OUTPUT / "cv_optimizer_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    holdout_metric_frame = pd.DataFrame(holdout_metrics)
    holdout_metric_frame.to_csv(
        OUTPUT / "holdout_optimizer_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    threshold_frame = pd.DataFrame(final_threshold_grid)
    threshold_frame.to_csv(
        OUTPUT / "threshold_oof.csv", index=False, encoding="utf-8-sig"
    )

    target_counts = train["Survived"].value_counts().sort_index()
    full_best_optimizer = next(
        row for row in full_optimizer_results if row["Optimizer"] == final_optimizer
    )
    holdout_best = next(
        row for row in holdout_metrics if row["Optimizer"] == holdout_optimizer
    )
    summary = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_columns": list(train.columns),
        "test_columns": list(test.columns),
        "target_counts": {
            "0": int(target_counts.get(0, 0)),
            "1": int(target_counts.get(1, 0)),
        },
        "duplicates": duplicate_info,
        "final_model": {
            "feature_set": final_variant,
            "regularization": float(final_reg),
            "optimizer": final_optimizer,
            "learning_rate": float(final_rate),
            "epochs": EPOCHS,
            "decay": DECAY,
            "threshold": final_threshold["Threshold"],
            "threshold_oof_accuracy": final_threshold["Accuracy"],
            "threshold_oof_f1": final_threshold["F1"],
            "cv_accuracy": full_best_optimizer["Mean accuracy"],
            "cv_accuracy_sd": full_best_optimizer["Accuracy SD"],
            "cv_logloss": full_best_optimizer["Mean log loss"],
            "training_objective_start": float(final_train_loss[0]),
            "training_objective_end": float(final_train_loss[-1]),
        },
        "holdout": {
            "train_rows": int(len(train_index)),
            "validation_rows": int(len(valid_index)),
            "inner_feature_set": holdout_variant,
            "inner_regularization": float(holdout_reg),
            "inner_optimizer": holdout_optimizer,
            "inner_optimizer_cv": inner_optimizer_results,
            "threshold": comparison_threshold,
            "threshold_inner_oof_accuracy": holdout_threshold["Accuracy"],
            "threshold_selection": "OOF probabilities averaged across all three methods using the common fixed-rate protocol",
            "comparison_protocol": {
                "train_rows": int(len(y_outer_train)),
                "validation_rows": int(len(y_outer_valid)),
                "epochs": EPOCHS,
                "learning_rate": COMPARISON_LEARNING_RATE,
                "learning_rate_schedule": "constant",
                "learning_rate_decay": COMPARISON_DECAY,
                "regularization": float(holdout_reg),
                "feature_set": holdout_variant,
                "initialization": "all weights and bias equal zero",
                "seed": SEED,
                "batch_sizes": {
                    "batch": int(len(y_outer_train)),
                    "stochastic": 1,
                    "mini_batch": COMPARISON_BATCH_SIZE,
                },
                "mini_batch_updates_per_epoch": int(
                    len(range(0, len(y_outer_train), COMPARISON_BATCH_SIZE))
                ),
                "mini_batch_final_batch_size": int(
                    len(y_outer_train) % COMPARISON_BATCH_SIZE
                    or COMPARISON_BATCH_SIZE
                ),
                "loss_evaluation": "same full-dataset regularized binary cross-entropy on training and validation sets after every epoch",
                "smoothing": "none; raw epoch losses are retained",
                "stochastic_noise_note": "SGD and mini-batch epoch losses may increase because each update uses only a subset; this behavior is not smoothed away.",
            },
            "selected_metrics": holdout_best,
            "all_optimizer_metrics": holdout_metrics,
        },
        "full_cv_grid": full_grid,
        "full_optimizer_cv": full_optimizer_results,
        "final_threshold_grid": final_threshold_grid,
        "cleaning_log": audit_rows,
        "test_predictions": {
            "class_0": int(np.sum(test_prediction == 0)),
            "class_1": int(np.sum(test_prediction == 1)),
            "probability_quantiles": {
                str(q): float(np.quantile(test_probability, q))
                for q in [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
            },
        },
        "loss_history": loss_histories,
    }
    summary = json_safe(summary)
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    workbook_data = {
        "summary": summary,
        "clean_train_headers": list(clean_train.columns),
        "clean_train_rows": json_records(clean_train),
        "clean_test_headers": list(clean_test.columns),
        "clean_test_rows": json_records(clean_test),
        "cleaning_log": audit_rows,
        "full_cv_grid": full_grid,
        "full_optimizer_cv": full_optimizer_results,
        "holdout_metrics": holdout_metrics,
        "holdout_optimizer_comparison": json_records(holdout_metric_frame),
        "holdout_inner_optimizer_cv": inner_optimizer_results,
        "comparison_protocol": summary["holdout"]["comparison_protocol"],
        "comparison_threshold_rows": inner_threshold_grid,
        "loss_rows": loss_rows,
        "predictions": json_records(prediction_table),
    }
    (ROOT / "workbook_data.json").write_text(
        json.dumps(workbook_data, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    final_model = summary["final_model"]
    holdout = summary["holdout"]
    selected_holdout = holdout["selected_metrics"]
    cleaning_lines = [
        [
            row["Dataset"],
            row["Field"],
            row["Issue"],
            row["Affected cells"],
            row["Treatment"],
        ]
        for row in audit_rows
    ]
    holdout_lines = []
    for row in holdout_metrics:
        holdout_lines.append(
            [
                row["Optimizer"],
                f"{row['Accuracy at 0.50']:.1%}",
                f"{row['Accuracy at tuned threshold']:.1%}",
                f"{row['Validation log loss']:.4f}",
                f"{row['Validation AUC']:.4f}",
                f"{row['Precision at tuned threshold']:.1%}",
                f"{row['Recall at tuned threshold']:.1%}",
                f"{row['F1 at tuned threshold']:.1%}",
            ]
        )
    report = f"""# Titanic 生存预测：数据清洗与逻辑回归

## 任务与数据

训练集有 {len(train)} 位乘客、{len(train.columns)} 列，第一列 `Survived` 为标签；测试集有 {len(test)} 位乘客、{len(test.columns)} 个特征，没有真实标签。训练标签分布为未生还 {target_counts.get(0, 0)} 人、生还 {target_counts.get(1, 0)} 人。两份数据没有 PassengerId、姓名或船票号，因此提交结果严格沿用测试集原始行顺序。

## 数据质量审计与清洗

清洗只对有明确规则的异常值和类别编码进行修正。年龄设为 0 至 100 岁、亲属人数设为 0 至 10 人、票价设为 0 至 1000 的可接受范围；超界值先转为缺失，再按训练数据填补。舱位等级仅接受 1、2、3；`First/Second/Third` 映射为相应数字。性别别名统一为 `male/female`，登船港口统一为 `S/C/Q`。

{markdown_table(["数据集", "字段", "发现", "单元格数", "处理"], cleaning_lines)}

`Age` 缺失值按训练折中的“舱位等级 × 性别”中位数填补，找不到组合时退回训练折全局中位数。`Fare` 按舱位等级中位数填补，再退回全局中位数。`SibSp`、`Parch` 用训练折中位数填补。`Pclass`、`Sex` 和 `Embarked` 的未知值使用训练折众数。缺失舱位记作 `Unknown`。输出清洗表仍保留源表列名、列顺序和乘客行数。

清洗至少一项的乘客：训练集 {changed_train} 人，测试集 {changed_test} 人。这里包含对空值的显式填补，不代表这些乘客整行无效。

训练集有 {duplicate_info["Exact full-row duplicate excess"]} 条完整重复的多余记录；按特征组合看有 {duplicate_info["Repeated feature-profile groups"]} 组重复画像，其中 {duplicate_info["Conflicting-label feature-profile groups"]} 组的标签相反。由于没有乘客 ID，这些行可能是不同乘客拥有相同可观测特征，故全部保留，避免误删真实样本。

## 特征与模型

最终模型在原始清洗特征上构造：

- `Pclass`、`Sex`、`Embarked` 使用独热编码，避免把港口代码误当连续数值。
- `Fare` 使用 `log(1 + Fare)` 压缩长尾；连续数值只用训练折均值和标准差进行 Z-score 标准化。
- 生成 `FamilySize = SibSp + Parch + 1`、`IsAlone`、`IsChild`、`AgeMissing`、`HasCabin`。
- 加入 `Female × Pclass` 和 `Female × IsChild` 交互项，让性别的生还关联可随舱位和年龄段变化。
- 最终全量训练集交叉验证选中的特征方案为 `{final_variant}`，L2 正则强度 λ = {final_model["regularization"]}。

逻辑回归先计算线性得分，再用 Sigmoid 转为生还概率：

`zᵢ = wᵀxᵢ + b`，`pᵢ = 1 / (1 + exp(-zᵢ))`

优化目标为二元交叉熵加 L2 正则：

`J(w,b) = -(1/m) Σ[yᵢ log(pᵢ) + (1-yᵢ) log(1-pᵢ)] + (λ/2) ||w||²`

L2 项抑制小样本下系数过大；偏置 `b` 不参与正则。标签 `Survived` 只用于训练，不进入特征。

## 三种梯度下降

公平对照固定在同一 80% 训练子集和 20% 留出集上。三种方式共用 `{holdout_variant}` 特征、λ = {holdout_reg}、零权重与零偏置初始化、随机种子 `{SEED}`、500 个 epoch，以及**固定学习率 0.20，不做衰减**。每轮训练后都在完整训练集和完整验证集上计算同一个正则化二元交叉熵目标。SGD 和小批量的损失可能因抽样更新而上升，这是算法噪声；曲线不做平滑，也不隐藏上升段。

| 方法 | 每次更新使用的样本 | 每轮更新数 | 参数更新方式 |
|---|---:|---:|---|
| BGD 批量梯度下降 | 全部 {holdout["train_rows"]} 条训练样本 | 1 | 每轮用全体样本求平均梯度，再更新一次 |
| SGD 随机梯度下降 | 每次 1 条，轮内按固定种子打乱 | {holdout["train_rows"]} | 每看一条样本就更新，下降速度快，但 epoch 损失更抖动 |
| Mini-batch 小批量梯度下降 | 每批 32 条，最后一批 {summary["holdout"]["comparison_protocol"]["mini_batch_final_batch_size"]} 条 | {summary["holdout"]["comparison_protocol"]["mini_batch_updates_per_epoch"]} | 每批求平均梯度后更新，兼顾向量化和更新频率 |

三者都使用逻辑回归梯度：权重梯度为 `Xᵀ(p-y)/n + λw`，偏置梯度为 `mean(p-y)`；每次更新为 `参数 ← 参数 - 0.20 × 梯度`。区别只在每次更新抽取多少样本以及每轮更新次数。mini-batch 最后一批不足 32 条时仍按实际批量大小计算平均梯度。

损失曲线保存在工作簿的 `GD Loss` 工作表和独立图片中，共 501 个点（初始化时 epoch 0，加上 500 次训练后）。图中是每轮完整数据集目标损失，不是 SGD 某条样本的瞬时损失。验证交叉熵不含 L2 项，表格另列含 L2 项的验证目标，二者定义不同，不应混为一列。

## 验证与模型选择

先按标签分层留出 20%（训练 {holdout["train_rows"]} 条、验证 {holdout["validation_rows"]} 条）。仅在其余 80% 中用四折交叉验证选择特征方案、正则和优化器，再用这部分的折外预测选择分类阈值。由此留出的 20% 没有参与这些选择。

在 80% 训练部分的四折内层交叉验证中，先比较特征方案和正则，再对每种优化器单独使用其学习率配置进行**模型选择**；该调参表与上面的“统一学习率 0.20”算法对照分开呈现。为公平比较三条曲线，分类阈值由三种固定学习率算法在训练部分的折外概率平均值选出，为 {comparison_threshold:.2f}。三种方法在完全相同留出集上的结果：

{markdown_table(["方法", "准确率@0.50", f"准确率@{comparison_threshold:.2f}", "交叉熵", "AUC", "精确率", "召回率", "F1"], holdout_lines)}

优化器模型选择另有独立结果表，记录各方法按其内层交叉验证配置得到的平均准确率和交叉熵。统一学习率实验表则只回答在相同学习率与模型设置下更新方式的差异。准确率表示预测正确比例；精确率表示预测为生还者中实际生还者比例；召回率表示实际生还者中被找回的比例；F1 是精确率与召回率的调和平均；AUC 衡量不同分类阈值下的排序能力。

最终提交模型在全部 {len(train)} 条有标签样本上重新做五折特征与正则搜索，选择 `{final_variant}`、λ = {final_model["regularization"]}、{final_optimizer}。交叉验证平均准确率为 {final_model["cv_accuracy"]:.1%}（标准差 {final_model["cv_accuracy_sd"]:.1%}），平均交叉熵为 {final_model["cv_logloss"]:.4f}。最终分类阈值 {final_model["threshold"]:.2f} 来自该配置的训练集折外预测。折外阈值调优值用于训练决策，不是隐藏测试集分数。

## 提交文件与限制

`submit.txt` 含 {len(test)} 行，每行仅有一个 `0` 或 `1`，没有标题行；按测试集行序对应乘客。最终模型预测未生还 {summary["test_predictions"]["class_0"]} 人、生还 {summary["test_predictions"]["class_1"]} 人。

测试集没有真实 `Survived` 标签，因此无法从这两份文件计算测试准确率，也无法预先得知教师平台的得分排名。上面的留出集和交叉验证指标是训练数据上的估计，不应冒充测试集成绩。最终成绩以教师平台评测为准。
"""
    (OUTPUT / "方法说明.md").write_text(report, encoding="utf-8")

    print(f"OUTPUT={OUTPUT}")
    print(f"ROWS train={len(train)} test={len(test)}")
    print(
        "FINAL_MODEL",
        final_variant,
        final_optimizer,
        final_reg,
        final_threshold["Threshold"],
        final_model["cv_accuracy"],
    )
    print("HOLDOUT", holdout_variant, holdout_optimizer, holdout_reg, comparison_threshold)
    print("PREDICTIONS", len(test_prediction), np.bincount(test_prediction, minlength=2).tolist())
    print("FILES", sorted(path.name for path in OUTPUT.iterdir()))


if __name__ == "__main__":
    main()
