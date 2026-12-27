import numpy as np
import pandas as pd
from pathlib import Path


BASE = Path(__file__).resolve().parent
TRAIN = pd.read_csv(BASE / "train_source_copy.csv", encoding="utf-8-sig")
TEST = pd.read_csv(BASE / "test_source_copy.csv", encoding="utf-8-sig")
SEED = 20261012


def normalize(df):
    out = pd.DataFrame(index=df.index)
    pclass = df["Pclass"].astype("string").str.strip().str.casefold()
    pclass_alias = {"first": 1, "second": 2, "third": 3}
    out["Pclass"] = pd.to_numeric(pclass.replace(pclass_alias), errors="coerce")
    out.loc[~out["Pclass"].isin([1, 2, 3]), "Pclass"] = np.nan

    sex = df["Sex"].astype("string").str.strip().str.casefold()
    sex_map = {
        "male": "male",
        "m": "male",
        "man": "male",
        "female": "female",
        "f": "female",
        "woman": "female",
    }
    out["Sex"] = sex.map(sex_map)

    for column, low, high in [
        ("Age", 0, 100),
        ("SibSp", 0, 10),
        ("Parch", 0, 10),
        ("Fare", 0, 1000),
    ]:
        value = pd.to_numeric(df[column], errors="coerce")
        out[column] = value.where(value.between(low, high))

    cabin = df["Cabin"].astype("string").str.strip().str.upper()
    cabin = cabin.replace(
        {"": pd.NA, "UNKNOWN": pd.NA, "N/A": pd.NA, "NONE": pd.NA, "NULL": pd.NA}
    )
    out["Cabin"] = cabin

    embarked = df["Embarked"].astype("string").str.strip().str.casefold()
    embarked_map = {
        "s": "S",
        "southampton": "S",
        "c": "C",
        "cherbourg": "C",
        "q": "Q",
        "queenstown": "Q",
    }
    out["Embarked"] = embarked.map(embarked_map)
    return out


class Preprocessor:
    def __init__(self, variant="base"):
        self.variant = variant

    def fit(self, raw):
        data = normalize(raw)
        self.pclass_mode = int(data["Pclass"].mode().iloc[0])
        self.sex_mode = data["Sex"].mode().iloc[0]
        self.embarked_mode = data["Embarked"].mode().iloc[0]
        self.age_median = float(data["Age"].median())
        self.age_by_group = (
            data.dropna(subset=["Age"])
            .groupby(["Pclass", "Sex"], observed=True)["Age"]
            .median()
            .to_dict()
        )
        self.fare_median = float(data["Fare"].median())
        self.fare_by_class = (
            data.dropna(subset=["Fare"])
            .groupby("Pclass", observed=True)["Fare"]
            .median()
            .to_dict()
        )
        self.sibsp_median = float(data["SibSp"].median())
        self.parch_median = float(data["Parch"].median())

        filled = self._impute(data)
        raw_features = self._features(filled, self.variant)
        self.numeric_names = ["Age", "SibSp", "Parch", "FamilySize", "LogFare"]
        self.numeric_names = [
            name for name in self.numeric_names if name in raw_features.columns
        ]
        self.numeric_mean = raw_features[self.numeric_names].mean(axis=0)
        self.numeric_std = raw_features[self.numeric_names].std(axis=0, ddof=0)
        self.numeric_std[self.numeric_std == 0] = 1.0
        return self

    def _impute(self, data):
        out = data.copy()
        out["AgeMissing"] = out["Age"].isna().astype(float)
        out["HasCabin"] = out["Cabin"].notna().astype(float)
        out["Pclass"] = out["Pclass"].fillna(self.pclass_mode).astype(int)
        out["Sex"] = out["Sex"].fillna(self.sex_mode)
        out["Embarked"] = out["Embarked"].fillna(self.embarked_mode)

        group_age = [
            self.age_by_group.get((row.Pclass, row.Sex), self.age_median)
            for row in out[["Pclass", "Sex"]].itertuples(index=False)
        ]
        out["Age"] = out["Age"].fillna(pd.Series(group_age, index=out.index))

        fare_fill = [
            self.fare_by_class.get(row.Pclass, self.fare_median)
            for row in out[["Pclass"]].itertuples(index=False)
        ]
        out["Fare"] = out["Fare"].fillna(pd.Series(fare_fill, index=out.index))
        out["SibSp"] = out["SibSp"].fillna(self.sibsp_median)
        out["Parch"] = out["Parch"].fillna(self.parch_median)
        out["Cabin"] = out["Cabin"].fillna("Unknown")
        return out

    @staticmethod
    def _features(data, variant="base"):
        features = pd.DataFrame(index=data.index)
        features["Pclass1"] = (data["Pclass"] == 1).astype(float)
        features["Pclass2"] = (data["Pclass"] == 2).astype(float)
        features["Female"] = (data["Sex"] == "female").astype(float)
        features["EmbarkedC"] = (data["Embarked"] == "C").astype(float)
        features["EmbarkedQ"] = (data["Embarked"] == "Q").astype(float)
        features["Age"] = data["Age"].astype(float)
        features["AgeMissing"] = data["AgeMissing"].astype(float)
        features["IsChild"] = (data["Age"] < 16).astype(float)
        features["SibSp"] = data["SibSp"].astype(float)
        features["Parch"] = data["Parch"].astype(float)
        features["FamilySize"] = data["SibSp"] + data["Parch"] + 1
        features["IsAlone"] = (features["FamilySize"] == 1).astype(float)
        features["LogFare"] = np.log1p(data["Fare"].astype(float))
        features["HasCabin"] = data["HasCabin"].astype(float)
        features["FemaleChild"] = features["Female"] * features["IsChild"]
        if variant in ("interactions", "combined"):
            features["FemaleClass1"] = features["Female"] * features["Pclass1"]
            features["FemaleClass2"] = features["Female"] * features["Pclass2"]
            features["FemaleClass3"] = (
                features["Female"]
                * (1 - features["Pclass1"] - features["Pclass2"])
            )
        if variant in ("deck", "combined"):
            deck = data["Cabin"].str.extract(r"^\s*([A-Z])", expand=False)
            for value in "ABCDEFGT":
                features[f"Deck{value}"] = (deck == value).astype(float)
        if variant == "combined":
            family = features["FamilySize"]
            for value in range(1, 6):
                features[f"Family{value}"] = (family == value).astype(float)
            features["Family6Plus"] = (family >= 6).astype(float)
        return features

    def transform(self, raw):
        filled = self._impute(normalize(raw))
        result = self._features(filled, self.variant)
        result[self.numeric_names] = (
            result[self.numeric_names] - self.numeric_mean
        ) / self.numeric_std
        return result.to_numpy(dtype=float), filled


def sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def loss_value(X, y, w, b, regularization):
    z = X @ w + b
    return float(
        np.mean(np.logaddexp(0.0, z) - y * z)
        + 0.5 * regularization * np.dot(w, w)
    )


def train_gd(
    X,
    y,
    method,
    regularization,
    epochs=400,
    batch_size=32,
    seed=SEED,
    learning_rate=None,
    decay=0.01,
    eval_data=None,
):
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1], dtype=float)
    b = 0.0
    rates = {"batch": 0.2, "stochastic": 0.004, "mini_batch": 0.02}
    eta0 = rates[method] if learning_rate is None else learning_rate
    losses = [loss_value(X, y, w, b, regularization)]
    eval_losses = []
    if eval_data is not None:
        eval_losses.append(
            loss_value(eval_data[0], eval_data[1], w, b, regularization)
        )
    n = len(y)

    for epoch in range(epochs):
        eta = eta0 / np.sqrt(1.0 + decay * epoch)
        if method == "batch":
            p = sigmoid(X @ w + b)
            w -= eta * (X.T @ (p - y) / n + regularization * w)
            b -= eta * float(np.mean(p - y))
        else:
            order = rng.permutation(n)
            size = 1 if method == "stochastic" else batch_size
            for start in range(0, n, size):
                index = order[start : start + size]
                p = sigmoid(X[index] @ w + b)
                w -= eta * (
                    X[index].T @ (p - y[index]) / len(index)
                    + regularization * w
                )
                b -= eta * float(np.mean(p - y[index]))
        losses.append(loss_value(X, y, w, b, regularization))
        if eval_data is not None:
            eval_losses.append(
                loss_value(eval_data[0], eval_data[1], w, b, regularization)
            )
    return w, b, np.array(losses), np.array(eval_losses)


def make_folds(y, k=5, seed=SEED):
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == value) for value in np.unique(y)]
    chunks = [[] for _ in range(k)]
    for indexes in by_class:
        indexes = rng.permutation(indexes)
        for i, chunk in enumerate(np.array_split(indexes, k)):
            chunks[i].extend(chunk.tolist())
    return [np.array(sorted(chunk), dtype=int) for chunk in chunks]


def metrics(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    accuracy = float(np.mean(pred == y))
    safe_prob = np.clip(prob, 1e-12, 1 - 1e-12)
    logloss = float(
        np.mean(-y * np.log(safe_prob) - (1 - y) * np.log1p(-safe_prob))
    )
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": accuracy,
        "logloss": logloss,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": int(np.sum((pred == 0) & (y == 0))),
    }


def auc_score(y, prob):
    order = np.argsort(prob, kind="mergesort")
    sorted_prob = prob[order]
    ranks = np.empty(len(prob), dtype=float)
    start = 0
    while start < len(prob):
        end = start + 1
        while end < len(prob) and sorted_prob[end] == sorted_prob[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    positives = int(np.sum(y == 1))
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    return float(
        (ranks[y == 1].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def main():
    y = TRAIN["Survived"].to_numpy(dtype=int)
    folds = make_folds(y)
    regs = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
    results = []
    for variant in ["base", "interactions", "deck", "combined"]:
        for reg in regs:
            fold_scores = []
            fold_losses = []
            for valid in folds:
                train = np.setdiff1d(np.arange(len(y)), valid)
                prep = Preprocessor(variant).fit(TRAIN.iloc[train])
                X_train, _ = prep.transform(TRAIN.iloc[train])
                X_valid, _ = prep.transform(TRAIN.iloc[valid])
                w, b, _, _ = train_gd(
                    X_train, y[train], "batch", reg, epochs=500, learning_rate=0.2
                )
                prob = sigmoid(X_valid @ w + b)
                fold_scores.append(metrics(y[valid], prob)["accuracy"])
                fold_losses.append(metrics(y[valid], prob)["logloss"])
            results.append(
                (
                    variant,
                    reg,
                    float(np.mean(fold_scores)),
                    float(np.std(fold_scores)),
                    float(np.mean(fold_losses)),
                )
            )
    results.sort(key=lambda row: (-row[2], row[4]))
    print("CV_MODEL_VARIANTS")
    for result in results:
        print(result)

    best_variant, best_reg = results[0][:2]
    rng = np.random.default_rng(SEED)
    train_idx, valid_idx = [], []
    for label in [0, 1]:
        indexes = rng.permutation(np.flatnonzero(y == label))
        cut = int(round(len(indexes) * 0.8))
        train_idx.extend(indexes[:cut])
        valid_idx.extend(indexes[cut:])
    train_idx, valid_idx = np.array(sorted(train_idx)), np.array(sorted(valid_idx))

    prep = Preprocessor(best_variant).fit(TRAIN.iloc[train_idx])
    X_train, clean_train = prep.transform(TRAIN.iloc[train_idx])
    X_valid, clean_valid = prep.transform(TRAIN.iloc[valid_idx])
    print(
        "BEST_MODEL",
        best_variant,
        "REG",
        best_reg,
        "SPLIT",
        len(train_idx),
        len(valid_idx),
    )
    for method in ["batch", "stochastic", "mini_batch"]:
        w, b, losses, _ = train_gd(
            X_train,
            y[train_idx],
            method,
            best_reg,
            epochs=400,
            seed=SEED,
        )
        valid_prob = sigmoid(X_valid @ w + b)
        print(
            method,
            "final_train_loss",
            losses[-1],
            "validation",
            metrics(y[valid_idx], valid_prob),
            "initial_loss",
            losses[0],
        )


if __name__ == "__main__":
    main()
