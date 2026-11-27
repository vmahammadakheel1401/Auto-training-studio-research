import { ALGORITHM_VERSIONS } from './models/hyperparameters';
import {
  AnyRunResult,
  AutoMLRunResult,
  SOFTWARE_VERSION,
  UnsupervisedRunResult,
} from './types';

function formatPyList(arr: string[]): string {
  return arr.length === 0
    ? '[]'
    : `[\n    ${arr.map((s) => JSON.stringify(s)).join(',\n    ')}\n]`;
}

function buildSampleRowDict(run: AnyRunResult): string {
  const entries = run.preprocessor.specs.slice(0, 6).map((spec) => {
    if (spec.type === 'numeric') {
      const val = spec.median ?? 0;
      return `    ${JSON.stringify(spec.rawName)}: ${Number.isInteger(val) ? val : Number(val.toFixed(2))}`;
    }
    const cat = spec.mode ?? spec.categories?.[0] ?? 'Unknown';
    return `    ${JSON.stringify(spec.rawName)}: ${JSON.stringify(cat)}`;
  });
  return `{\n${entries.join(',\n')}\n}`;
}

export function generatePickleSnippet(run: AnyRunResult): string {
  if (run.learningMode === 'unsupervised' && run.model.key === 'apriori') {
    const firstItems = run.preprocessor.transactionItemsCatalog.slice(0, 2);
    return `import pickle

with open("trained_model.pkl", "rb") as f:
    bundle = pickle.load(f)

rules = bundle["rules"]
basket = set(${JSON.stringify(firstItems)})
matches = rules[rules["antecedents"].apply(lambda ant: ant.issubset(basket))]
print(matches[["antecedents", "consequents", "confidence", "lift"]].head(5))`;
  }

  const sampleDict = buildSampleRowDict(run);

  if (run.learningMode === 'unsupervised') {
    if (run.model.key === 'hierarchical') {
      return `import pickle
import pandas as pd

with open("trained_model.pkl", "rb") as f:
    bundle = pickle.load(f)

preprocessor = bundle["preprocessor"]
new_row = pd.DataFrame([${sampleDict}])
X_new = preprocessor.transform(new_row)
print("Transformed feature vector shape:", X_new.shape)`;
    }

    const actionLine =
      run.model.key === 'pca'
        ? 'components = pipeline.transform(new_row)\nprint("Projected PCA coordinates:", components[0])'
        : 'cluster_id = pipeline.predict(new_row)[0]\nprint("Assigned Cluster:", cluster_id)';

    return `import pickle
import pandas as pd

with open("trained_model.pkl", "rb") as f:
    pipeline = pickle.load(f)

new_row = pd.DataFrame([${sampleDict}])
${actionLine}`;
  }

  const probaLine =
    run.taskType === 'classification'
      ? '\nprobabilities = pipeline.predict_proba(new_row)[0]\nprint("Class probabilities:", probabilities)'
      : '';

  return `import pickle
import pandas as pd

with open("trained_model.pkl", "rb") as f:
    pipeline = pickle.load(f)

new_row = pd.DataFrame([${sampleDict}])
prediction = pipeline.predict(new_row)[0]
print("Prediction:", prediction)${probaLine}`;
}

function buildSklearnModelInitExpr(run: AutoMLRunResult): string {
  const { winner, randomSeed = 42 } = run;
  const hp = winner.hyperparameters ?? {};
  const seed = Number(randomSeed);

  switch (winner.sklearnName) {
    case 'LinearRegression':
      return 'LinearRegression()';
    case 'Ridge':
      return `Ridge(alpha=${Number(hp.alpha ?? 1.5)}, random_state=${seed})`;
    case 'Lasso':
      return `Lasso(alpha=${Number(hp.alpha ?? 0.025)}, max_iter=${Number(hp.maxIter ?? 2000)}, random_state=${seed})`;
    case 'SVR':
      return `SVR(kernel="linear", C=${Number(hp.C ?? 1.0)}, epsilon=${Number(hp.epsilon ?? 0.08)})`;
    case 'SVC':
      return `SVC(kernel="linear", C=${Number(hp.C ?? 1.0)}, probability=True, random_state=${seed})`;
    case 'KNeighborsRegressor':
      return `KNeighborsRegressor(n_neighbors=${Number(hp.k ?? 5)}, weights=${JSON.stringify(String(hp.weights ?? 'distance'))})`;
    case 'KNeighborsClassifier':
      return `KNeighborsClassifier(n_neighbors=${Number(hp.k ?? 5)}, weights=${JSON.stringify(String(hp.weights ?? 'distance'))})`;
    case 'GaussianNB':
      return `GaussianNB(var_smoothing=${Number(hp.varSmoothing ?? 1e-4)})`;
    case 'MultinomialNB':
      return `MultinomialNB(alpha=${Number(hp.alpha ?? 1.0)})`;
    case 'LinearDiscriminantAnalysis':
      return `LinearDiscriminantAnalysis(solver="lsqr", shrinkage=${Number(hp.shrinkage ?? 0.08)})`;
    case 'LogisticRegression': {
      const l2 = Number(hp.l2 ?? 0.01);
      const C = Number((1 / Math.max(1e-4, l2)).toPrecision(3));
      return `LogisticRegression(max_iter=1000, C=${C}, random_state=${seed})`;
    }
    case 'DecisionTreeRegressor':
      return `DecisionTreeRegressor(max_depth=${Number(hp.maxDepth ?? 6)}, min_samples_split=${Number(hp.minSamplesSplit ?? 5)}, min_samples_leaf=${Number(hp.minSamplesLeaf ?? 2)}, random_state=${seed})`;
    case 'DecisionTreeClassifier':
      return `DecisionTreeClassifier(max_depth=${Number(hp.maxDepth ?? 6)}, min_samples_split=${Number(hp.minSamplesSplit ?? 5)}, min_samples_leaf=${Number(hp.minSamplesLeaf ?? 2)}, random_state=${seed})`;
    case 'RandomForestRegressor':
      return `RandomForestRegressor(n_estimators=${Number(hp.nEstimators ?? 24)}, max_depth=${Number(hp.maxDepth ?? 7)}, min_samples_split=${Number(hp.minSamplesSplit ?? 4)}, min_samples_leaf=${Number(hp.minSamplesLeaf ?? 2)}, random_state=${seed})`;
    case 'RandomForestClassifier':
      return `RandomForestClassifier(n_estimators=${Number(hp.nEstimators ?? 24)}, max_depth=${Number(hp.maxDepth ?? 7)}, min_samples_split=${Number(hp.minSamplesSplit ?? 4)}, min_samples_leaf=${Number(hp.minSamplesLeaf ?? 2)}, random_state=${seed})`;
    case 'AdaBoostClassifier':
      return `AdaBoostClassifier(n_estimators=${Number(hp.nEstimators ?? 30)}, learning_rate=${Number(hp.learningRate ?? 0.8)}, random_state=${seed})`;
    case 'GradientBoostingRegressor':
      return `GradientBoostingRegressor(n_estimators=${Number(hp.nEstimators ?? 36)}, learning_rate=${Number(hp.learningRate ?? 0.1)}, max_depth=${Number(hp.maxDepth ?? 3)}, min_samples_split=${Number(hp.minSamplesSplit ?? 5)}, min_samples_leaf=${Number(hp.minSamplesLeaf ?? 2)}, random_state=${seed})`;
    case 'GradientBoostingClassifier':
    default:
      return `GradientBoostingClassifier(n_estimators=${Number(hp.nEstimators ?? 36)}, learning_rate=${Number(hp.learningRate ?? 0.1)}, max_depth=${Number(hp.maxDepth ?? 3)}, min_samples_split=${Number(hp.minSamplesSplit ?? 5)}, min_samples_leaf=${Number(hp.minSamplesLeaf ?? 2)}, random_state=${seed})`;
  }
}

function generateSupervisedPythonScript(run: AutoMLRunResult): string {
  const { preprocessor, winner, fileName, targetColumn, taskType } = run;
  const seed = run.randomSeed ?? preprocessor.randomSeed ?? 42;
  const testRatio = preprocessor.testRatio ?? 0.2;

  const numericFeatures = preprocessor.specs
    .filter((s) => s.type === 'numeric')
    .map((s) => s.rawName);

  const categoricalFeatures = preprocessor.specs
    .filter((s) => s.type === 'categorical')
    .map((s) => s.rawName);

  const droppedIds = preprocessor.droppedIdColumns;

  // Determine exact sklearn Naive Bayes variant from actual trained browser weights
  const actualSklearnName =
    winner.key === 'naive_bayes' && winner.weights.kind === 'naive_bayes'
      ? winner.weights.variant === 'multinomial'
        ? 'MultinomialNB'
        : 'GaussianNB'
      : winner.sklearnName;

  const sklearnModelImport = (() => {
    switch (actualSklearnName) {
      case 'LinearRegression':
        return 'from sklearn.linear_model import LinearRegression';
      case 'Ridge':
        return 'from sklearn.linear_model import Ridge';
      case 'Lasso':
        return 'from sklearn.linear_model import Lasso';
      case 'SVR':
        return 'from sklearn.svm import SVR';
      case 'SVC':
        return 'from sklearn.svm import SVC';
      case 'KNeighborsRegressor':
        return 'from sklearn.neighbors import KNeighborsRegressor';
      case 'KNeighborsClassifier':
        return 'from sklearn.neighbors import KNeighborsClassifier';
      case 'GaussianNB':
        return 'from sklearn.naive_bayes import GaussianNB';
      case 'MultinomialNB':
        return 'from sklearn.naive_bayes import MultinomialNB';
      case 'LinearDiscriminantAnalysis':
        return 'from sklearn.discriminant_analysis import LinearDiscriminantAnalysis';
      case 'LogisticRegression':
        return 'from sklearn.linear_model import LogisticRegression';
      case 'DecisionTreeRegressor':
        return 'from sklearn.tree import DecisionTreeRegressor';
      case 'DecisionTreeClassifier':
        return 'from sklearn.tree import DecisionTreeClassifier';
      case 'RandomForestRegressor':
        return 'from sklearn.ensemble import RandomForestRegressor';
      case 'RandomForestClassifier':
        return 'from sklearn.ensemble import RandomForestClassifier';
      case 'AdaBoostClassifier':
        return 'from sklearn.ensemble import AdaBoostClassifier';
      case 'GradientBoostingRegressor':
        return 'from sklearn.ensemble import GradientBoostingRegressor';
      case 'GradientBoostingClassifier':
      default:
        return 'from sklearn.ensemble import GradientBoostingClassifier';
    }
  })();

  const modelInitExpr = buildSklearnModelInitExpr({
    ...run,
    winner: { ...winner, sklearnName: actualSklearnName },
  });

  const useMinMax = actualSklearnName === 'MultinomialNB' || preprocessor.scalingMode === 'minmax';
  const scalerClass = useMinMax ? 'MinMaxScaler' : 'StandardScaler';
  const scalerExpr = useMinMax ? 'MinMaxScaler()' : 'StandardScaler()';

  // Build exact Top-20 category list matching the training split specs
  const catCategoriesPy = JSON.stringify(
    preprocessor.specs
      .filter((s) => s.type === 'categorical')
      .map((s) => s.categories ?? [s.mode ?? 'Unknown'])
  );

  // Embedded serialized browser parameters for deterministic zero-drift parity inference
  const parityPayload = JSON.stringify({
    softwareVersion: SOFTWARE_VERSION,
    algorithmKey: winner.key,
    algorithmVersion: winner.algorithmVersion ?? ALGORITHM_VERSIONS[winner.key],
    taskType,
    targetColumn,
    classLabels: preprocessor.classLabels ?? null,
    scalingMode: preprocessor.scalingMode ?? 'standard',
    specs: preprocessor.specs,
    weights: winner.weights,
  });

  const metricsImport =
    taskType === 'regression'
      ? 'from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error, mean_squared_error'
      : 'from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report';

  const stratifyBlock =
    taskType === 'classification'
      ? 'stratify_col = y if y.value_counts().min() >= 2 else None\n'
      : '';
  const stratifyLine =
    taskType === 'classification' ? '    stratify=stratify_col,\n' : '';

  const evalBlock =
    taskType === 'regression'
      ? `y_pred = pipeline.predict(X_test)
print(f"Sklearn Ref R2   : {r2_score(y_test, y_pred):.4f}")
print(f"Sklearn Ref RMSE : {root_mean_squared_error(y_test, y_pred):.4f}")
print(f"Sklearn Ref MAE  : {mean_absolute_error(y_test, y_pred):.4f}")
print(f"Sklearn Ref MSE  : {mean_squared_error(y_test, y_pred):.4f}")`
      : `y_pred = pipeline.predict(X_test)
print(f"Sklearn Ref Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Sklearn Ref Precision: {precision_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
print(f"Sklearn Ref Recall   : {recall_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
print(f"Sklearn Ref F1       : {f1_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred, zero_division=0))`;

  const commentedSnippet = generatePickleSnippet(run)
    .split('\n')
    .map((line) => (line.trim() ? `# ${line}` : '#'))
    .join('\n');

  return `"""
AutoML Studio (${SOFTWARE_VERSION}) — Reproducible & Parity-Verified Python Pipeline
Dataset Fingerprint : ${run.datasetFingerprint ?? 'n/a'}
Dataset             : ${fileName}
Task                : ${taskType === 'regression' ? 'Regression' : 'Classification'}
Target Column       : ${targetColumn}
Selected Model      : ${winner.name} (${actualSklearnName})
Algorithm Version   : ${winner.algorithmVersion ?? ALGORITHM_VERSIONS[winner.key]}
Hyperparameters     : ${JSON.stringify(winner.hyperparameters ?? {})}
Random Seed         : ${seed}
Holdout Test Ratio  : ${testRatio}

NOTE ON SOLVER PARITY:
  1) predict_with_browser_state(df) reproduces browser TypeScript preprocessing
     (medians, stds, Top-20 + 'Other' vocabularies) and trained weights identically.
  2) Re-fitting the scikit-learn Pipeline below matches hyperparameters & column
     schema cleanly; minor numerical variance vs browser solvers is expected for
     stochastic/subgradient learners (Logistic/SVM/SVR/CART tie-breaking/GBDT).
"""

import json
import math
import pickle
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, ${scalerClass}
${sklearnModelImport}
${metricsImport}

# ----------------------------------------------------------------------------
# Exact Browser-Fitted State (Preprocessing + Trained Weights)
# ----------------------------------------------------------------------------
BROWSER_ARTIFACT_JSON = ${JSON.stringify(parityPayload)}
BROWSER_ARTIFACT = json.loads(BROWSER_ARTIFACT_JSON)


def _sigmoid(z: float) -> float:
    if z > 30.0:
        return 1.0 - 1e-13
    if z < -30.0:
        return 1e-13
    return 1.0 / (1.0 + math.exp(-z))


def _softmax(logits):
    m = max(logits)
    exps = [math.exp(max(-50.0, min(50.0, v - m))) for v in logits]
    s = sum(exps)
    return [e / s for e in exps] if s > 1e-15 else [1.0 / len(logits)] * len(logits)


def _predict_tree(node, x):
    cur = node
    while not cur.get("isLeaf", False):
        cur = cur["left"] if x[cur["featureIndex"]] <= cur["threshold"] else cur["right"]
    return cur


def transform_with_browser_state(df: pd.DataFrame) -> np.ndarray:
    specs = BROWSER_ARTIFACT["specs"]
    scaling = BROWSER_ARTIFACT.get("scalingMode", "standard")
    p_enc = sum(int(s["encodedLength"]) for s in specs)
    X_out = np.zeros((len(df), p_enc), dtype=float)
    missing_tokens = {"", "na", "n/a", "null", "none", "nan", "?", "-1", "-1.0"}

    for row_idx in range(len(df)):
        row = df.iloc[row_idx]
        for s in specs:
            col = s["rawName"]
            raw = row[col] if col in df.columns else None
            if s["type"] == "numeric":
                num = None
                if raw is not None and not pd.isna(raw):
                    txt = str(raw).strip().replace("$", "").replace(",", "").replace("%", "")
                    if txt.lower() not in missing_tokens:
                        try:
                            val = float(txt)
                            if math.isfinite(val):
                                num = val
                        except ValueError:
                            num = None
                imp = float(s.get("median", 0.0)) if num is None else num
                if scaling == "minmax":
                    lo = float(s.get("min", 0.0))
                    hi = float(s.get("max", lo + 1.0))
                    span = (hi - lo) if (hi - lo) > 1e-8 else 1.0
                    X_out[row_idx, s["encodedStartIndex"]] = max(0.0, min(1.0, (imp - lo) / span))
                else:
                    mean = float(s.get("mean", 0.0))
                    std = float(s.get("std", 1.0))
                    X_out[row_idx, s["encodedStartIndex"]] = (imp - mean) / std
            else:
                txt = "" if (raw is None or pd.isna(raw)) else str(raw).strip()
                if txt.lower() in missing_tokens:
                    txt = str(s.get("mode", ""))
                cats = s.get("categories", [])
                cat_idx = cats.index(txt) if txt in cats else (cats.index("Other") if (s.get("hasOtherBucket") and "Other" in cats) else -1)
                if cat_idx >= 0:
                    X_out[row_idx, s["encodedStartIndex"] + cat_idx] = 1.0
    return X_out


def predict_with_browser_state(df: pd.DataFrame):
    X_enc = transform_with_browser_state(df)
    w = BROWSER_ARTIFACT["weights"]
    task = BROWSER_ARTIFACT["taskType"]
    labels = BROWSER_ARTIFACT.get("classLabels") or ["0", "1"]
    kind = w["kind"]
    preds = []

    for x in X_enc:
        if kind == "linear":
            if w.get("multiWeights") and w.get("multiBias"):
                logits = [w["multiBias"][c] + float(np.dot(w["multiWeights"][c], x)) for c in range(len(w["multiWeights"]))]
                probs = _softmax(logits)
                preds.append(labels[int(np.argmax(probs))])
            else:
                z = float(w["bias"]) + float(np.dot(w["weights"], x))
                if task == "regression":
                    preds.append(z)
                else:
                    p1 = _sigmoid(z) if w.get("isSigmoidProbability", False) else _sigmoid(z)
                    preds.append(labels[1 if p1 >= 0.5 else 0])
        elif kind == "tree":
            leaf = _predict_tree(w["tree"], x)
            if task == "regression":
                preds.append(float(leaf["value"]))
            else:
                probs = leaf["probs"]
                preds.append(labels[int(np.argmax(probs))])
        elif kind == "forest":
            if task == "regression":
                preds.append(float(np.mean([_predict_tree(t, x)["value"] for t in w["trees"]])))
            else:
                probs = np.mean([_predict_tree(t, x)["probs"] for t in w["trees"]], axis=0)
                preds.append(labels[int(np.argmax(probs))])
        elif kind == "gbdt":
            lr = float(w["learningRate"])
            if task == "regression":
                val = float(w["baseScore"]) + sum(lr * _predict_tree(t, x)["value"] for t in w["trees"])
                preds.append(val)
            elif w.get("multiTrees") and w.get("multiBaseScores"):
                logits = list(w["multiBaseScores"])
                for rnd in w["multiTrees"]:
                    for c in range(len(logits)):
                        logits[c] += lr * _predict_tree(rnd[c], x)["value"]
                preds.append(labels[int(np.argmax(_softmax(logits)))])
            else:
                log_odds = float(w["baseScore"]) + sum(lr * _predict_tree(t, x)["value"] for t in w["trees"])
                preds.append(labels[1 if _sigmoid(log_odds) >= 0.5 else 0])
        elif kind == "knn":
            X_tr = np.asarray(w["XTrain"], dtype=float)
            y_tr = w["yTrain"]
            k = min(int(w["k"]), len(X_tr))
            dists = np.sqrt(np.sum((X_tr - x) ** 2, axis=1))
            nn_idx = np.argsort(dists)[:k]
            if task == "regression":
                ws = [1.0 / max(1e-6, float(dists[i])) for i in nn_idx]
                preds.append(sum(wi * float(y_tr[i]) for wi, i in zip(ws, nn_idx)) / sum(ws))
            else:
                votes = [0.0] * len(labels)
                for i in nn_idx:
                    votes[int(y_tr[i])] += 1.0 / max(1e-6, float(dists[i]))
                preds.append(labels[int(np.argmax(votes))])
        elif kind == "naive_bayes":
            scores = []
            for c in range(len(w["priors"])):
                lp = math.log(max(1e-12, float(w["priors"][c])))
                if w["variant"] == "multinomial":
                    for j in range(len(x)):
                        lp += float(x[j]) * float(w["logProbs"][c][j])
                else:
                    for j in range(len(x)):
                        v = max(1e-9, float(w["variances"][c][j]))
                        diff = float(x[j]) - float(w["means"][c][j])
                        lp += -0.5 * (math.log(2.0 * math.pi * v) + (diff * diff) / v)
                scores.append(lp)
            preds.append(labels[int(np.argmax(_softmax(scores)))])
        elif kind == "adaboost":
            scores = [0.0] * int(w["numClasses"])
            for stump, alpha in zip(w["stumps"], w["alphas"]):
                cls_idx = int(round(_predict_tree(stump, x)["value"]))
                scores[cls_idx] += float(alpha)
            preds.append(labels[int(np.argmax(scores))])
    return preds


# ----------------------------------------------------------------------------
# Standard Scikit-Learn Reference Pipeline (Pickle Export Ready)
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    df = pd.read_csv(${JSON.stringify(fileName)})
    TARGET_COL = ${JSON.stringify(targetColumn)}
    DROPPED_ID_COLS = ${formatPyList(droppedIds)}
    NUMERIC_FEATURES = ${formatPyList(numericFeatures)}
    CATEGORICAL_FEATURES = ${formatPyList(categoricalFeatures)}
    TRAIN_CATEGORIES = ${catCategoriesPy}

    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(r"[$,%]", "", regex=True),
                errors="coerce",
            )

    df = df.dropna(subset=[TARGET_COL])
    X = df.drop(columns=[c for c in [TARGET_COL, *DROPPED_ID_COLS] if c in df.columns])
    y = df[TARGET_COL]

    # Map rare categories to "Other" when Top-20 cap was applied
    for col, allowed in zip(CATEGORICAL_FEATURES, TRAIN_CATEGORIES):
        if col in X.columns and "Other" in allowed:
            allowed_set = set(allowed)
            X[col] = X[col].apply(
                lambda v: v if pd.isna(v) or str(v).strip() in allowed_set else "Other"
            )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", ${scalerExpr}),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=TRAIN_CATEGORIES if CATEGORICAL_FEATURES else "auto",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", ${modelInitExpr}),
        ]
    )

    ${stratifyBlock}X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=${testRatio},
        random_state=${seed},
    ${stratifyLine})

    pipeline.fit(X_train, y_train)
    ${evalBlock}

    with open("trained_model.pkl", "wb") as f:
        pickle.dump(pipeline, f)

    print("Saved reproducible scikit-learn Pipeline to trained_model.pkl")

# ----------------------------------------------------------------------------
# Sample Inference: Load trained_model.pkl
# ----------------------------------------------------------------------------
${commentedSnippet}
`;
}

function generateUnsupervisedPythonScript(run: UnsupervisedRunResult): string {
  const { preprocessor, model, fileName } = run;
  const seed = run.randomSeed ?? 42;
  const droppedIds = preprocessor.droppedIdColumns;

  const commentedSnippet = generatePickleSnippet(run)
    .split('\n')
    .map((line) => (line.trim() ? `# ${line}` : '#'))
    .join('\n');

  if (model.key === 'apriori') {
    const minSup = model.minSupportUsed ?? 0.1;
    const maxLen = model.maxItemsetLengthUsed ?? 3;
    return `"""
AutoML Studio (${SOFTWARE_VERSION}) — Reproducible Apriori Association Rule Mining
Dataset: ${fileName}
Requires: pip install pandas mlxtend
"""

import pickle
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

df = pd.read_csv(${JSON.stringify(fileName)})
DROPPED_ID_COLS = ${formatPyList(droppedIds)}
df_features = df.drop(columns=[c for c in DROPPED_ID_COLS if c in df.columns]).copy()

bool_parts = []
for col in df_features.columns:
    s = df_features[col]
    non_na = s.dropna()
    norm = non_na.astype(str).str.strip().str.lower()
    if len(norm) > 0 and norm.isin(["0", "1", "0.0", "1.0", "true", "false", "yes", "no", "y", "n", "t", "f"]).all():
        bool_parts.append(
            s.astype(str).str.strip().str.lower().isin(["1", "1.0", "true", "yes", "y", "t"]).rename(col)
        )
    elif pd.api.types.is_numeric_dtype(s) and non_na.nunique() > 3:
        binned = pd.qcut(s.fillna(s.median()), q=3, labels=["Low", "Mid", "High"], duplicates="drop")
        bool_parts.append(pd.get_dummies(binned, prefix=col, prefix_sep="=").astype(bool))
    else:
        bool_parts.append(pd.get_dummies(s.fillna("Missing").astype(str), prefix=col, prefix_sep="=").astype(bool))

basket = pd.concat(bool_parts, axis=1) if bool_parts else pd.DataFrame()
frequent_itemsets = apriori(basket, min_support=${minSup}, use_colnames=True, max_len=${maxLen})
if len(frequent_itemsets) > 0:
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
    rules = rules.sort_values(by=["lift", "confidence"], ascending=False)
else:
    rules = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])

bundle = {
    "frequent_itemsets": frequent_itemsets,
    "rules": rules,
    "min_support": ${minSup},
}
with open("trained_model.pkl", "wb") as f:
    pickle.dump(bundle, f)

print("Saved Apriori bundle to trained_model.pkl")

${commentedSnippet}
`;
  }

  const numericFeatures = preprocessor.specs
    .filter((s) => s.type === 'numeric')
    .map((s) => s.rawName);
  const categoricalFeatures = preprocessor.specs
    .filter((s) => s.type === 'categorical')
    .map((s) => s.rawName);

  const k = model.numClusters ?? 3;
  const nComp = Math.min(6, model.pcaComponents?.length ?? 2);
  const nInit = model.nInitUsed ?? 5;

  const modelImport =
    model.key === 'pca'
      ? 'from sklearn.decomposition import PCA'
      : model.key === 'kmeans'
      ? 'from sklearn.cluster import KMeans\nfrom sklearn.metrics import silhouette_score, davies_bouldin_score'
      : model.key === 'hierarchical'
      ? 'from sklearn.cluster import AgglomerativeClustering\nfrom sklearn.metrics import silhouette_score, davies_bouldin_score'
      : 'from sklearn.mixture import GaussianMixture\nfrom sklearn.metrics import silhouette_score, davies_bouldin_score';

  const modelInitAndFit =
    model.key === 'pca'
      ? `model = PCA(n_components=${nComp}, random_state=${seed})
pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
X_pca = pipeline.fit_transform(X)
print("Explained variance ratio:", pipeline.named_steps["model"].explained_variance_ratio_)

with open("trained_model.pkl", "wb") as f:
    pickle.dump(pipeline, f)
print("Saved PCA Pipeline to trained_model.pkl")`
      : model.key === 'kmeans'
      ? `model = KMeans(n_clusters=${k}, n_init=${nInit}, random_state=${seed})
pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
labels = pipeline.fit_predict(X)
X_processed = pipeline.named_steps["preprocessor"].transform(X)
print(f"Silhouette: {silhouette_score(X_processed, labels):.4f} | Davies-Bouldin: {davies_bouldin_score(X_processed, labels):.4f}")

with open("trained_model.pkl", "wb") as f:
    pickle.dump(pipeline, f)
print("Saved KMeans Pipeline to trained_model.pkl")`
      : model.key === 'hierarchical'
      ? `X_processed = preprocessor.fit_transform(X)
model = AgglomerativeClustering(n_clusters=${k}, linkage="ward")
labels = model.fit_predict(X_processed)
print(f"Silhouette: {silhouette_score(X_processed, labels):.4f} | Davies-Bouldin: {davies_bouldin_score(X_processed, labels):.4f}")

bundle = {"preprocessor": preprocessor, "model": model, "labels": labels}
with open("trained_model.pkl", "wb") as f:
    pickle.dump(bundle, f)
print("Saved Agglomerative bundle to trained_model.pkl")`
      : `model = GaussianMixture(n_components=${k}, covariance_type="diag", n_init=${nInit}, reg_covar=1e-3, random_state=${seed})
pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
labels = pipeline.fit_predict(X)
X_processed = pipeline.named_steps["preprocessor"].transform(X)
print(f"BIC: {pipeline.named_steps['model'].bic(X_processed):.1f} | Silhouette: {silhouette_score(X_processed, labels):.4f}")

with open("trained_model.pkl", "wb") as f:
    pickle.dump(pipeline, f)
print("Saved GaussianMixture Pipeline to trained_model.pkl")`;

  return `"""
AutoML Studio (${SOFTWARE_VERSION}) — Reproducible Unsupervised Pipeline
Dataset: ${fileName}
Selected Model: ${model.name} (${model.sklearnName})
Random Seed: ${seed}
"""

import pickle
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
${modelImport}

df = pd.read_csv(${JSON.stringify(fileName)})
DROPPED_ID_COLS = ${formatPyList(droppedIds)}
NUMERIC_FEATURES = ${formatPyList(numericFeatures)}
CATEGORICAL_FEATURES = ${formatPyList(categoricalFeatures)}

for col in NUMERIC_FEATURES:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(r"[$,%]", "", regex=True),
            errors="coerce",
        )

X = df.drop(columns=[c for c in DROPPED_ID_COLS if c in df.columns])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES),
    ],
    sparse_threshold=0,
)

${modelInitAndFit}

${commentedSnippet}
`;
}

export function generatePythonScript(run: AnyRunResult): string {
  if (run.learningMode === 'unsupervised') {
    return generateUnsupervisedPythonScript(run);
  }
  return generateSupervisedPythonScript(run);
}

export function generateModelStateJson(run: AnyRunResult): string {
  if (run.learningMode === 'unsupervised') {
    const artifact = {
      schemaVersion: SOFTWARE_VERSION,
      generatedBy: 'AutoML Studio Research Framework',
      createdAt: run.createdAt,
      randomSeed: run.randomSeed ?? 42,
      learningMode: 'unsupervised',
      datasetFingerprint: run.datasetFingerprint ?? null,
      selection: run.selection,
      dataset: {
        name: run.datasetName,
        fileName: run.fileName,
        taskType: run.taskType,
        rows: run.preprocessor.rowCount,
        droppedIdColumns: run.preprocessor.droppedIdColumns,
      },
      model: run.model,
      preprocessing: {
        encodedFeatureCount: run.preprocessor.encodedFeatureCount,
        isTransactional: run.preprocessor.isTransactional,
        features: run.preprocessor.specs,
      },
    };
    return JSON.stringify(artifact, null, 2);
  }

  const artifact = {
    schemaVersion: SOFTWARE_VERSION,
    generatedBy: 'AutoML Studio Research Framework',
    createdAt: run.createdAt,
    randomSeed: run.randomSeed ?? 42,
    learningMode: 'supervised',
    datasetFingerprint: run.datasetFingerprint ?? null,
    selection: run.selection,
    dataset: {
      name: run.datasetName,
      fileName: run.fileName,
      taskType: run.taskType,
      targetColumn: run.targetColumn,
      trainRows: run.preprocessor.trainCount,
      testRows: run.preprocessor.testCount,
      droppedIdColumns: run.preprocessor.droppedIdColumns,
    },
    selectedModel: {
      key: run.winner.key,
      name: run.winner.name,
      algorithmVersion: run.winner.algorithmVersion ?? ALGORITHM_VERSIONS[run.winner.key],
      sklearnEquivalent: run.winner.sklearnName,
      hyperparameters: run.winner.hyperparameters ?? {},
      isTuned: Boolean(run.winner.isTuned),
      primaryScore: run.winner.primaryScore,
      cvSummary: run.winner.cvSummary ?? null,
      testMetrics: run.winner.metrics,
      trainingTimeMs: run.winner.trainingTimeMs,
      featureImportances: run.winner.featureImportances,
      weights: run.winner.weights,
    },
    preprocessing: {
      scalingMode: run.preprocessor.scalingMode ?? 'standard',
      stratifiedSplit: Boolean(run.preprocessor.stratifiedSplit),
      testRatio: run.preprocessor.testRatio ?? 0.2,
      encodedFeatureCount: run.preprocessor.encodedFeatureCount,
      classLabels: run.preprocessor.classLabels ?? null,
      features: run.preprocessor.specs,
    },
  };

  return JSON.stringify(artifact, null, 2);
}
