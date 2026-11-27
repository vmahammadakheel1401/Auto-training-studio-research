import { meanOf, seededShuffle, sqDist, stdOf } from '../math/linalg';
import {
  ConfusionMatrixData,
  CrossValidationSummary,
  ModelMetrics,
  OptimizationMetric,
  RocCurvePoint,
  SupervisedTaskType,
} from '../types';

export function isHigherBetter(metric: OptimizationMetric): boolean {
  return (
    metric !== 'rmse' &&
    metric !== 'mae' &&
    metric !== 'mse' &&
    metric !== 'davies_bouldin' &&
    metric !== 'inertia'
  );
}

export function getMetricLabel(metric: OptimizationMetric): string {
  switch (metric) {
    case 'r2':
      return 'R²';
    case 'rmse':
      return 'RMSE';
    case 'mae':
      return 'MAE';
    case 'mse':
      return 'MSE';
    case 'accuracy':
      return 'Accuracy';
    case 'precision':
      return 'Macro Precision';
    case 'recall':
      return 'Macro Recall';
    case 'f1':
      return 'Macro F1';
    case 'roc_auc':
      return 'ROC-AUC';
    case 'silhouette':
      return 'Silhouette';
    case 'davies_bouldin':
      return 'Davies-Bouldin';
    case 'inertia':
      return 'Inertia (WCSS)';
  }
}

export function getMetricValue(metrics: ModelMetrics, key: OptimizationMetric): number {
  switch (key) {
    case 'r2':
      return metrics.r2 ?? -Infinity;
    case 'rmse':
      return metrics.rmse ?? Infinity;
    case 'mae':
      return metrics.mae ?? Infinity;
    case 'mse':
      return metrics.mse ?? Infinity;
    case 'accuracy':
      return metrics.accuracy ?? 0;
    case 'precision':
      return metrics.precision ?? 0;
    case 'recall':
      return metrics.recall ?? 0;
    case 'f1':
      return metrics.f1 ?? 0;
    case 'roc_auc':
      return metrics.rocAuc ?? metrics.accuracy ?? 0;
    default:
      return 0;
  }
}

/**
 * Higher-is-always-better signed score for comparing models/hyperparameter trials.
 */
export function toOptimizationObjective(metrics: ModelMetrics, key: OptimizationMetric): number {
  const val = getMetricValue(metrics, key);
  if (!Number.isFinite(val)) return -Infinity;
  return isHigherBetter(key) ? val : -val;
}

export function evaluateRegression(yTrue: number[], yPred: number[]): ModelMetrics {
  const n = Math.max(1, yTrue.length);
  const meanTrue = meanOf(yTrue);
  let ssRes = 0;
  let ssTot = 0;
  let absErr = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const err = yTrue[i] - yPred[i];
    ssRes += err * err;
    ssTot += (yTrue[i] - meanTrue) ** 2;
    absErr += Math.abs(err);
  }

  const mse = ssRes / n;
  const rmse = Math.sqrt(mse);
  const mae = absErr / n;
  const r2 = ssTot > 1e-12 ? 1 - ssRes / ssTot : 0;

  return {
    r2: Number(r2.toFixed(4)),
    rmse: Number(rmse.toFixed(4)),
    mae: Number(mae.toFixed(4)),
    mse: Number(mse.toFixed(4)),
  };
}

/**
 * Binary ROC-AUC using trapezoidal integration with tie handling.
 */
export function computeBinaryRocAuc(
  yTrueBinary: number[],
  yScore: number[]
): { auc: number; curve: RocCurvePoint[] } {
  const pairs = yTrueBinary.map((label, i) => ({
    label: label === 1 ? 1 : 0,
    score: yScore[i] ?? 0,
  }));

  const totalPos = pairs.filter((p) => p.label === 1).length;
  const totalNeg = pairs.length - totalPos;
  if (totalPos === 0 || totalNeg === 0) {
    return {
      auc: 0.5,
      curve: [
        { fpr: 0, tpr: 0, threshold: 1 },
        { fpr: 1, tpr: 1, threshold: 0 },
      ],
    };
  }

  pairs.sort((a, b) => b.score - a.score);

  const curve: RocCurvePoint[] = [{ fpr: 0, tpr: 0, threshold: pairs[0].score + 1e-6 }];
  let tp = 0;
  let fp = 0;
  let auc = 0;
  let prevFpr = 0;
  let prevTpr = 0;

  let i = 0;
  while (i < pairs.length) {
    const score = pairs[i].score;
    while (i < pairs.length && pairs[i].score === score) {
      if (pairs[i].label === 1) tp++;
      else fp++;
      i++;
    }
    const fpr = fp / totalNeg;
    const tpr = tp / totalPos;
    auc += ((fpr - prevFpr) * (tpr + prevTpr)) / 2;
    curve.push({ fpr, tpr, threshold: score });
    prevFpr = fpr;
    prevTpr = tpr;
  }

  return {
    auc: Number(Math.max(0, Math.min(1, auc)).toFixed(4)),
    curve,
  };
}

export function evaluateClassification(
  yTrue: number[],
  yPred: number[],
  labels: string[],
  yProbs?: number[][]
): {
  metrics: ModelMetrics;
  confusionMatrix: ConfusionMatrixData;
  rocCurve?: RocCurvePoint[];
} {
  const k = Math.max(2, labels.length);
  const matrix: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
  let correct = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const a = yTrue[i];
    const p = yPred[i];
    if (a >= 0 && a < k && p >= 0 && p < k) {
      matrix[a][p]++;
    }
    if (a === p) correct++;
  }

  const accuracy = correct / Math.max(1, yTrue.length);

  let sumPrec = 0;
  let sumRec = 0;
  let sumF1 = 0;
  let presentClasses = 0;

  for (let c = 0; c < k; c++) {
    const tp = matrix[c][c];
    let fp = 0;
    let fn = 0;
    for (let r = 0; r < k; r++) {
      if (r !== c) {
        fp += matrix[r][c];
        fn += matrix[c][r];
      }
    }
    if (tp + fn > 0 || tp + fp > 0) {
      presentClasses++;
    }
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    sumPrec += prec;
    sumRec += rec;
    sumF1 += f1;
  }

  const denom = Math.max(1, presentClasses);

  let rocAuc: number | undefined;
  let rocCurve: RocCurvePoint[] | undefined;

  if (yProbs && yProbs.length === yTrue.length) {
    if (k === 2) {
      const binaryRes = computeBinaryRocAuc(
        yTrue,
        yProbs.map((p) => p[1] ?? 0)
      );
      rocAuc = binaryRes.auc;
      rocCurve = binaryRes.curve;
    } else {
      // Macro One-vs-Rest ROC-AUC
      const aucs: number[] = [];
      for (let c = 0; c < k; c++) {
        const yBin = yTrue.map((yt) => (yt === c ? 1 : 0));
        const pos = yBin.filter((v) => v === 1).length;
        if (pos > 0 && pos < yBin.length) {
          aucs.push(
            computeBinaryRocAuc(
              yBin,
              yProbs.map((p) => p[c] ?? 0)
            ).auc
          );
        }
      }
      if (aucs.length > 0) {
        rocAuc = Number((meanOf(aucs)).toFixed(4));
      }
    }
  }

  return {
    metrics: {
      accuracy: Number(accuracy.toFixed(4)),
      precision: Number((sumPrec / denom).toFixed(4)),
      recall: Number((sumRec / denom).toFixed(4)),
      f1: Number((sumF1 / denom).toFixed(4)),
      rocAuc,
    },
    confusionMatrix: {
      labels,
      matrix,
    },
    rocCurve,
  };
}

export function summarizeCrossValidation(
  foldMetrics: ModelMetrics[],
  taskType: SupervisedTaskType,
  stratified: boolean
): CrossValidationSummary {
  const keys: (keyof ModelMetrics)[] =
    taskType === 'regression'
      ? ['r2', 'rmse', 'mae', 'mse']
      : ['accuracy', 'precision', 'recall', 'f1', 'rocAuc'];

  const meanMetrics: ModelMetrics = {};
  const stdMetrics: ModelMetrics = {};

  for (const key of keys) {
    const vals = foldMetrics
      .map((m) => m[key])
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    if (vals.length > 0) {
      meanMetrics[key] = Number(meanOf(vals).toFixed(4));
      stdMetrics[key] = Number(stdOf(vals, 0).toFixed(4));
    }
  }

  return {
    folds: foldMetrics.length,
    stratified,
    foldMetrics,
    meanMetrics,
    stdMetrics,
  };
}

/**
 * Compute Silhouette Score using deterministic seeded sampling when N > 350.
 */
export function computeSilhouetteScore(
  X: number[][],
  labels: number[],
  k: number,
  seed = 42
): number {
  if (k <= 1 || X.length <= k) return 0;

  const maxPts = 350;
  const indices =
    X.length <= maxPts
      ? X.map((_, i) => i)
      : seededShuffle(
          X.map((_, i) => i),
          seed
        ).slice(0, maxPts);

  const clusterGroups: number[][] = Array.from({ length: k }, () => []);
  for (const idx of indices) {
    const c = labels[idx];
    if (c >= 0 && c < k) clusterGroups[c].push(idx);
  }

  let totalSil = 0;
  let validCount = 0;

  for (const idx of indices) {
    const myCluster = labels[idx];
    const myGroup = clusterGroups[myCluster];
    if (!myGroup || myGroup.length <= 1) continue;

    let aSum = 0;
    for (const other of myGroup) {
      if (other !== idx) aSum += Math.sqrt(sqDist(X[idx], X[other]));
    }
    const a = aSum / (myGroup.length - 1);

    let b = Infinity;
    for (let c = 0; c < k; c++) {
      if (c === myCluster || clusterGroups[c].length === 0) continue;
      let bSum = 0;
      for (const other of clusterGroups[c]) {
        bSum += Math.sqrt(sqDist(X[idx], X[other]));
      }
      const meanDist = bSum / clusterGroups[c].length;
      if (meanDist < b) b = meanDist;
    }

    if (!Number.isFinite(b)) continue;
    const denom = Math.max(a, b);
    const s = denom > 1e-12 ? (b - a) / denom : 0;
    totalSil += s;
    validCount++;
  }

  return validCount > 0 ? totalSil / validCount : 0;
}

/**
 * Davies-Bouldin Index (lower is better; >= 0).
 */
export function computeDaviesBouldinIndex(
  X: number[][],
  labels: number[],
  centroids: number[][]
): number {
  const k = centroids.length;
  if (k <= 1 || X.length <= k) return 0;

  const scatters = new Array(k).fill(0);
  const counts = new Array(k).fill(0);

  for (let i = 0; i < X.length; i++) {
    const c = labels[i];
    if (c >= 0 && c < k) {
      scatters[c] += Math.sqrt(sqDist(X[i], centroids[c]));
      counts[c]++;
    }
  }

  for (let c = 0; c < k; c++) {
    scatters[c] = counts[c] > 0 ? scatters[c] / counts[c] : 0;
  }

  let dbSum = 0;
  let active = 0;
  for (let i = 0; i < k; i++) {
    if (counts[i] === 0) continue;
    let maxRatio = 0;
    for (let j = 0; j < k; j++) {
      if (i === j || counts[j] === 0) continue;
      const dist = Math.sqrt(sqDist(centroids[i], centroids[j]));
      const ratio = dist > 1e-12 ? (scatters[i] + scatters[j]) / dist : 0;
      if (ratio > maxRatio) maxRatio = ratio;
    }
    dbSum += maxRatio;
    active++;
  }

  return active > 0 ? dbSum / active : 0;
}
