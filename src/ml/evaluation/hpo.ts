import { fitSupervisedModel, predictEncodedVector } from '../algorithms';
import { yieldToBrowser } from '../math/linalg';
import {
  DEFAULT_SUPERVISED_HYPERPARAMS,
  sampleRandomSearchConfigs,
  SUPERVISED_GRID_SPACES,
} from '../models/hyperparameters';
import {
  createKFoldSplits,
  encodeTargets,
  fitPreprocessor,
  transformRows,
} from '../preprocessor';
import {
  ColumnStat,
  CrossValidationSummary,
  HpoSearchMode,
  HpoTrialResult,
  HyperparameterConfig,
  ModelMetrics,
  OptimizationMetric,
  SupervisedModelKey,
  SupervisedTaskType,
} from '../types';
import {
  evaluateClassification,
  evaluateRegression,
  getMetricValue,
  summarizeCrossValidation,
  toOptimizationObjective,
} from './metrics';

export class BenchmarkCancelledError extends Error {
  constructor(message = 'Benchmark / HPO execution was cancelled.') {
    super(message);
    this.name = 'BenchmarkCancelledError';
  }
}

export function checkAborted(signal?: AbortSignal) {
  if (signal?.aborted) {
    throw new BenchmarkCancelledError();
  }
}

export interface CrossValidateParams {
  algoKey: SupervisedModelKey;
  trainRows: Record<string, string>[];
  featureStats: ColumnStat[];
  targetColumn: string;
  taskType: SupervisedTaskType;
  droppedIdColumns: string[];
  cvFolds: number;
  stratified: boolean;
  seed: number;
  hyperparameters: HyperparameterConfig;
  signal?: AbortSignal;
}

/**
 * Leak-free cross-validation strictly over `trainRows`:
 * fits preprocessor parameters independently inside every training fold.
 */
export async function crossValidateModelOnRows(
  params: CrossValidateParams
): Promise<CrossValidationSummary> {
  const {
    algoKey,
    trainRows,
    featureStats,
    targetColumn,
    taskType,
    droppedIdColumns,
    cvFolds,
    stratified,
    seed,
    hyperparameters,
    signal,
  } = params;

  checkAborted(signal);

  const rawTargets = trainRows.map((r) => (r[targetColumn] ?? '').trim());
  const foldSplits = createKFoldSplits(
    trainRows.length,
    rawTargets,
    taskType,
    cvFolds,
    seed,
    stratified
  );

  const foldMetrics: ModelMetrics[] = [];

  for (const fold of foldSplits) {
    checkAborted(signal);
    await yieldToBrowser();

    const fTrainRows = fold.trainIndices.map((idx) => trainRows[idx]);
    const fValRows = fold.valIndices.map((idx) => trainRows[idx]);

    // Safeguard for rare classification edge cases: verify fold train split has >=2 classes
    if (taskType === 'classification') {
      const clsSet = new Set(fTrainRows.map((r) => r[targetColumn].trim()));
      if (clsSet.size < 2) continue;
    }

    // Fit preprocessing strictly on fTrainRows (zero validation fold leakage)
    const foldPrep = fitPreprocessor({
      trainRows: fTrainRows,
      featureStats,
      targetColumn,
      taskType,
      droppedIdColumns,
      scalingMode: 'standard',
      testCount: fValRows.length,
      randomSeed: seed + fold.foldIndex * 17,
    });

    const XFoldTrain = transformRows(fTrainRows, foldPrep);
    const yFoldTrain = encodeTargets(
      fTrainRows,
      targetColumn,
      taskType,
      foldPrep.classLabels
    );
    const XFoldVal = transformRows(fValRows, foldPrep);
    const yFoldVal = encodeTargets(
      fValRows,
      targetColumn,
      taskType,
      foldPrep.classLabels
    );

    const numClasses = foldPrep.classLabels?.length ?? 2;
    const fitted = await fitSupervisedModel({
      algoKey,
      XTrain: XFoldTrain,
      yTrain: yFoldTrain,
      taskType,
      numClasses,
      preprocessor: foldPrep,
      hyperparameters,
      seed: seed + fold.foldIndex * 31,
    });

    const outs = XFoldVal.map((x) =>
      predictEncodedVector(fitted.weights, x, taskType, numClasses)
    );
    const yPred = outs.map((o) => o.value);

    if (taskType === 'regression') {
      foldMetrics.push(evaluateRegression(yFoldVal, yPred));
    } else {
      const yProbs = outs.map(
        (o) =>
          o.probs ?? foldPrep.classLabels!.map((_, idx) => (idx === o.value ? 1 : 0))
      );
      const { metrics } = evaluateClassification(
        yFoldVal,
        yPred,
        foldPrep.classLabels!,
        yProbs
      );
      foldMetrics.push(metrics);
    }
  }

  return summarizeCrossValidation(foldMetrics, taskType, stratified);
}

export interface OptimizeHpoParams {
  algoKey: SupervisedModelKey;
  trainRows: Record<string, string>[];
  featureStats: ColumnStat[];
  targetColumn: string;
  taskType: SupervisedTaskType;
  droppedIdColumns: string[];
  mode: HpoSearchMode;
  maxTrials: number;
  innerCvFolds: number;
  stratified: boolean;
  optimizationMetric: OptimizationMetric;
  seed: number;
  signal?: AbortSignal;
  onTrialProgress?: (trialIdx: number, totalTrials: number) => void;
}

/**
 * Grid or Random Search hyperparameter optimization strictly inside `trainRows`
 * using leak-free inner K-fold CV.
 */
export async function optimizeHyperparameters(params: OptimizeHpoParams): Promise<{
  bestParams: HyperparameterConfig;
  defaultParams: HyperparameterConfig;
  trials: HpoTrialResult[];
  bestCvScore: number;
  defaultCvScore: number;
}> {
  const {
    algoKey,
    trainRows,
    featureStats,
    targetColumn,
    taskType,
    droppedIdColumns,
    mode,
    maxTrials,
    innerCvFolds,
    stratified,
    optimizationMetric,
    seed,
    signal,
    onTrialProgress,
  } = params;

  const defaultParams = { ...DEFAULT_SUPERVISED_HYPERPARAMS[algoKey] };

  let candidateConfigs: HyperparameterConfig[];
  if (mode === 'grid') {
    const grid = SUPERVISED_GRID_SPACES[algoKey] ?? [defaultParams];
    const hasDef = grid.some((g) => JSON.stringify(g) === JSON.stringify(defaultParams));
    const ordered = hasDef ? grid : [defaultParams, ...grid];
    candidateConfigs = ordered.slice(0, Math.max(1, maxTrials));
  } else if (mode === 'random') {
    candidateConfigs = sampleRandomSearchConfigs(
      algoKey,
      Math.max(1, maxTrials),
      seed
    );
  } else {
    candidateConfigs = [defaultParams];
  }

  const trials: HpoTrialResult[] = [];
  let bestObj = -Infinity;
  let bestParams = { ...defaultParams };
  let bestCvScore = 0;
  let defaultCvScore = 0;

  for (let idx = 0; idx < candidateConfigs.length; idx++) {
    checkAborted(signal);
    const cfg = candidateConfigs[idx];
    const t0 = performance.now();

    const cvSummary = await crossValidateModelOnRows({
      algoKey,
      trainRows,
      featureStats,
      targetColumn,
      taskType,
      droppedIdColumns,
      cvFolds: innerCvFolds,
      stratified,
      seed: seed + idx * 53,
      hyperparameters: cfg,
      signal,
    });

    const durationMs = Math.max(1, Math.round(performance.now() - t0));
    const cvScore = getMetricValue(cvSummary.meanMetrics, optimizationMetric);
    const cvStd = getMetricValue(cvSummary.stdMetrics, optimizationMetric);
    const obj = toOptimizationObjective(cvSummary.meanMetrics, optimizationMetric);
    const isDef = JSON.stringify(cfg) === JSON.stringify(defaultParams);

    if (isDef || idx === 0) {
      defaultCvScore = cvScore;
    }

    trials.push({
      trialIndex: idx + 1,
      params: cfg,
      cvScore,
      cvStd: Number.isFinite(cvStd) ? cvStd : 0,
      durationMs,
      isDefault: isDef,
    });

    if (obj > bestObj) {
      bestObj = obj;
      bestParams = { ...cfg };
      bestCvScore = cvScore;
    }

    onTrialProgress?.(idx + 1, candidateConfigs.length);
  }

  return {
    bestParams,
    defaultParams,
    trials,
    bestCvScore,
    defaultCvScore,
  };
}
