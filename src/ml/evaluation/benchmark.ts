import { trainSingleAlgorithm } from '../algorithms';
import { inferTaskType } from '../csvParser';
import { inspectAndSelectBestModel } from '../modelSelector';
import {
  DEFAULT_SUPERVISED_HYPERPARAMS,
  getCandidateModelsForTask,
} from '../models/hyperparameters';
import {
  encodeTargets,
  filterValidRows,
  fitPreprocessor,
  splitTrainTestRows,
  transformRows,
} from '../preprocessor';
import {
  AutoMLRunResult,
  BenchmarkCandidateResult,
  BenchmarkConfig,
  BenchmarkReport,
  ParsedDataset,
  SupervisedModelKey,
  SupervisedTaskType,
  TrainedModelResult,
} from '../types';
import {
  checkAborted,
  crossValidateModelOnRows,
  optimizeHyperparameters,
} from './hpo';
import {
  getMetricLabel,
  getMetricValue,
  toOptimizationObjective,
} from './metrics';

export interface BenchmarkProgressEvent {
  completedCandidates: number;
  totalCandidates: number;
  currentModelName: string;
  phase: 'cv_hpo' | 'final_refit';
}

export function defaultMetricForTask(taskType: SupervisedTaskType): BenchmarkConfig['optimizationMetric'] {
  return taskType === 'regression' ? 'r2' : 'f1';
}

export interface RunSupervisedBenchmarkParams {
  dataset: ParsedDataset;
  targetColumn: string;
  droppedIdColumns: string[];
  config: BenchmarkConfig;
  manualOverrideModel?: SupervisedModelKey | null;
  signal?: AbortSignal;
  onProgress?: (progress: BenchmarkProgressEvent) => void;
}

/**
 * Validation-based, leak-free AutoML benchmarking pipeline:
 * 1. Holds out a deterministic stratified/random test split (NEVER touched during selection/HPO).
 * 2. Evaluates all compatible candidate models with K-Fold / Stratified K-Fold CV strictly on trainRows.
 * 3. Runs inner-CV Grid/Random HPO strictly inside trainRows when enabled.
 * 4. Ranks candidates purely by CV validation score on the chosen OptimizationMetric.
 * 5. Refits final models on full trainRows and evaluates ONCE on unbiased holdout testRows.
 */
export async function runSupervisedBenchmark(
  params: RunSupervisedBenchmarkParams
): Promise<{
  runResult: AutoMLRunResult;
  trainRows: Record<string, string>[];
  testRows: Record<string, string>[];
  XTrain: number[][];
  yTrain: number[];
  XTest: number[][];
  yTest: number[];
}> {
  const {
    dataset,
    targetColumn,
    droppedIdColumns,
    config,
    manualOverrideModel = null,
    signal,
    onProgress,
  } = params;

  const overallStart = performance.now();
  checkAborted(signal);

  const taskType = inferTaskType(dataset, targetColumn);
  const cleanDrops = droppedIdColumns.filter((c) => c !== targetColumn);
  const validRows = filterValidRows(dataset, targetColumn, taskType);
  const droppedSet = new Set([...cleanDrops, targetColumn]);
  const featureStats = dataset.columnStats.filter((c) => !droppedSet.has(c.name));

  // Holdout split: `testRows` is completely isolated from model selection & HPO
  const { trainRows, testRows, stratified } = splitTrainTestRows(
    validRows,
    targetColumn,
    taskType,
    config.testRatio,
    config.randomSeed
  );

  const candidateKeys =
    config.candidateKeys && config.candidateKeys.length > 0
      ? config.candidateKeys
      : getCandidateModelsForTask(taskType);

  const effectiveCvFolds = Math.max(
    2,
    Math.min(config.cvFolds, Math.floor(trainRows.length / 2))
  );
  const effectiveInnerFolds = Math.max(
    2,
    Math.min(config.innerCvFolds, effectiveCvFolds)
  );

  const heuristicInfo = inspectAndSelectBestModel({
    dataset,
    learningMode: 'supervised',
    targetColumn,
    droppedIdColumns: cleanDrops,
    manualOverrideModel: null,
  });
  const heuristicBaselineKey = heuristicInfo.autoRecommendedModelKey as SupervisedModelKey;

  const candidateResults: BenchmarkCandidateResult[] = [];
  const total = candidateKeys.length;

  for (let idx = 0; idx < candidateKeys.length; idx++) {
    checkAborted(signal);
    const key = candidateKeys[idx];

    onProgress?.({
      completedCandidates: idx,
      totalCandidates: total,
      currentModelName: key,
      phase: 'cv_hpo',
    });

    const tCand0 = performance.now();
    const defaultParams = { ...DEFAULT_SUPERVISED_HYPERPARAMS[key] };

    // Always measure default CV score so users can see HPO vs Default cleanly
    const defaultCv = await crossValidateModelOnRows({
      algoKey: key,
      trainRows,
      featureStats,
      targetColumn,
      taskType,
      droppedIdColumns: cleanDrops,
      cvFolds: effectiveCvFolds,
      stratified: config.stratified && taskType === 'classification',
      seed: config.randomSeed,
      hyperparameters: defaultParams,
      signal,
    });

    const defaultCvScore = getMetricValue(
      defaultCv.meanMetrics,
      config.optimizationMetric
    );

    let bestParams = { ...defaultParams };
    let tunedCvSummary = defaultCv;
    let tunedCvScore = defaultCvScore;
    let hpoTrials = undefined;
    let isTuned = false;

    if (config.hpoMode !== 'none' && config.hpoMaxTrials > 1) {
      const hpo = await optimizeHyperparameters({
        algoKey: key,
        trainRows,
        featureStats,
        targetColumn,
        taskType,
        droppedIdColumns: cleanDrops,
        mode: config.hpoMode,
        maxTrials: config.hpoMaxTrials,
        innerCvFolds: effectiveInnerFolds,
        stratified: config.stratified && taskType === 'classification',
        optimizationMetric: config.optimizationMetric,
        seed: config.randomSeed + idx * 101,
        signal,
      });

      const tunedDiffers =
        JSON.stringify(hpo.bestParams) !== JSON.stringify(defaultParams);

      if (tunedDiffers) {
        // Re-evaluate tuned params with outer CV folds for unbiased candidate comparison
        const outerTunedCv = await crossValidateModelOnRows({
          algoKey: key,
          trainRows,
          featureStats,
          targetColumn,
          taskType,
          droppedIdColumns: cleanDrops,
          cvFolds: effectiveCvFolds,
          stratified: config.stratified && taskType === 'classification',
          seed: config.randomSeed,
          hyperparameters: hpo.bestParams,
          signal,
        });
        const outerScore = getMetricValue(
          outerTunedCv.meanMetrics,
          config.optimizationMetric
        );
        const outerObj = toOptimizationObjective(
          outerTunedCv.meanMetrics,
          config.optimizationMetric
        );
        const defObj = toOptimizationObjective(
          defaultCv.meanMetrics,
          config.optimizationMetric
        );

        if (outerObj >= defObj) {
          bestParams = hpo.bestParams;
          tunedCvSummary = outerTunedCv;
          tunedCvScore = outerScore;
          isTuned = true;
        }
      }

      hpoTrials = hpo.trials;
    }

    const candTimeMs = Math.max(1, Math.round(performance.now() - tCand0));

    candidateResults.push({
      key,
      name: key,
      sklearnName: key,
      family: '',
      rank: 0,
      isWinner: false,
      isTuned,
      defaultParams,
      bestParams,
      defaultCvScore,
      tunedCvScore,
      selectionMetric: config.optimizationMetric,
      cvSummary: tunedCvSummary,
      hpoTrials,
      trainingTimeMs: candTimeMs,
    });
  }

  checkAborted(signal);

  // Rank candidates strictly by CV validation objective (test set NEVER consulted)
  candidateResults.sort((a, b) => {
    const objA = toOptimizationObjective(a.cvSummary.meanMetrics, config.optimizationMetric);
    const objB = toOptimizationObjective(b.cvSummary.meanMetrics, config.optimizationMetric);
    if (Math.abs(objB - objA) > 1e-6) return objB - objA;
    // Tie-breaker: faster training time
    return a.trainingTimeMs - b.trainingTimeMs;
  });

  const autoWinnerKey = candidateResults[0].key;
  const selectedKey =
    manualOverrideModel && candidateKeys.includes(manualOverrideModel)
      ? manualOverrideModel
      : autoWinnerKey;

  candidateResults.forEach((cand, idx) => {
    cand.rank = idx + 1;
    cand.isWinner = cand.key === selectedKey;
  });

  // Fit final preprocessor strictly on full `trainRows` and evaluate candidates on holdout `testRows`
  onProgress?.({
    completedCandidates: total,
    totalCandidates: total,
    currentModelName: selectedKey,
    phase: 'final_refit',
  });

  const finalPreprocessor = fitPreprocessor({
    trainRows,
    featureStats,
    targetColumn,
    taskType,
    droppedIdColumns: cleanDrops,
    scalingMode: 'standard',
    testCount: testRows.length,
    stratifiedSplit: stratified,
    testRatio: config.testRatio,
    randomSeed: config.randomSeed,
  });

  const XTrain = transformRows(trainRows, finalPreprocessor);
  const XTest = transformRows(testRows, finalPreprocessor);
  const yTrain = encodeTargets(
    trainRows,
    targetColumn,
    taskType,
    finalPreprocessor.classLabels
  );
  const yTest = encodeTargets(
    testRows,
    targetColumn,
    taskType,
    finalPreprocessor.classLabels
  );

  const splitData = {
    preprocessor: finalPreprocessor,
    XTrain,
    yTrain,
    XTest,
    yTest,
    trainRows,
    testRows,
  };

  const trainedModels: TrainedModelResult[] = [];
  for (const cand of candidateResults) {
    checkAborted(signal);
    const trained = await trainSingleAlgorithm(cand.key, splitData, {
      hyperparameters: cand.bestParams,
      seed: config.randomSeed,
    });
    const finalModel: TrainedModelResult = {
      ...trained,
      cvSummary: cand.cvSummary,
      isTuned: cand.isTuned,
      isWinner: cand.key === selectedKey,
      primaryScore: getMetricValue(trained.metrics, config.optimizationMetric),
    };
    cand.name = trained.name;
    cand.sklearnName = trained.sklearnName;
    cand.family = trained.family;
    trainedModels.push(finalModel);
  }

  const winner =
    trainedModels.find((m) => m.key === selectedKey) ?? trainedModels[0];
  const autoCand = candidateResults[0];
  const runnerUpCand = candidateResults[1];
  const heuristicCand = candidateResults.find((c) => c.key === heuristicBaselineKey);

  const metricLabel = getMetricLabel(config.optimizationMetric);
  const formatVal = (v: number) =>
    config.optimizationMetric === 'accuracy' ||
    config.optimizationMetric === 'precision' ||
    config.optimizationMetric === 'recall' ||
    config.optimizationMetric === 'f1' ||
    config.optimizationMetric === 'roc_auc'
      ? `${(v * 100).toFixed(2)}%`
      : v.toFixed(4);

  const runnerUpClause = runnerUpCand
    ? ` outperforming runner-up ${runnerUpCand.name} (${formatVal(runnerUpCand.tunedCvScore)})`
    : '';
  const hpoClause = autoCand.isTuned
    ? ` after ${config.hpoMode} hyperparameter search improved CV ${metricLabel} from ${formatVal(
        autoCand.defaultCvScore
      )} to ${formatVal(autoCand.tunedCvScore)}`
    : '';
  const heuristicClause =
    heuristicBaselineKey === autoWinnerKey
      ? ` Matches the metadata heuristic recommendation.`
      : heuristicCand
      ? ` Differs from metadata heuristic (${heuristicCand.name}, CV ${metricLabel} = ${formatVal(
          heuristicCand.tunedCvScore
        )}).`
      : '';

  const selectionExplanation = `Selected ${autoCand.name} via ${effectiveCvFolds}-fold ${
    config.stratified && taskType === 'classification' ? 'stratified ' : ''
  }cross-validation on the training split (mean CV ${metricLabel} = ${formatVal(
    autoCand.tunedCvScore
  )}${runnerUpClause})${hpoClause}. Holdout test evaluation (${testRows.length} rows) was isolated strictly for final unbiased reporting.${heuristicClause}`;

  const totalBenchmarkTimeMs = Math.max(
    1,
    Math.round(performance.now() - overallStart)
  );

  const report: BenchmarkReport = {
    config: {
      ...config,
      cvFolds: effectiveCvFolds,
      innerCvFolds: effectiveInnerFolds,
    },
    candidates: candidateResults,
    winnerKey: selectedKey,
    heuristicBaselineKey,
    heuristicMatchesWinner: heuristicBaselineKey === autoWinnerKey,
    selectionExplanation,
    totalBenchmarkTimeMs,
  };

  const runResult: AutoMLRunResult = {
    runId: `bench-${Date.now()}`,
    learningMode: 'supervised',
    datasetName: dataset.label,
    fileName: dataset.fileName,
    datasetFingerprint: dataset.fingerprint,
    taskType,
    targetColumn,
    preprocessor: finalPreprocessor,
    models: trainedModels,
    winner,
    selection: {
      learningMode: 'supervised',
      taskType,
      selectedModelKey: selectedKey,
      autoRecommendedModelKey: autoWinnerKey,
      selectionStrategy:
        manualOverrideModel && manualOverrideModel !== autoWinnerKey
          ? 'manual'
          : 'cv_benchmark',
      isManualOverride: selectedKey !== autoWinnerKey,
      reason: selectionExplanation,
      signals: [
        `${effectiveCvFolds}-Fold ${config.stratified && taskType === 'classification' ? 'Stratified ' : ''}CV`,
        `Metric: ${metricLabel}`,
        config.hpoMode === 'none' ? 'Default Params' : `HPO: ${config.hpoMode}`,
        `Seed: ${config.randomSeed}`,
      ],
    },
    benchmark: report,
    optimizationMetric: config.optimizationMetric,
    randomSeed: config.randomSeed,
    totalDurationMs: totalBenchmarkTimeMs,
    createdAt: new Date().toISOString(),
  };

  return {
    runResult,
    trainRows,
    testRows,
    XTrain,
    yTrain,
    XTest,
    yTest,
  };
}
