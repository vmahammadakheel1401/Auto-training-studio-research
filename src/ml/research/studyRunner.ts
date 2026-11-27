import { predictEncodedVector, trainSingleAlgorithm } from '../algorithms';
import { runSupervisedBenchmark } from '../evaluation/benchmark';
import { getMetricValue } from '../evaluation/metrics';
import { checkAborted } from '../evaluation/hpo';
import { inspectAndSelectBestModel } from '../modelSelector';
import { getCandidateModelsForTask } from '../models/hyperparameters';
import { prepareTrainingData } from '../preprocessor';
import {
  BenchmarkConfig,
  ParsedDataset,
  StudyBenchmarkRow,
  SupervisedModelKey,
} from '../types';

export interface RunResearchStudyParams {
  datasets: { dataset: ParsedDataset; targetColumn: string }[];
  seed?: number;
  cvFolds?: number;
  testRatio?: number;
  signal?: AbortSignal;
  onProgress?: (status: string, completedSteps: number, totalSteps: number) => void;
}

function estimateArtifactMemoryKb(obj: unknown): number {
  try {
    const jsonBytes = JSON.stringify(obj).length * 2;
    return Number((jsonBytes / 1024).toFixed(1));
  } catch {
    return 0;
  }
}

/**
 * Controlled multi-dataset research benchmark comparing:
 *  1. Heuristic metadata-only baseline (`modelSelector.ts`)
 *  2. Validation-based CV AutoML (`benchmark.ts`)
 *  3. Individual supervised algorithms trained cleanly on the same split
 * Records unbiased holdout test metrics, training & inference latency, and artifact footprint.
 */
export async function runControlledResearchStudy(
  params: RunResearchStudyParams
): Promise<{
  rows: StudyBenchmarkRow[];
  generatedAt: string;
  seed: number;
}> {
  const {
    datasets,
    seed = 42,
    cvFolds = 5,
    testRatio = 0.2,
    signal,
    onProgress,
  } = params;

  const rows: StudyBenchmarkRow[] = [];
  let completedSteps = 0;
  const totalSteps = datasets.length * 4;

  for (const item of datasets) {
    checkAborted(signal);
    const { dataset, targetColumn } = item;
    const droppedIds = dataset.columnStats
      .filter((c) => c.isLikelyId && c.name !== targetColumn)
      .map((c) => c.name);

    const taskType =
      dataset.columnStats.find((c) => c.name === targetColumn)?.inferredType ===
      'numeric' &&
      (dataset.columnStats.find((c) => c.name === targetColumn)?.uniqueCount ?? 0) > 10
        ? 'regression'
        : 'classification';

    const optMetric = taskType === 'regression' ? 'r2' : 'f1';

    // 1) Heuristic baseline
    onProgress?.(
      `${dataset.label}: Evaluating heuristic baseline...`,
      ++completedSteps,
      totalSteps
    );
    const heuristicSel = inspectAndSelectBestModel({
      dataset,
      learningMode: 'supervised',
      targetColumn,
      droppedIdColumns: droppedIds,
      manualOverrideModel: null,
    });
    const heuristicKey = heuristicSel.autoRecommendedModelKey as SupervisedModelKey;
    const splitData = prepareTrainingData(dataset, targetColumn, taskType, droppedIds, {
      testRatio,
      seed,
    });
    const heuristicRes = await trainSingleAlgorithm(heuristicKey, splitData, { seed });
    const hPredStart = performance.now();
    splitData.XTest.forEach((x) =>
      predictEncodedVector(
        heuristicRes.weights,
        x,
        taskType,
        splitData.preprocessor.classLabels?.length ?? 2
      )
    );
    const hPredMs = Number((performance.now() - hPredStart).toFixed(2));

    rows.push({
      datasetName: dataset.label,
      taskType,
      rows: dataset.totalRows,
      features: splitData.preprocessor.featureNames.length,
      strategy: 'heuristic_baseline',
      algorithmKey: heuristicRes.key,
      algorithmName: heuristicRes.name,
      optimizationMetric: optMetric,
      validationScore: null,
      testPrimaryScore: getMetricValue(heuristicRes.metrics, optMetric),
      testMetrics: heuristicRes.metrics,
      trainingTimeMs: heuristicRes.trainingTimeMs,
      predictionTimeMs: hPredMs,
      estimatedMemoryKb: estimateArtifactMemoryKb(heuristicRes.weights),
      isTuned: false,
      seed,
    });

    // 2) Validation-based CV AutoML (with compact Random HPO)
    onProgress?.(
      `${dataset.label}: Running CV AutoML benchmarking...`,
      ++completedSteps,
      totalSteps
    );
    const benchConfig: BenchmarkConfig = {
      cvFolds,
      stratified: taskType === 'classification',
      testRatio,
      randomSeed: seed,
      optimizationMetric: optMetric,
      hpoMode: 'random',
      hpoMaxTrials: 3,
      innerCvFolds: Math.min(3, cvFolds),
    };
    const benchOut = await runSupervisedBenchmark({
      dataset,
      targetColumn,
      droppedIdColumns: droppedIds,
      config: benchConfig,
      signal,
    });
    const winner = benchOut.runResult.winner;
    const winnerCand = benchOut.runResult.benchmark?.candidates.find(
      (c) => c.key === winner.key
    );

    rows.push({
      datasetName: dataset.label,
      taskType,
      rows: dataset.totalRows,
      features: splitData.preprocessor.featureNames.length,
      strategy: 'cv_automl',
      algorithmKey: winner.key,
      algorithmName: winner.name,
      optimizationMetric: optMetric,
      validationScore: winnerCand ? Number(winnerCand.tunedCvScore.toFixed(4)) : null,
      testPrimaryScore: getMetricValue(winner.metrics, optMetric),
      testMetrics: winner.metrics,
      trainingTimeMs: benchOut.runResult.totalDurationMs,
      predictionTimeMs: winner.predictionTimeMs ?? 0.5,
      estimatedMemoryKb: estimateArtifactMemoryKb(winner.weights),
      isTuned: Boolean(winner.isTuned),
      seed,
    });

    // 3) All individual baseline models on exact same holdout split
    onProgress?.(
      `${dataset.label}: Recording individual candidate baselines...`,
      ++completedSteps,
      totalSteps
    );
    const candidates = getCandidateModelsForTask(taskType);
    for (const modelKey of candidates) {
      checkAborted(signal);
      const trained = benchOut.runResult.models.find((m) => m.key === modelKey);
      const candInfo = benchOut.runResult.benchmark?.candidates.find(
        (c) => c.key === modelKey
      );
      if (!trained) continue;

      rows.push({
        datasetName: dataset.label,
        taskType,
        rows: dataset.totalRows,
        features: splitData.preprocessor.featureNames.length,
        strategy: 'manual_model',
        algorithmKey: trained.key,
        algorithmName: trained.name,
        optimizationMetric: optMetric,
        validationScore: candInfo ? Number(candInfo.defaultCvScore.toFixed(4)) : null,
        testPrimaryScore: getMetricValue(trained.metrics, optMetric),
        testMetrics: trained.metrics,
        trainingTimeMs: trained.trainingTimeMs,
        predictionTimeMs: trained.predictionTimeMs ?? 0.5,
        estimatedMemoryKb: estimateArtifactMemoryKb(trained.weights),
        isTuned: false,
        seed,
      });
    }

    onProgress?.(`${dataset.label}: Completed`, ++completedSteps, totalSteps);
  }

  return {
    rows,
    generatedAt: new Date().toISOString(),
    seed,
  };
}

export function studyRowsToCsv(rows: StudyBenchmarkRow[]): string {
  const header = [
    'datasetName',
    'taskType',
    'rows',
    'features',
    'strategy',
    'algorithmKey',
    'algorithmName',
    'optimizationMetric',
    'validationScore',
    'testPrimaryScore',
    'r2',
    'rmse',
    'mae',
    'accuracy',
    'f1',
    'rocAuc',
    'trainingTimeMs',
    'predictionTimeMs',
    'estimatedMemoryKb',
    'isTuned',
    'seed',
  ];

  const lines = [header.join(',')];
  for (const r of rows) {
    lines.push(
      [
        JSON.stringify(r.datasetName),
        r.taskType,
        r.rows,
        r.features,
        r.strategy,
        r.algorithmKey,
        JSON.stringify(r.algorithmName),
        r.optimizationMetric,
        r.validationScore ?? '',
        r.testPrimaryScore,
        r.testMetrics.r2 ?? '',
        r.testMetrics.rmse ?? '',
        r.testMetrics.mae ?? '',
        r.testMetrics.accuracy ?? '',
        r.testMetrics.f1 ?? '',
        r.testMetrics.rocAuc ?? '',
        r.trainingTimeMs,
        r.predictionTimeMs,
        r.estimatedMemoryKb,
        r.isTuned,
        r.seed,
      ].join(',')
    );
  }
  return lines.join('\n');
}
