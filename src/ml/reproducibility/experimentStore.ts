import { ALGORITHM_VERSIONS, DEFAULT_SUPERVISED_HYPERPARAMS } from '../models/hyperparameters';
import {
  AnyRunResult,
  ExperimentRecord,
  ParsedDataset,
  SOFTWARE_VERSION,
} from '../types';

const STORAGE_KEY = 'automl-experiments-v1';

// In-memory fallback for non-browser / Node test environments
let memoryFallback: ExperimentRecord[] = [];

export function buildExperimentRecord(
  run: AnyRunResult,
  dataset: ParsedDataset,
  sampleKey: string | null = null
): ExperimentRecord {
  const droppedIdColumns = run.preprocessor.droppedIdColumns;
  const featureCount = run.preprocessor.featureNames.length;
  const encodedFeatures = run.preprocessor.encodedFeatureCount;

  if (run.learningMode === 'supervised') {
    const { winner, benchmark, preprocessor, selection } = run;
    const hpoCfg = benchmark?.config;

    return {
      experimentId: `exp-${Date.now()}-${(run.randomSeed ?? 42).toString(16)}`,
      datasetFingerprint: run.datasetFingerprint ?? dataset.fingerprint,
      datasetName: run.datasetName,
      fileName: run.fileName,
      datasetDimensions: {
        rows: dataset.totalRows,
        columns: dataset.totalColumns,
        featureCount,
        encodedFeatures,
      },
      targetColumn: run.targetColumn,
      learningMode: 'supervised',
      taskType: run.taskType,
      selectedAlgorithm: winner.key,
      algorithmName: winner.name,
      algorithmVersion: winner.algorithmVersion ?? ALGORITHM_VERSIONS[winner.key],
      selectionStrategy: selection.selectionStrategy ?? 'heuristic_baseline',
      optimizationMetric: run.optimizationMetric ?? hpoCfg?.optimizationMetric,
      hyperparameters: winner.hyperparameters ?? DEFAULT_SUPERVISED_HYPERPARAMS[winner.key],
      isTuned: Boolean(winner.isTuned),
      hpoConfig: hpoCfg
        ? {
            mode: hpoCfg.hpoMode,
            maxTrials: hpoCfg.hpoMaxTrials,
            innerCvFolds: hpoCfg.innerCvFolds,
          }
        : undefined,
      preprocessingConfig: {
        missingNumericStrategy: 'median',
        missingCategoricalStrategy: 'mode',
        scaling: preprocessor.scalingMode ?? 'standard',
        encoding: 'OneHot (Top-20 + Other)',
        maxCategories: 20,
        droppedIdColumns: [...droppedIdColumns],
      },
      splitConfig: {
        testRatio: preprocessor.testRatio ?? 0.2,
        stratified: Boolean(preprocessor.stratifiedSplit),
        trainCount: preprocessor.trainCount,
        testCount: preprocessor.testCount,
      },
      cvConfig: winner.cvSummary
        ? {
            folds: winner.cvSummary.folds,
            stratified: winner.cvSummary.stratified,
          }
        : undefined,
      randomSeed: run.randomSeed ?? preprocessor.randomSeed ?? 42,
      validationMetrics: winner.cvSummary?.meanMetrics,
      testMetrics: winner.metrics,
      trainingDurationMs: run.totalDurationMs,
      predictionDurationMs: winner.predictionTimeMs,
      timestamp: run.createdAt,
      softwareVersion: SOFTWARE_VERSION,
      selectionReason: selection.reason,
      sampleKey,
    };
  }

  // Unsupervised record
  const { model, preprocessor, selection } = run;
  return {
    experimentId: `exp-${Date.now()}-${(run.randomSeed ?? 42).toString(16)}`,
    datasetFingerprint: run.datasetFingerprint ?? dataset.fingerprint,
    datasetName: run.datasetName,
    fileName: run.fileName,
    datasetDimensions: {
      rows: dataset.totalRows,
      columns: dataset.totalColumns,
      featureCount,
      encodedFeatures,
    },
    targetColumn: 'Unlabeled (No Target)',
    learningMode: 'unsupervised',
    taskType: run.taskType,
    selectedAlgorithm: model.key,
    algorithmName: model.name,
    algorithmVersion: ALGORITHM_VERSIONS[model.key],
    selectionStrategy: selection.isManualOverride ? 'manual' : 'heuristic_baseline',
    hyperparameters: {
      nInit: model.nInitUsed ?? 1,
      minSupport: model.minSupportUsed ?? 0.1,
      numClusters: model.numClusters ?? 0,
    },
    isTuned: false,
    preprocessingConfig: {
      missingNumericStrategy: 'median',
      missingCategoricalStrategy: 'mode',
      scaling: 'standard',
      encoding: 'OneHot (Top-20 + Other)',
      maxCategories: 20,
      droppedIdColumns: [...droppedIdColumns],
    },
    splitConfig: {
      testRatio: 0,
      stratified: false,
      trainCount: preprocessor.rowCount,
      testCount: 0,
    },
    randomSeed: run.randomSeed ?? 42,
    unsupervisedMetrics: {
      silhouetteScore: model.silhouetteScore,
      daviesBouldinIndex: model.daviesBouldinIndex,
      inertia: model.inertia,
      bic: model.bic,
      totalVarianceExplained2D: model.totalVarianceExplained2D,
      rulesCount: model.associationRules?.length,
    },
    trainingDurationMs: run.totalDurationMs,
    timestamp: run.createdAt,
    softwareVersion: SOFTWARE_VERSION,
    selectionReason: selection.reason,
    sampleKey,
  };
}

export function loadExperimentHistory(): ExperimentRecord[] {
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return [...memoryFallback];
    }
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as ExperimentRecord[]) : [];
  } catch {
    return [...memoryFallback];
  }
}

export function saveExperimentRecord(record: ExperimentRecord): ExperimentRecord[] {
  const existing = loadExperimentHistory();
  const deduped = existing.filter((r) => r.experimentId !== record.experimentId);
  const updated = [record, ...deduped].slice(0, 60);
  memoryFallback = updated;
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
    }
  } catch {
    // Ignore storage quota errors cleanly
  }
  return updated;
}

export function deleteExperimentRecord(experimentId: string): ExperimentRecord[] {
  const updated = loadExperimentHistory().filter((r) => r.experimentId !== experimentId);
  memoryFallback = updated;
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
    }
  } catch {
    // Ignore
  }
  return updated;
}

export function clearExperimentHistory(): ExperimentRecord[] {
  memoryFallback = [];
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      window.localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    // Ignore
  }
  return [];
}

export function exportExperimentsJson(records: ExperimentRecord[]): string {
  return JSON.stringify(
    {
      schemaVersion: SOFTWARE_VERSION,
      exportedAt: new Date().toISOString(),
      count: records.length,
      experiments: records,
    },
    null,
    2
  );
}
