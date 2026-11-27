import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  ChevronDown,
  Cpu,
  Moon,
  Sun,
} from 'lucide-react';
import { StepBenchmark } from './components/StepBenchmark';
import { StepExperimentHistory } from './components/StepExperimentHistory';
import { StepExplainability } from './components/StepExplainability';
import { StepModelOutput } from './components/StepModelOutput';
import { StepPredictExport } from './components/StepPredictExport';
import { StepUploadAudit } from './components/StepUploadAudit';
import { buildDatasetFromCSV, inferTaskType } from './ml/csvParser';
import {
  BenchmarkProgressEvent,
  defaultMetricForTask,
  runSupervisedBenchmark,
} from './ml/evaluation/benchmark';
import { BenchmarkCancelledError } from './ml/evaluation/hpo';
import { computeGlobalExplanation } from './ml/explainability/explainer';
import {
  inferInitialLearningMode,
  inspectAndSelectBestModel,
} from './ml/modelSelector';
import {
  buildExperimentRecord,
  clearExperimentHistory,
  deleteExperimentRecord,
  loadExperimentHistory,
  saveExperimentRecord,
} from './ml/reproducibility/experimentStore';
import {
  loadSampleDataset,
  SAMPLE_DATASET_META,
  SampleDatasetKey,
} from './ml/sampleDatasets';
import {
  AnyRunResult,
  AutoMLRunResult,
  BenchmarkConfig,
  ExperimentRecord,
  LearningMode,
  ModelAlgorithmKey,
  ParsedDataset,
  SupervisedModelKey,
  UnsupervisedModelKey,
} from './ml/types';
import {
  prepareUnsupervisedData,
  trainUnsupervisedAlgorithm,
} from './ml/unsupervised';

type WorkflowStep = 1 | 2 | 3 | 4 | 5 | 6 | 7;

const STEPS: { step: WorkflowStep; label: string }[] = [
  { step: 1, label: '1. Upload & Audit' },
  { step: 2, label: '2. AutoML Benchmarking' },
  { step: 3, label: '3. Model Evaluation' },
  { step: 4, label: '4. Explainable AI' },
  { step: 5, label: '5. Predictions' },
  { step: 6, label: '6. Experiment History' },
  { step: 7, label: '7. Export & Reproducibility' },
];

const SAMPLE_KEYS: SampleDatasetKey[] = [
  'house_prices',
  'customer_churn',
  'customer_segmentation',
  'market_basket',
];

interface SplitContext {
  XTrain: number[][];
  XTest: number[][];
  yTest: number[];
  testRows: Record<string, string>[];
}

function makeDefaultConfig(
  ds: ParsedDataset,
  target: string,
  prevSeed = 42
): BenchmarkConfig {
  const inferred = inferTaskType(ds, target);
  return {
    cvFolds: 5,
    stratified: inferred === 'classification',
    testRatio: 0.2,
    randomSeed: prevSeed,
    optimizationMetric: defaultMetricForTask(inferred),
    hpoMode: 'random',
    hpoMaxTrials: 3,
    innerCvFolds: 3,
  };
}

export default function App() {
  const initialDataset = useMemo(() => loadSampleDataset('house_prices'), []);
  const [isDarkMode, setIsDarkMode] = useState(() => {
    const savedTheme = window.localStorage.getItem('automl-theme');
    return savedTheme
      ? savedTheme === 'dark'
      : window.matchMedia('(prefers-color-scheme: dark)').matches;
  });

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDarkMode);
    window.localStorage.setItem('automl-theme', isDarkMode ? 'dark' : 'light');
  }, [isDarkMode]);

  const [activeStep, setActiveStep] = useState<WorkflowStep>(1);
  const [dataset, setDataset] = useState<ParsedDataset | null>(initialDataset);
  const [activeSampleKey, setActiveSampleKey] = useState<SampleDatasetKey | null>(
    'house_prices'
  );
  const [parseError, setParseError] = useState<string | null>(null);
  const [reproNotice, setReproNotice] = useState<string | null>(null);

  const [learningMode, setLearningMode] = useState<LearningMode>('supervised');
  const [targetColumn, setTargetColumn] = useState<string>(
    initialDataset.defaultTarget
  );
  const [droppedIdColumns, setDroppedIdColumns] = useState<string[]>(() =>
    initialDataset.columnStats
      .filter((c) => c.isLikelyId && c.name !== initialDataset.defaultTarget)
      .map((c) => c.name)
  );
  const [manualOverrideModel, setManualOverrideModel] =
    useState<ModelAlgorithmKey | null>(null);

  const [benchmarkConfig, setBenchmarkConfig] = useState<BenchmarkConfig>(() =>
    makeDefaultConfig(initialDataset, initialDataset.defaultTarget, 42)
  );

  const [isTraining, setIsTraining] = useState(false);
  const [progress, setProgress] = useState<BenchmarkProgressEvent | null>(null);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [runResult, setRunResult] = useState<AnyRunResult | null>(null);
  const [splitContext, setSplitContext] = useState<SplitContext | null>(null);

  const [experiments, setExperiments] = useState<ExperimentRecord[]>(() =>
    loadExperimentHistory()
  );

  const [sampleMenuOpen, setSampleMenuOpen] = useState(false);
  const sampleMenuRef = useRef<HTMLDivElement>(null);
  const runSeqRef = useRef(0);
  const abortControllerRef = useRef<AbortController | null>(null);

  const inferredTaskType = useMemo(() => {
    if (!dataset) return 'regression' as const;
    return inferTaskType(dataset, targetColumn);
  }, [dataset, targetColumn]);

  const executeExperiment = useCallback(
    async (params: {
      ds: ParsedDataset;
      sampleKey: SampleDatasetKey | null;
      mode: LearningMode;
      target: string;
      droppedIds: string[];
      overrideModel: ModelAlgorithmKey | null;
      config: BenchmarkConfig;
    }) => {
      const { ds, sampleKey, mode, target, droppedIds, overrideModel, config } =
        params;

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;
      const seq = ++runSeqRef.current;

      setIsTraining(true);
      setProgress(null);
      setTrainError(null);
      setReproNotice(null);
      const overallStart = performance.now();

      try {
        if (mode === 'unsupervised') {
          const selection = inspectAndSelectBestModel({
            dataset: ds,
            learningMode: 'unsupervised',
            targetColumn: target,
            droppedIdColumns: droppedIds,
            manualOverrideModel: overrideModel,
          });
          const prepared = prepareUnsupervisedData(ds, droppedIds);
          const modelRes = await trainUnsupervisedAlgorithm(
            selection.selectedModelKey as UnsupervisedModelKey,
            prepared,
            { seed: config.randomSeed }
          );
          if (seq !== runSeqRef.current || controller.signal.aborted) return;

          const totalDurationMs = Math.max(
            1,
            Math.round(performance.now() - overallStart)
          );

          const finalRun: AnyRunResult = {
            runId: `run-${Date.now()}`,
            learningMode: 'unsupervised',
            datasetName: ds.label,
            fileName: ds.fileName,
            datasetFingerprint: ds.fingerprint,
            taskType: modelRes.unsupervisedTask,
            preprocessor: prepared.preprocessor,
            model: modelRes,
            selection,
            randomSeed: config.randomSeed,
            totalDurationMs,
            createdAt: new Date().toISOString(),
          };

          setSplitContext(null);
          setRunResult(finalRun);
          setExperiments(
            saveExperimentRecord(buildExperimentRecord(finalRun, ds, sampleKey))
          );
          return;
        }

        // Supervised CV Benchmarking + HPO + Holdout Isolation + Explainability
        const bench = await runSupervisedBenchmark({
          dataset: ds,
          targetColumn: target,
          droppedIdColumns: droppedIds,
          config,
          manualOverrideModel: overrideModel as SupervisedModelKey | null,
          signal: controller.signal,
          onProgress: (ev) => {
            if (seq === runSeqRef.current) setProgress(ev);
          },
        });
        if (seq !== runSeqRef.current || controller.signal.aborted) return;

        const globalExplanation = computeGlobalExplanation({
          run: bench.runResult,
          XTrain: bench.XTrain,
          XTest: bench.XTest,
          yTest: bench.yTest,
          testRows: bench.testRows,
          optimizationMetric: config.optimizationMetric,
        });

        const enrichedRun: AutoMLRunResult = {
          ...bench.runResult,
          globalExplanation,
        };

        setSplitContext({
          XTrain: bench.XTrain,
          XTest: bench.XTest,
          yTest: bench.yTest,
          testRows: bench.testRows,
        });
        setRunResult(enrichedRun);
        setExperiments(
          saveExperimentRecord(buildExperimentRecord(enrichedRun, ds, sampleKey))
        );
      } catch (err) {
        if (seq !== runSeqRef.current) return;
        if (err instanceof BenchmarkCancelledError) {
          setTrainError('Benchmark run cancelled by user.');
        } else {
          setRunResult(null);
          setSplitContext(null);
          setTrainError(
            err instanceof Error
              ? err.message
              : 'Model execution failed unexpectedly.'
          );
        }
      } finally {
        if (seq === runSeqRef.current) {
          setIsTraining(false);
          setProgress(null);
        }
      }
    },
    []
  );

  // Initial mount benchmark on default sample dataset
  useEffect(() => {
    const initialDrops = initialDataset.columnStats
      .filter((c) => c.isLikelyId && c.name !== initialDataset.defaultTarget)
      .map((c) => c.name);
    const initialCfg = makeDefaultConfig(
      initialDataset,
      initialDataset.defaultTarget,
      42
    );
    void executeExperiment({
      ds: initialDataset,
      sampleKey: 'house_prices',
      mode: 'supervised',
      target: initialDataset.defaultTarget,
      droppedIds: initialDrops,
      overrideModel: null,
      config: initialCfg,
    });
    return () => {
      abortControllerRef.current?.abort();
    };
  }, [executeExperiment, initialDataset]);

  const applyNewDataset = useCallback(
    (
      nextDataset: ParsedDataset,
      sampleKey: SampleDatasetKey | null,
      explicitMode?: LearningMode,
      jumpToBenchmark = true
    ) => {
      const nextMode = inferInitialLearningMode(nextDataset, explicitMode);
      const nextTarget = nextDataset.defaultTarget;
      const autoDrops = nextDataset.columnStats
        .filter(
          (c) =>
            c.isLikelyId &&
            (nextMode === 'unsupervised' || c.name !== nextTarget)
        )
        .map((c) => c.name);
      const nextConfig = makeDefaultConfig(
        nextDataset,
        nextTarget,
        benchmarkConfig.randomSeed
      );

      setDataset(nextDataset);
      setActiveSampleKey(sampleKey);
      setParseError(null);
      setReproNotice(null);
      setLearningMode(nextMode);
      setTargetColumn(nextTarget);
      setDroppedIdColumns(autoDrops);
      setManualOverrideModel(null);
      setBenchmarkConfig(nextConfig);

      if (jumpToBenchmark) {
        setActiveStep(2);
      }

      void executeExperiment({
        ds: nextDataset,
        sampleKey,
        mode: nextMode,
        target: nextTarget,
        droppedIds: autoDrops,
        overrideModel: null,
        config: nextConfig,
      });
    },
    [benchmarkConfig.randomSeed, executeExperiment]
  );

  const handleSelectSample = useCallback(
    (key: SampleDatasetKey) => {
      const meta = SAMPLE_DATASET_META[key];
      const loaded = loadSampleDataset(key);
      applyNewDataset(loaded, key, meta.learningMode, true);
      setSampleMenuOpen(false);
    },
    [applyNewDataset]
  );

  const handleUploadFile = useCallback(
    (file: File) => {
      if (
        !file.name.toLowerCase().endsWith('.csv') &&
        file.type !== 'text/csv'
      ) {
        setParseError('Please upload a valid .csv file.');
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const text = String(reader.result ?? '');
          const parsed = buildDatasetFromCSV(text, file.name);
          applyNewDataset(parsed, null, undefined, true);
        } catch (err) {
          setParseError(
            err instanceof Error ? err.message : 'Unable to parse CSV file.'
          );
        }
      };
      reader.onerror = () => {
        setParseError('Failed to read the selected CSV file.');
      };
      reader.readAsText(file);
    },
    [applyNewDataset]
  );

  const handleChangeLearningMode = useCallback(
    (nextMode: LearningMode) => {
      if (!dataset || nextMode === learningMode) return;
      const nextDrops = dataset.columnStats
        .filter(
          (c) =>
            c.isLikelyId &&
            (nextMode === 'unsupervised' || c.name !== targetColumn)
        )
        .map((c) => c.name);

      setLearningMode(nextMode);
      setDroppedIdColumns(nextDrops);
      setManualOverrideModel(null);

      void executeExperiment({
        ds: dataset,
        sampleKey: activeSampleKey,
        mode: nextMode,
        target: targetColumn,
        droppedIds: nextDrops,
        overrideModel: null,
        config: benchmarkConfig,
      });
    },
    [
      dataset,
      learningMode,
      targetColumn,
      activeSampleKey,
      benchmarkConfig,
      executeExperiment,
    ]
  );

  const handleChangeTarget = useCallback(
    (nextTarget: string) => {
      if (!dataset) return;
      const nextDrops = droppedIdColumns.filter((c) => c !== nextTarget);
      const nextTask = inferTaskType(dataset, nextTarget);
      const nextConfig: BenchmarkConfig = {
        ...benchmarkConfig,
        stratified: nextTask === 'classification',
        optimizationMetric: defaultMetricForTask(nextTask),
      };

      setTargetColumn(nextTarget);
      setDroppedIdColumns(nextDrops);
      setManualOverrideModel(null);
      setBenchmarkConfig(nextConfig);

      void executeExperiment({
        ds: dataset,
        sampleKey: activeSampleKey,
        mode: learningMode,
        target: nextTarget,
        droppedIds: nextDrops,
        overrideModel: null,
        config: nextConfig,
      });
    },
    [
      dataset,
      droppedIdColumns,
      benchmarkConfig,
      activeSampleKey,
      learningMode,
      executeExperiment,
    ]
  );

  const handleToggleDropColumn = useCallback(
    (colName: string) => {
      if (!dataset) return;
      const nextDrops = droppedIdColumns.includes(colName)
        ? droppedIdColumns.filter((c) => c !== colName)
        : [...droppedIdColumns, colName];
      setDroppedIdColumns(nextDrops);

      void executeExperiment({
        ds: dataset,
        sampleKey: activeSampleKey,
        mode: learningMode,
        target: targetColumn,
        droppedIds: nextDrops,
        overrideModel: manualOverrideModel,
        config: benchmarkConfig,
      });
    },
    [
      dataset,
      droppedIdColumns,
      activeSampleKey,
      learningMode,
      targetColumn,
      manualOverrideModel,
      benchmarkConfig,
      executeExperiment,
    ]
  );

  const handleRunBenchmark = useCallback(() => {
    if (!dataset) return;
    void executeExperiment({
      ds: dataset,
      sampleKey: activeSampleKey,
      mode: learningMode,
      target: targetColumn,
      droppedIds: droppedIdColumns,
      overrideModel: manualOverrideModel,
      config: benchmarkConfig,
    });
  }, [
    dataset,
    activeSampleKey,
    learningMode,
    targetColumn,
    droppedIdColumns,
    manualOverrideModel,
    benchmarkConfig,
    executeExperiment,
  ]);

  const handleCancelBenchmark = useCallback(() => {
    abortControllerRef.current?.abort();
  }, []);

  /**
   * Switches active supervised candidate instantly from the benchmarked `runResult.models`
   * (or trains unsupervised algorithm when in unsupervised mode).
   */
  const handleSelectCandidateModel = useCallback(
    (key: ModelAlgorithmKey | null) => {
      if (!dataset) return;
      setManualOverrideModel(key);

      if (
        learningMode === 'supervised' &&
        runResult?.learningMode === 'supervised' &&
        splitContext
      ) {
        const autoBestKey = runResult.selection.autoRecommendedModelKey;
        const targetKey = (key ?? autoBestKey) as SupervisedModelKey;
        const matchedWinner = runResult.models.find((m) => m.key === targetKey);

        if (matchedWinner) {
          const updatedModels = runResult.models.map((m) => ({
            ...m,
            isWinner: m.key === targetKey,
          }));
          const updatedWinner = updatedModels.find((m) => m.key === targetKey)!;
          const updatedBenchmark = runResult.benchmark
            ? {
                ...runResult.benchmark,
                winnerKey: targetKey,
                candidates: runResult.benchmark.candidates.map((c) => ({
                  ...c,
                  isWinner: c.key === targetKey,
                })),
              }
            : undefined;

          const baseSwitched: AutoMLRunResult = {
            ...runResult,
            models: updatedModels,
            winner: updatedWinner,
            benchmark: updatedBenchmark,
            selection: {
              ...runResult.selection,
              selectedModelKey: targetKey,
              isManualOverride: targetKey !== autoBestKey,
              selectionStrategy:
                targetKey !== autoBestKey ? 'manual' : 'cv_benchmark',
            },
          };

          const updatedGlobalExp = computeGlobalExplanation({
            run: baseSwitched,
            XTrain: splitContext.XTrain,
            XTest: splitContext.XTest,
            yTest: splitContext.yTest,
            testRows: splitContext.testRows,
            optimizationMetric: benchmarkConfig.optimizationMetric,
          });

          const finalSwitched: AutoMLRunResult = {
            ...baseSwitched,
            globalExplanation: updatedGlobalExp,
          };

          setRunResult(finalSwitched);
          setExperiments(
            saveExperimentRecord(
              buildExperimentRecord(finalSwitched, dataset, activeSampleKey)
            )
          );
          return;
        }
      }

      // Fallback (unsupervised switch or no cached splitContext)
      void executeExperiment({
        ds: dataset,
        sampleKey: activeSampleKey,
        mode: learningMode,
        target: targetColumn,
        droppedIds: droppedIdColumns,
        overrideModel: key,
        config: benchmarkConfig,
      });
    },
    [
      dataset,
      learningMode,
      runResult,
      splitContext,
      benchmarkConfig,
      activeSampleKey,
      targetColumn,
      droppedIdColumns,
      executeExperiment,
    ]
  );

  const handleReproduceExperiment = useCallback(
    (record: ExperimentRecord) => {
      let targetDs: ParsedDataset | null = null;
      let nextSampleKey: SampleDatasetKey | null = null;

      if (
        record.sampleKey &&
        SAMPLE_KEYS.includes(record.sampleKey as SampleDatasetKey)
      ) {
        nextSampleKey = record.sampleKey as SampleDatasetKey;
        targetDs = loadSampleDataset(nextSampleKey);
      } else if (dataset && dataset.fingerprint === record.datasetFingerprint) {
        targetDs = dataset;
        nextSampleKey = activeSampleKey;
      }

      if (!targetDs) {
        setReproNotice(
          `Cannot replay custom CSV "${record.fileName}" automatically because it is not currently loaded (expected fingerprint ${record.datasetFingerprint}). Please upload "${record.fileName}" first, then click Reproduce again.`
        );
        return;
      }

      const nextMode = record.learningMode;
      const nextTarget =
        nextMode === 'supervised' ? record.targetColumn : targetDs.defaultTarget;
      const nextDrops = [...record.preprocessingConfig.droppedIdColumns];
      const nextOverride =
        record.selectionStrategy === 'manual' ? record.selectedAlgorithm : null;

      const nextConfig: BenchmarkConfig = {
        cvFolds: record.cvConfig?.folds ?? 5,
        stratified:
          record.cvConfig?.stratified ?? record.splitConfig.stratified ?? false,
        testRatio: record.splitConfig.testRatio || 0.2,
        randomSeed: record.randomSeed,
        optimizationMetric:
          record.optimizationMetric ??
          (record.taskType === 'regression' ? 'r2' : 'f1'),
        hpoMode: record.hpoConfig?.mode ?? 'none',
        hpoMaxTrials: record.hpoConfig?.maxTrials ?? 3,
        innerCvFolds: record.hpoConfig?.innerCvFolds ?? 3,
      };

      setReproNotice(null);
      setDataset(targetDs);
      setActiveSampleKey(nextSampleKey);
      setLearningMode(nextMode);
      setTargetColumn(nextTarget);
      setDroppedIdColumns(nextDrops);
      setManualOverrideModel(nextOverride);
      setBenchmarkConfig(nextConfig);
      setActiveStep(2);

      void executeExperiment({
        ds: targetDs,
        sampleKey: nextSampleKey,
        mode: nextMode,
        target: nextTarget,
        droppedIds: nextDrops,
        overrideModel: nextOverride,
        config: nextConfig,
      });
    },
    [dataset, activeSampleKey, executeExperiment]
  );

  const handleDeleteExperiment = useCallback((experimentId: string) => {
    setExperiments(deleteExperimentRecord(experimentId));
  }, []);

  const handleClearHistory = useCallback(() => {
    setExperiments(clearExperimentHistory());
  }, []);

  const canAccessStep = (step: WorkflowStep): boolean => {
    if (step === 1 || step === 6) return true;
    if (step === 2) return dataset !== null;
    if (step === 3 || step === 5 || step === 7) return runResult !== null;
    if (step === 4) {
      return (
        runResult !== null &&
        (runResult.learningMode === 'unsupervised' || splitContext !== null)
      );
    }
    return false;
  };

  const autoSelectedModelName = runResult
    ? runResult.learningMode === 'supervised'
      ? runResult.winner.name
      : runResult.model.name
    : undefined;

  return (
    <div className="app-shell min-h-screen flex flex-col">
      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-xs border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-6">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-indigo-600 text-white flex items-center justify-center shrink-0">
              <Cpu className="w-4 h-4" />
            </div>
            <div className="flex items-center gap-3 min-w-0">
              <span className="text-base sm:text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0">
                AutoML Studio
              </span>
              <span className="hidden md:inline-flex items-center px-2.5 py-0.5 rounded-md border border-slate-200 bg-slate-50 text-xs font-medium text-slate-600 whitespace-nowrap shrink-0">
                CV Benchmarking · SHAP Explainability · Reproducibility
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setIsDarkMode((dark) => !dark)}
              aria-pressed={isDarkMode}
              aria-label="Toggle dark mode"
              className="inline-flex items-center gap-2 px-3 py-2 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs sm:text-sm font-medium text-slate-800 transition-colors whitespace-nowrap cursor-pointer"
            >
              {isDarkMode ? (
                <Sun className="w-4 h-4 text-amber-500" />
              ) : (
                <Moon className="w-4 h-4 text-slate-500" />
              )}
              <span className="hidden sm:inline">Dark mode</span>
            </button>

            <div className="relative shrink-0" ref={sampleMenuRef}>
              <button
                type="button"
                disabled={isTraining}
                onClick={() => setSampleMenuOpen((o) => !o)}
                className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs sm:text-sm font-medium text-slate-800 transition-colors whitespace-nowrap shrink-0 disabled:opacity-50 cursor-pointer"
              >
                <span>Load Sample Data</span>
                <ChevronDown className="w-4 h-4 text-slate-500" />
              </button>

              {sampleMenuOpen && (
                <>
                  <div
                    className="fixed inset-0 z-10"
                    onClick={() => setSampleMenuOpen(false)}
                  />
                  <div className="absolute right-0 mt-2 w-80 rounded-xl border border-slate-200 bg-white shadow-lg py-1.5 z-20">
                    <div className="px-3.5 py-1.5 text-[11px] font-semibold text-slate-400">
                      Sample Datasets (Supervised & Unsupervised)
                    </div>
                    {SAMPLE_KEYS.map((key) => {
                      const meta = SAMPLE_DATASET_META[key];
                      const isCurrent = activeSampleKey === key;
                      return (
                        <button
                          key={key}
                          type="button"
                          onClick={() => handleSelectSample(key)}
                          className="w-full text-left px-3.5 py-2.5 hover:bg-slate-50 flex items-center justify-between gap-3 transition-colors cursor-pointer"
                        >
                          <div>
                            <div className="text-xs font-semibold text-slate-900">
                              {meta.dropdownLabel}
                            </div>
                            <div className="text-[11px] text-slate-500 font-mono tabular-nums mt-0.5">
                              {meta.rowCountHint} rows ·{' '}
                              {meta.learningMode === 'unsupervised'
                                ? 'No Target (Unlabeled)'
                                : `Target: ${meta.targetColumn}`}
                            </div>
                          </div>
                          {isCurrent && (
                            <Check className="w-4 h-4 text-indigo-600 shrink-0" />
                          )}
                        </button>
                      );
                    })}
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      </header>

      {/* Main Workspace Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 space-y-6">
        {/* 7-Step Workflow Navigation Bar */}
        <nav
          aria-label="AutoML workflow steps"
          className="bg-white border border-slate-200 rounded-xl p-1.5 flex items-center gap-1 overflow-x-auto"
        >
          {STEPS.map((item) => {
            const enabled = canAccessStep(item.step);
            const isActive = activeStep === item.step;
            const isCompleted =
              (item.step === 1 && dataset !== null && activeStep > 1) ||
              (item.step >= 2 &&
                item.step <= 5 &&
                runResult !== null &&
                activeStep > item.step);

            return (
              <button
                key={item.step}
                type="button"
                disabled={!enabled}
                onClick={() => {
                  if (enabled) setActiveStep(item.step);
                }}
                className={`inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:cursor-not-allowed ${
                  isActive
                    ? 'bg-indigo-600 text-white'
                    : enabled
                    ? 'text-slate-700 hover:bg-slate-100 hover:text-slate-900'
                    : 'text-slate-400 opacity-60'
                }`}
              >
                {isCompleted && !isActive && (
                  <Check className="w-3 h-3 text-emerald-600 shrink-0" />
                )}
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {reproNotice && (
          <div className="flex items-start justify-between gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-800">
            <div className="flex items-start gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{reproNotice}</span>
            </div>
            <button
              type="button"
              onClick={() => setReproNotice(null)}
              className="text-[11px] font-semibold underline cursor-pointer shrink-0"
            >
              Dismiss
            </button>
          </div>
        )}

        {activeStep === 1 && (
          <StepUploadAudit
            dataset={dataset}
            activeSampleKey={activeSampleKey}
            learningMode={learningMode}
            parseError={parseError}
            autoSelectedModelName={autoSelectedModelName}
            onUploadFile={handleUploadFile}
            onSelectSample={handleSelectSample}
            onContinue={() => setActiveStep(2)}
          />
        )}

        {activeStep === 2 && dataset && (
          <StepBenchmark
            dataset={dataset}
            learningMode={learningMode}
            targetColumn={targetColumn}
            inferredTaskType={inferredTaskType}
            droppedIdColumns={droppedIdColumns}
            benchmarkConfig={benchmarkConfig}
            isBenchmarking={isTraining}
            progress={progress}
            error={trainError}
            run={runResult}
            onChangeLearningMode={handleChangeLearningMode}
            onChangeTarget={handleChangeTarget}
            onToggleDropColumn={handleToggleDropColumn}
            onChangeConfig={setBenchmarkConfig}
            onRunBenchmark={handleRunBenchmark}
            onCancelBenchmark={handleCancelBenchmark}
            onSelectCandidateModel={handleSelectCandidateModel}
            onProceedToEvaluation={() => setActiveStep(3)}
          />
        )}

        {activeStep === 3 && dataset && (
          <StepModelOutput
            dataset={dataset}
            learningMode={learningMode}
            targetColumn={targetColumn}
            droppedIdColumns={droppedIdColumns}
            manualOverrideModel={manualOverrideModel}
            isTraining={isTraining}
            trainError={trainError}
            run={runResult}
            onChangeLearningMode={handleChangeLearningMode}
            onChangeTarget={handleChangeTarget}
            onToggleDropColumn={handleToggleDropColumn}
            onSelectModelOverride={handleSelectCandidateModel}
            onProceedToPredict={() => setActiveStep(5)}
            onProceedToExplain={() => setActiveStep(4)}
          />
        )}

        {activeStep === 4 && runResult && (
          <StepExplainability
            run={runResult}
            XTrain={splitContext?.XTrain ?? []}
            XTest={splitContext?.XTest ?? []}
            testRows={splitContext?.testRows ?? []}
          />
        )}

        {activeStep === 5 && runResult && dataset && (
          <StepPredictExport
            run={runResult}
            dataset={dataset}
            XTrain={splitContext?.XTrain}
            viewMode="predict"
          />
        )}

        {activeStep === 6 && (
          <StepExperimentHistory
            experiments={experiments}
            onReproduceExperiment={handleReproduceExperiment}
            onDeleteExperiment={handleDeleteExperiment}
            onClearHistory={handleClearHistory}
          />
        )}

        {activeStep === 7 && runResult && dataset && (
          <StepPredictExport
            run={runResult}
            dataset={dataset}
            XTrain={splitContext?.XTrain}
            viewMode="export"
          />
        )}
      </main>
    </div>
  );
}
