import React, { useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Award,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FlaskConical,
  Loader2,
  Play,
  ShieldAlert,
  SlidersHorizontal,
  Square,
  Target,
  GitBranch,
} from 'lucide-react';
import { BenchmarkProgressEvent } from '../ml/evaluation/benchmark';
import { getMetricLabel, getMetricValue } from '../ml/evaluation/metrics';
import {
  SUPERVISED_CLASSIFICATION_CATALOG,
  SUPERVISED_REGRESSION_CATALOG,
  UNSUPERVISED_CATALOG,
} from '../ml/modelSelector';
import {
  AnyRunResult,
  BenchmarkConfig,
  HpoSearchMode,
  LearningMode,
  ModelAlgorithmKey,
  OptimizationMetric,
  ParsedDataset,
  SupervisedTaskType,
} from '../ml/types';
import { ResearchStudyPanel } from './ResearchStudyPanel';

interface StepBenchmarkProps {
  dataset: ParsedDataset;
  learningMode: LearningMode;
  targetColumn: string;
  inferredTaskType: SupervisedTaskType;
  droppedIdColumns: string[];
  benchmarkConfig: BenchmarkConfig;
  isBenchmarking: boolean;
  progress: BenchmarkProgressEvent | null;
  error: string | null;
  run: AnyRunResult | null;
  onChangeLearningMode: (mode: LearningMode) => void;
  onChangeTarget: (target: string) => void;
  onToggleDropColumn: (colName: string) => void;
  onChangeConfig: (next: BenchmarkConfig) => void;
  onRunBenchmark: () => void;
  onCancelBenchmark: () => void;
  onSelectCandidateModel: (key: ModelAlgorithmKey | null) => void;
  onProceedToEvaluation: () => void;
}

const REGRESSION_METRICS: OptimizationMetric[] = ['r2', 'rmse', 'mae', 'mse'];
const CLASSIFICATION_METRICS: OptimizationMetric[] = [
  'f1',
  'accuracy',
  'roc_auc',
  'precision',
  'recall',
];

function formatScore(val: number | undefined, metric: OptimizationMetric): string {
  if (val === undefined || !Number.isFinite(val)) return '—';
  if (
    metric === 'accuracy' ||
    metric === 'f1' ||
    metric === 'precision' ||
    metric === 'recall' ||
    metric === 'roc_auc'
  ) {
    return `${(val * 100).toFixed(2)}%`;
  }
  return val.toFixed(4);
}

export const StepBenchmark: React.FC<StepBenchmarkProps> = ({
  dataset,
  learningMode,
  targetColumn,
  inferredTaskType,
  droppedIdColumns,
  benchmarkConfig,
  isBenchmarking,
  progress,
  error,
  run,
  onChangeLearningMode,
  onChangeTarget,
  onToggleDropColumn,
  onChangeConfig,
  onRunBenchmark,
  onCancelBenchmark,
  onSelectCandidateModel,
  onProceedToEvaluation,
}) => {
  const [expandedHpoKey, setExpandedHpoKey] = useState<string | null>(null);
  const [showResearchStudy, setShowResearchStudy] = useState(false);

  const autoDetectedIds = dataset.columnStats.filter(
    (c) => c.isLikelyId && (learningMode === 'unsupervised' || c.name !== targetColumn)
  );

  const metricOptions =
    inferredTaskType === 'regression' ? REGRESSION_METRICS : CLASSIFICATION_METRICS;

  const progressPct =
    progress && progress.totalCandidates > 0
      ? Math.round((progress.completedCandidates / progress.totalCandidates) * 100)
      : 0;

  return (
    <div className="space-y-6">
      {/* Experiment & Benchmarking Controls */}
      <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="text-[11px] font-semibold text-slate-500 uppercase tracking-wide">
              Learning Paradigm
            </div>
            <div className="inline-flex items-center p-1 rounded-lg bg-slate-100 border border-slate-200/70">
              <button
                type="button"
                disabled={isBenchmarking}
                onClick={() => onChangeLearningMode('supervised')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer disabled:opacity-50 ${
                  learningMode === 'supervised'
                    ? 'bg-white text-indigo-700 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Target className="w-3.5 h-3.5" />
                Supervised (CV Benchmark)
              </button>
              <button
                type="button"
                disabled={isBenchmarking}
                onClick={() => onChangeLearningMode('unsupervised')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer disabled:opacity-50 ${
                  learningMode === 'unsupervised'
                    ? 'bg-white text-emerald-700 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <GitBranch className="w-3.5 h-3.5" />
                Unsupervised Discovery
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => setShowResearchStudy((s) => !s)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 cursor-pointer"
            >
              <FlaskConical className="w-3.5 h-3.5 text-indigo-600" />
              {showResearchStudy ? 'Hide Research Study' : 'Research Study Runner'}
            </button>

            {isBenchmarking ? (
              <button
                type="button"
                onClick={onCancelBenchmark}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg border border-red-200 bg-red-50 hover:bg-red-100 text-xs font-semibold text-red-700 cursor-pointer"
              >
                <Square className="w-3.5 h-3.5" />
                Cancel Benchmark
              </button>
            ) : (
              <button
                type="button"
                onClick={onRunBenchmark}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold transition-colors cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" />
                {learningMode === 'supervised' ? 'Run CV Benchmark & HPO' : 'Run Unsupervised Discovery'}
              </button>
            )}
          </div>
        </div>

        {/* Supervised CV + HPO Config Grid */}
        {learningMode === 'supervised' ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3 pt-3 border-t border-slate-200">
            <div className="lg:col-span-2">
              <label className="block text-[11px] font-semibold text-slate-500 uppercase mb-1">
                Target Column ({inferredTaskType})
              </label>
              <select
                value={targetColumn}
                disabled={isBenchmarking}
                onChange={(e) => onChangeTarget(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900"
              >
                {dataset.columnStats.map((col) => (
                  <option key={col.name} value={col.name}>
                    {col.name} ({col.inferredType} · {col.uniqueCount} uniq)
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-[11px] font-semibold text-slate-500 uppercase mb-1">
                Selection Metric
              </label>
              <select
                value={benchmarkConfig.optimizationMetric}
                disabled={isBenchmarking}
                onChange={(e) =>
                  onChangeConfig({
                    ...benchmarkConfig,
                    optimizationMetric: e.target.value as OptimizationMetric,
                  })
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900"
              >
                {metricOptions.map((m) => (
                  <option key={m} value={m}>
                    {getMetricLabel(m)}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-[11px] font-semibold text-slate-500 uppercase mb-1">
                CV Folds
              </label>
              <select
                value={benchmarkConfig.cvFolds}
                disabled={isBenchmarking}
                onChange={(e) =>
                  onChangeConfig({
                    ...benchmarkConfig,
                    cvFolds: Number(e.target.value),
                  })
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900"
              >
                <option value={3}>3-Fold CV</option>
                <option value={5}>5-Fold CV</option>
                <option value={10}>10-Fold CV</option>
              </select>
            </div>

            <div>
              <label className="block text-[11px] font-semibold text-slate-500 uppercase mb-1">
                HPO Search
              </label>
              <select
                value={benchmarkConfig.hpoMode}
                disabled={isBenchmarking}
                onChange={(e) =>
                  onChangeConfig({
                    ...benchmarkConfig,
                    hpoMode: e.target.value as HpoSearchMode,
                  })
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900"
              >
                <option value="none">Default (No HPO)</option>
                <option value="random">Random Search</option>
                <option value="grid">Grid Search</option>
              </select>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[11px] font-semibold text-slate-500 uppercase mb-1">
                  Trials
                </label>
                <input
                  type="number"
                  min={2}
                  max={10}
                  disabled={isBenchmarking || benchmarkConfig.hpoMode === 'none'}
                  value={benchmarkConfig.hpoMaxTrials}
                  onChange={(e) =>
                    onChangeConfig({
                      ...benchmarkConfig,
                      hpoMaxTrials: Math.max(2, Math.min(10, Number(e.target.value) || 4)),
                    })
                  }
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-mono text-slate-900 disabled:opacity-50"
                />
              </div>
              <div>
                <label className="block text-[11px] font-semibold text-slate-500 uppercase mb-1">
                  Seed
                </label>
                <input
                  type="number"
                  disabled={isBenchmarking}
                  value={benchmarkConfig.randomSeed}
                  onChange={(e) =>
                    onChangeConfig({
                      ...benchmarkConfig,
                      randomSeed: Number(e.target.value) || 42,
                    })
                  }
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-mono text-slate-900"
                />
              </div>
            </div>
          </div>
        ) : (
          <div className="pt-3 border-t border-slate-200 flex flex-wrap items-center justify-between gap-4">
            <div className="text-xs text-slate-600">
              Unsupervised candidates ({UNSUPERVISED_CATALOG.map((u) => u.label).join(' · ')})
            </div>
            <div className="flex items-center gap-2">
              {UNSUPERVISED_CATALOG.map((u) => {
                const active = run?.learningMode === 'unsupervised' && run.model.key === u.key;
                return (
                  <button
                    key={u.key}
                    type="button"
                    disabled={isBenchmarking}
                    onClick={() => onSelectCandidateModel(u.key)}
                    className={`px-3 py-1.5 rounded-lg border text-xs font-medium cursor-pointer ${
                      active
                        ? 'bg-emerald-600 text-white border-emerald-600'
                        : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                    }`}
                  >
                    {u.key.toUpperCase()}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Excluded ID Columns */}
        {autoDetectedIds.length > 0 && (
          <div className="pt-3 border-t border-slate-200 flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 mr-1">
              <ShieldAlert className="w-3.5 h-3.5 text-amber-600" />
              Leakage / ID Column Filter:
            </span>
            {autoDetectedIds.map((col) => {
              const isDropped = droppedIdColumns.includes(col.name);
              return (
                <button
                  key={col.name}
                  type="button"
                  disabled={isBenchmarking}
                  onClick={() => onToggleDropColumn(col.name)}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-mono border transition-colors cursor-pointer ${
                    isDropped
                      ? 'bg-slate-100 text-slate-600 border-slate-200 line-through'
                      : 'bg-indigo-50 text-indigo-700 border-indigo-200'
                  }`}
                >
                  <span>{col.name}</span>
                  <span className="text-[10px] font-sans font-semibold">
                    {isDropped ? 'Excluded' : 'Included'}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Live Progress Bar */}
      {isBenchmarking && (
        <div className="bg-white border border-indigo-200 rounded-xl p-6 space-y-3">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-2.5">
              <Loader2 className="w-5 h-5 text-indigo-600 animate-spin shrink-0" />
              <div>
                <div className="text-sm font-semibold text-slate-900">
                  {progress?.phase === 'final_refit'
                    ? 'Refitting candidates on training split & evaluating unbiased holdout test...'
                    : `Cross-validating ${progress?.currentModelName ?? 'candidates'}...`}
                </div>
                <div className="text-xs text-slate-500">
                  Preprocessing (medians, scalers, Top-20 encodings) fitted independently inside every training fold (zero test leakage).
                </div>
              </div>
            </div>
            <span className="font-mono text-sm font-bold text-indigo-700 tabular-nums">
              {progress?.completedCandidates ?? 0} / {progress?.totalCandidates ?? 0} ({progressPct}%)
            </span>
          </div>
          <div className="h-2 w-full rounded-full bg-slate-100 overflow-hidden">
            <div
              className="h-full rounded-full bg-indigo-600 transition-all duration-150"
              style={{ width: `${Math.max(5, progressPct)}%` }}
            />
          </div>
        </div>
      )}

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-700">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {showResearchStudy && (
        <ResearchStudyPanel
          currentDataset={dataset}
          currentTarget={targetColumn}
        />
      )}

      {/* Supervised Benchmark Leaderboard */}
      {!isBenchmarking && run && run.learningMode === 'supervised' && run.benchmark && (
        <>
          <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 px-6 py-5 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-start gap-4 max-w-3xl">
              <div className="w-10 h-10 rounded-lg bg-emerald-600 text-white flex items-center justify-center shrink-0">
                <Award className="w-5 h-5" />
              </div>
              <div>
                <div className="text-xs font-semibold text-emerald-800 uppercase tracking-wide">
                  Validation-Selected Champion ({getMetricLabel(run.benchmark.config.optimizationMetric)})
                </div>
                <h3 className="text-lg font-bold text-slate-900 mt-0.5">
                  {run.winner.name}
                  {run.winner.isTuned ? ' (Hyperparameter-Tuned)' : ' (Default Configuration)'}
                </h3>
                <p className="text-xs text-slate-700 mt-1 leading-relaxed">
                  {run.benchmark.selectionExplanation}
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={onProceedToEvaluation}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs sm:text-sm font-semibold transition-colors shrink-0 cursor-pointer"
            >
              Inspect Detailed Evaluation
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>

          <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <SlidersHorizontal className="w-4 h-4 text-indigo-600" />
                <h3 className="text-sm font-semibold text-slate-900">
                  Cross-Validation Leaderboard & Unbiased Holdout Evaluation
                </h3>
              </div>
              <span className="text-xs text-slate-500 font-mono">
                {run.benchmark.config.cvFolds}-fold {run.benchmark.config.stratified ? 'stratified ' : ''}CV on {run.preprocessor.trainCount} train rows · Holdout: {run.preprocessor.testCount} rows
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/70 text-[11px] font-semibold text-slate-600">
                    <th className="py-3 px-4">Rank</th>
                    <th className="py-3 px-4">Algorithm</th>
                    <th className="py-3 px-4 text-right">
                      CV {getMetricLabel(run.benchmark.config.optimizationMetric)} (Mean ± SD)
                    </th>
                    {run.benchmark.config.hpoMode !== 'none' && (
                      <th className="py-3 px-4 text-right">Default CV</th>
                    )}
                    <th className="py-3 px-4 text-right">
                      Holdout Test {getMetricLabel(run.benchmark.config.optimizationMetric)}
                    </th>
                    <th className="py-3 px-4 text-right">Secondary Test Metrics</th>
                    <th className="py-3 px-4 text-right">Time</th>
                    <th className="py-3 px-4 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-xs">
                  {run.benchmark.candidates.map((cand) => {
                    const trained = run.models.find((m) => m.key === cand.key);
                    const metricKey = run.benchmark!.config.optimizationMetric;
                    const cvStd = getMetricValue(cand.cvSummary.stdMetrics, metricKey);
                    const testVal = trained ? getMetricValue(trained.metrics, metricKey) : undefined;
                    const isHeuristic = cand.key === run.benchmark!.heuristicBaselineKey;
                    const isOpen = expandedHpoKey === cand.key;

                    const secondaryStr =
                      run.taskType === 'regression'
                        ? `RMSE ${(trained?.metrics.rmse ?? 0).toFixed(2)} · MAE ${(trained?.metrics.mae ?? 0).toFixed(2)}`
                        : `Acc ${((trained?.metrics.accuracy ?? 0) * 100).toFixed(1)}% · F1 ${((trained?.metrics.f1 ?? 0) * 100).toFixed(1)}%${
                            trained?.metrics.rocAuc !== undefined
                              ? ` · AUC ${trained.metrics.rocAuc.toFixed(3)}`
                              : ''
                          }`;

                    return (
                      <React.Fragment key={cand.key}>
                        <tr
                          className={
                            cand.isWinner ? 'bg-emerald-50/60' : 'hover:bg-slate-50/60'
                          }
                        >
                          <td className="py-3 px-4 font-mono font-bold text-slate-900">
                            #{cand.rank}
                          </td>
                          <td className="py-3 px-4">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-semibold text-slate-900">
                                {cand.name || cand.key}
                              </span>
                              {cand.isWinner && (
                                <span className="px-1.5 py-0.5 rounded bg-emerald-600 text-white text-[10px] font-semibold">
                                  Selected
                                </span>
                              )}
                              {cand.isTuned && (
                                <span className="px-1.5 py-0.5 rounded bg-indigo-50 text-indigo-700 border border-indigo-200 text-[10px] font-semibold">
                                  Tuned
                                </span>
                              )}
                              {isHeuristic && (
                                <span className="px-1.5 py-0.5 rounded bg-amber-50 text-amber-700 border border-amber-200 text-[10px] font-semibold">
                                  Heuristic Pick
                                </span>
                              )}
                            </div>
                            <div className="text-[11px] text-slate-500 font-mono mt-0.5">
                              {cand.family} · Params: {JSON.stringify(cand.bestParams)}
                            </div>
                          </td>
                          <td className="py-3 px-4 text-right font-mono tabular-nums font-bold text-indigo-700">
                            {formatScore(cand.tunedCvScore, metricKey)}{' '}
                            <span className="text-[11px] font-normal text-slate-500">
                              ± {Number.isFinite(cvStd) ? cvStd.toFixed(3) : '0.000'}
                            </span>
                          </td>
                          {run.benchmark!.config.hpoMode !== 'none' && (
                            <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-600">
                              {formatScore(cand.defaultCvScore, metricKey)}
                            </td>
                          )}
                          <td className="py-3 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                            {formatScore(testVal, metricKey)}
                          </td>
                          <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-600">
                            {secondaryStr}
                          </td>
                          <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-600">
                            {cand.trainingTimeMs} ms
                          </td>
                          <td className="py-3 px-4 text-right whitespace-nowrap space-x-2">
                            {cand.hpoTrials && cand.hpoTrials.length > 0 && (
                              <button
                                type="button"
                                onClick={() => setExpandedHpoKey(isOpen ? null : cand.key)}
                                className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 text-[11px] text-slate-700 hover:bg-slate-100 cursor-pointer"
                              >
                                Trials
                                {isOpen ? (
                                  <ChevronUp className="w-3 h-3" />
                                ) : (
                                  <ChevronDown className="w-3 h-3" />
                                )}
                              </button>
                            )}
                            {!cand.isWinner && (
                              <button
                                type="button"
                                onClick={() => onSelectCandidateModel(cand.key)}
                                className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-indigo-200 bg-indigo-50 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100 cursor-pointer"
                              >
                                Activate
                              </button>
                            )}
                          </td>
                        </tr>

                        {isOpen && cand.hpoTrials && (
                          <tr className="bg-slate-50/70">
                            <td colSpan={8} className="px-6 py-3">
                              <div className="text-[11px] font-semibold text-slate-600 mb-2">
                                Inner-CV Hyperparameter Search Trials ({cand.name})
                              </div>
                              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2">
                                {cand.hpoTrials.map((tr) => (
                                  <div
                                    key={tr.trialIndex}
                                    className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-[11px] flex items-center justify-between gap-2"
                                  >
                                    <span className="font-mono text-slate-700 truncate">
                                      #{tr.trialIndex} {tr.isDefault ? '(Default) ' : ''}
                                      {JSON.stringify(tr.params)}
                                    </span>
                                    <span className="font-mono font-semibold text-indigo-700 shrink-0">
                                      {formatScore(tr.cvScore, metricKey)}
                                    </span>
                                  </div>
                                ))}
                              </div>
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {/* Unsupervised Summary Jump */}
      {!isBenchmarking && run && run.learningMode === 'unsupervised' && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 px-6 py-5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <CheckCircle2 className="w-5 h-5 text-emerald-600 mt-0.5 shrink-0" />
            <div>
              <h3 className="text-base font-bold text-slate-900">{run.model.name}</h3>
              <p className="text-xs text-slate-700 mt-0.5">{run.selection.reason}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onProceedToEvaluation}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs sm:text-sm font-semibold cursor-pointer"
          >
            Inspect Unsupervised Evaluation
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Helpful fallback reference card */}
      {!isBenchmarking && !run && (
        <div className="bg-white border border-slate-200 rounded-xl p-8 text-center text-xs text-slate-500">
          Click <strong>Run CV Benchmark & HPO</strong> above to evaluate all compatible candidates (
          {(inferredTaskType === 'regression'
            ? SUPERVISED_REGRESSION_CATALOG
            : SUPERVISED_CLASSIFICATION_CATALOG
          )
            .map((m) => m.label)
            .join(', ')}
          ).
        </div>
      )}
    </div>
  );
};
