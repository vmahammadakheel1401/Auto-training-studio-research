import React, { useState } from 'react';
import {
  ArrowLeftRight,
  Clock,
  Download,
  History,
  RotateCcw,
  Trash2,
} from 'lucide-react';
import { exportExperimentsJson } from '../ml/reproducibility/experimentStore';
import { ExperimentRecord } from '../ml/types';

interface StepExperimentHistoryProps {
  experiments: ExperimentRecord[];
  onReproduceExperiment: (record: ExperimentRecord) => void;
  onDeleteExperiment: (experimentId: string) => void;
  onClearHistory: () => void;
}

function downloadJson(content: string, fileName: string) {
  const blob = new Blob([content], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function formatPrimaryMetrics(rec: ExperimentRecord): string {
  if (rec.learningMode === 'unsupervised') {
    const u = rec.unsupervisedMetrics;
    if (!u) return '—';
    if (u.totalVarianceExplained2D !== undefined) {
      return `2D Var: ${(u.totalVarianceExplained2D * 100).toFixed(1)}%`;
    }
    if (u.rulesCount !== undefined) {
      return `${u.rulesCount} rules`;
    }
    return `Sil: ${(u.silhouetteScore ?? 0).toFixed(3)} · DB: ${(u.daviesBouldinIndex ?? 0).toFixed(2)}`;
  }

  const m = rec.testMetrics;
  if (!m) return '—';
  if (rec.taskType === 'regression') {
    return `R² ${(m.r2 ?? 0).toFixed(4)} · RMSE ${(m.rmse ?? 0).toFixed(2)}`;
  }
  return `Acc ${((m.accuracy ?? 0) * 100).toFixed(1)}% · F1 ${((m.f1 ?? 0) * 100).toFixed(1)}%`;
}

export const StepExperimentHistory: React.FC<StepExperimentHistoryProps> = ({
  experiments,
  onReproduceExperiment,
  onDeleteExperiment,
  onClearHistory,
}) => {
  const [compareIds, setCompareIds] = useState<string[]>([]);

  const toggleCompare = (id: string) => {
    setCompareIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 2) return [prev[1], id];
      return [...prev, id];
    });
  };

  const compared = compareIds
    .map((id) => experiments.find((e) => e.experimentId === id))
    .filter((e): e is ExperimentRecord => Boolean(e));

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <History className="w-4 h-4 text-indigo-600" />
              <h2 className="text-base font-semibold text-slate-900">
                Reproducible Experiment Log ({experiments.length})
              </h2>
            </div>
            <p className="text-xs text-slate-500 mt-1">
              Every training and benchmarking run is recorded locally with dataset fingerprints, software/algorithm versions, seeds, preprocessing specs, and holdout scores.
            </p>
          </div>

          <div className="flex items-center gap-2.5">
            {experiments.length > 0 && (
              <>
                <button
                  type="button"
                  onClick={() =>
                    downloadJson(
                      exportExperimentsJson(experiments),
                      'automl_experiment_history.json'
                    )
                  }
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Export Metadata (.json)
                </button>
                <button
                  type="button"
                  onClick={onClearHistory}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-red-200 bg-red-50 hover:bg-red-100 text-xs font-semibold text-red-700 cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Clear Log
                </button>
              </>
            )}
          </div>
        </div>

        {/* Side-by-Side Comparison Drawer */}
        {compared.length === 2 && (
          <div className="rounded-xl border border-indigo-200 bg-indigo-50/40 p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-semibold text-indigo-900">
                <ArrowLeftRight className="w-4 h-4" />
                Side-by-Side Experiment Comparison
              </div>
              <button
                type="button"
                onClick={() => setCompareIds([])}
                className="text-xs text-indigo-700 hover:underline cursor-pointer"
              >
                Close comparison
              </button>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
              {compared.map((rec) => (
                <div
                  key={rec.experimentId}
                  className="rounded-lg border border-slate-200 bg-white p-3.5 space-y-1.5"
                >
                  <div className="font-semibold text-slate-900">
                    {rec.algorithmName} · <span className="font-mono text-indigo-700">{rec.experimentId}</span>
                  </div>
                  <div className="font-mono text-[11px] text-slate-600">
                    Dataset: {rec.datasetName} (fp={rec.datasetFingerprint.slice(0, 8)}) · {rec.datasetDimensions.rows}×{rec.datasetDimensions.columns}
                  </div>
                  <div className="font-mono text-[11px] text-slate-600">
                    Strategy: {rec.selectionStrategy} · Seed: {rec.randomSeed} · CV: {rec.cvConfig?.folds ?? 'n/a'}
                  </div>
                  <div className="font-mono text-[11px] text-slate-700">
                    Params: {JSON.stringify(rec.hyperparameters)}
                  </div>
                  <div className="font-mono text-xs font-bold text-emerald-700 pt-1">
                    {formatPrimaryMetrics(rec)}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {experiments.length === 0 ? (
          <div className="rounded-lg border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500">
            No experiments saved yet. Run a benchmark or train a model to automatically record reproducible metadata.
          </div>
        ) : (
          <div className="overflow-x-auto border border-slate-200 rounded-lg">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/70 text-[11px] font-semibold text-slate-600">
                  <th className="py-3 px-3">Compare</th>
                  <th className="py-3 px-3">Dataset & Fingerprint</th>
                  <th className="py-3 px-3">Algorithm & Version</th>
                  <th className="py-3 px-3">Strategy & Config</th>
                  <th className="py-3 px-3 text-right">Holdout / Quality Metrics</th>
                  <th className="py-3 px-3 text-right">Duration & Time</th>
                  <th className="py-3 px-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {experiments.map((rec) => {
                  const isChecked = compareIds.includes(rec.experimentId);
                  return (
                    <tr key={rec.experimentId} className="hover:bg-slate-50/70">
                      <td className="py-3 px-3">
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onChange={() => toggleCompare(rec.experimentId)}
                          aria-label={`Compare ${rec.experimentId}`}
                          className="rounded border-slate-300 text-indigo-600 cursor-pointer"
                        />
                      </td>
                      <td className="py-3 px-3">
                        <div className="font-semibold text-slate-900">{rec.datasetName}</div>
                        <div className="font-mono text-[11px] text-slate-500">
                          {rec.datasetDimensions.rows}×{rec.datasetDimensions.columns} · target={rec.targetColumn} · fp={rec.datasetFingerprint.slice(0, 8)}
                        </div>
                      </td>
                      <td className="py-3 px-3">
                        <div className="font-semibold text-slate-900">
                          {rec.algorithmName} {rec.isTuned ? '(Tuned)' : ''}
                        </div>
                        <div className="font-mono text-[11px] text-slate-500">
                          {rec.algorithmVersion} · v{rec.softwareVersion}
                        </div>
                      </td>
                      <td className="py-3 px-3 font-mono text-[11px] text-slate-600">
                        <div>
                          {rec.selectionStrategy} · seed={rec.randomSeed}
                          {rec.cvConfig ? ` · ${rec.cvConfig.folds}-fold` : ''}
                        </div>
                        <div className="truncate max-w-[240px]" title={JSON.stringify(rec.hyperparameters)}>
                          {JSON.stringify(rec.hyperparameters)}
                        </div>
                      </td>
                      <td className="py-3 px-3 text-right font-mono tabular-nums font-semibold text-emerald-700">
                        {formatPrimaryMetrics(rec)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-[11px] text-slate-600">
                        <div className="inline-flex items-center gap-1">
                          <Clock className="w-3 h-3" />
                          {rec.trainingDurationMs} ms
                        </div>
                        <div>{new Date(rec.timestamp).toLocaleTimeString()}</div>
                      </td>
                      <td className="py-3 px-3 text-right whitespace-nowrap space-x-1.5">
                        <button
                          type="button"
                          onClick={() => onReproduceExperiment(rec)}
                          title="Replay exact experiment configuration"
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-indigo-200 bg-indigo-50 hover:bg-indigo-100 text-[11px] font-semibold text-indigo-700 cursor-pointer"
                        >
                          <RotateCcw className="w-3 h-3" />
                          Reproduce
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            downloadJson(
                              JSON.stringify(rec, null, 2),
                              `${rec.experimentId}.json`
                            )
                          }
                          className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 bg-white hover:bg-slate-50 text-[11px] text-slate-700 cursor-pointer"
                          title="Download single experiment JSON"
                        >
                          <Download className="w-3 h-3" />
                        </button>
                        <button
                          type="button"
                          onClick={() => onDeleteExperiment(rec.experimentId)}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 bg-white hover:bg-red-50 text-[11px] text-slate-500 hover:text-red-700 cursor-pointer"
                          title="Delete experiment"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
