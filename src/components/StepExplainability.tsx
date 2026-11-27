import React, { useMemo, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  Info,
  Layers,
  ShieldCheck,
} from 'lucide-react';
import { explainLocalPrediction } from '../ml/explainability/explainer';
import { transformSingleRow } from '../ml/preprocessor';
import { AnyRunResult } from '../ml/types';
import {
  GlobalImportanceComparisonChart,
  LocalShapWaterfallChart,
} from './Charts';

interface StepExplainabilityProps {
  run: AnyRunResult;
  XTrain: number[][];
  XTest: number[][];
  testRows: Record<string, string>[];
}

export const StepExplainability: React.FC<StepExplainabilityProps> = ({
  run,
  XTrain,
  XTest,
  testRows,
}) => {
  const [selectedTestIdx, setSelectedTestIdx] = useState(0);
  const [selectedClassIdx, setSelectedClassIdx] = useState<number | undefined>(undefined);

  const safeIdx = Math.min(selectedTestIdx, Math.max(0, testRows.length - 1));

  const localExplanation = useMemo(() => {
    if (run.learningMode !== 'supervised' || testRows.length === 0) return null;
    const rawRow = testRows[safeIdx];
    const xVec = XTest[safeIdx] ?? transformSingleRow(rawRow, run.preprocessor);
    return explainLocalPrediction({
      run,
      x: xVec,
      rawRow,
      backgroundXTrain: XTrain,
      rowIndex: safeIdx + 1,
      targetClassIdx: selectedClassIdx,
    });
  }, [run, testRows, XTest, XTrain, safeIdx, selectedClassIdx]);

  if (run.learningMode === 'unsupervised') {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <div className="flex items-center gap-2">
          <Eye className="w-4 h-4 text-indigo-600" />
          <h2 className="text-base font-semibold text-slate-900">
            Unsupervised Model Interpretability — {run.model.name}
          </h2>
        </div>

        {run.model.key === 'pca' && run.model.pcaComponents ? (
          <div className="space-y-3">
            <p className="text-xs text-slate-600">
              Principal Component loadings quantify exact orthogonal feature weights driving each reduced dimension:
            </p>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {run.model.pcaComponents.slice(0, 4).map((comp) => (
                <div
                  key={comp.component}
                  className="rounded-lg border border-slate-200 bg-slate-50/50 p-4 space-y-2"
                >
                  <div className="flex items-center justify-between text-xs font-semibold">
                    <span>{comp.component}</span>
                    <span className="font-mono text-indigo-700">
                      {(comp.explainedVarianceRatio * 100).toFixed(1)}% variance
                    </span>
                  </div>
                  <div className="space-y-1 text-xs font-mono text-slate-700">
                    {comp.topLoadings.map((l) => (
                      <div key={l.feature} className="flex justify-between">
                        <span>{l.feature}</span>
                        <span>{l.loading >= 0 ? `+${l.loading.toFixed(3)}` : l.loading.toFixed(3)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : run.model.clusterProfiles ? (
          <div className="space-y-3">
            <p className="text-xs text-slate-600">
              Cluster centroids express each discovered segment relative to the global standardized dataset mean (z-score):
            </p>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {run.model.clusterProfiles.map((prof) => (
                <div
                  key={prof.clusterId}
                  className="rounded-lg border border-slate-200 bg-slate-50/50 p-4 space-y-2"
                >
                  <div className="flex justify-between text-xs font-semibold text-slate-900">
                    <span>{prof.label}</span>
                    <span className="font-mono text-indigo-700">
                      {prof.count} rows ({prof.percentage}%)
                    </span>
                  </div>
                  <div className="space-y-1 text-xs font-mono text-slate-700">
                    {prof.topFeatures.map((tf) => (
                      <div key={tf.feature} className="flex justify-between">
                        <span>{tf.feature}</span>
                        <span>
                          {tf.meanLabel} (z={tf.zScore >= 0 ? '+' : ''}
                          {tf.zScore.toFixed(2)})
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <p className="text-xs text-slate-600">
            Association rules express explicit co-occurrence support, conditional confidence, and lift ratios directly.
          </p>
        )}

        {(run.model.assumptions || run.model.limitations) && (
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4 space-y-1.5 text-xs text-slate-700">
            <div className="font-semibold text-slate-900">Assumptions & Methodological Limitations</div>
            {run.model.assumptions?.map((a, i) => (
              <div key={`a-${i}`}>• {a}</div>
            ))}
            {run.model.limitations?.map((l, i) => (
              <div key={`l-${i}`} className="text-amber-800">
                • Limitation: {l}
              </div>
            ))}
          </div>
        )}
      </div>
    );
  }

  const globalExp = run.globalExplanation;
  const classLabels = run.preprocessor.classLabels ?? [];

  return (
    <div className="space-y-6">
      {/* Global Explainability Section */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <Layers className="w-4 h-4 text-indigo-600" />
              <h2 className="text-base font-semibold text-slate-900">
                Global Explainability — {run.winner.name}
              </h2>
            </div>
            <p className="text-xs text-slate-500 mt-1">
              Permutation Importance (holdout test split), Mean |SHAP| ({globalExp?.shapMethodLabel ?? 'SHAP'}), and model-specific importances are computed and labeled separately.
            </p>
          </div>

          {globalExp && (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-emerald-200 bg-emerald-50 text-xs font-medium text-emerald-800">
              <ShieldCheck className="w-3.5 h-3.5" />
              {globalExp.isExactShap ? 'Exact SHAP Verified' : 'Sampled KernelSHAP'}
            </span>
          )}
        </div>

        {globalExp ? (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7">
              <GlobalImportanceComparisonChart global={globalExp} />
            </div>

            <div className="lg:col-span-5 space-y-4">
              <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-4">
                <div className="text-xs font-semibold text-slate-900 mb-2">
                  Holdout Permutation Importance (Top Features ± SD)
                </div>
                <div className="space-y-1.5 text-xs">
                  {globalExp.permutationImportances.slice(0, 8).map((item) => (
                    <div
                      key={item.feature}
                      className="flex items-center justify-between font-mono text-slate-700"
                    >
                      <span className="truncate pr-2 font-sans font-medium">{item.feature}</span>
                      <span className="tabular-nums shrink-0">
                        Δ={item.importanceMean.toFixed(4)} ± {item.importanceStd.toFixed(4)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-lg border border-amber-200 bg-amber-50/60 p-4 text-xs text-slate-700 space-y-1.5">
                <div className="font-semibold text-amber-900 flex items-center gap-1.5">
                  <Info className="w-3.5 h-3.5" />
                  Methodological Notes & Limitations
                </div>
                {globalExp.limitations.map((lim, i) => (
                  <div key={i}>• {lim}</div>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="text-xs text-slate-500">
            Global explanation data unavailable for this run.
          </div>
        )}
      </div>

      {/* Local Prediction SHAP Section */}
      {localExplanation && (
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <div className="flex items-center gap-2">
                <Eye className="w-4 h-4 text-indigo-600" />
                <h2 className="text-base font-semibold text-slate-900">
                  Local Prediction Explanation ({localExplanation.methodLabel})
                </h2>
              </div>
              <p className="text-xs text-slate-500 mt-1">
                Inspect how individual feature values push a holdout test prediction above or below the baseline expectation.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <div>
                <label className="block text-[10px] font-semibold text-slate-500 uppercase mb-1">
                  Holdout Test Instance
                </label>
                <select
                  value={safeIdx}
                  onChange={(e) => setSelectedTestIdx(Number(e.target.value))}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-mono text-slate-900"
                >
                  {testRows.slice(0, 50).map((row, i) => (
                    <option key={i} value={i}>
                      Test Row #{i + 1} ({run.targetColumn}={row[run.targetColumn]})
                    </option>
                  ))}
                </select>
              </div>

              {run.taskType === 'classification' && classLabels.length > 0 && (
                <div>
                  <label className="block text-[10px] font-semibold text-slate-500 uppercase mb-1">
                    Explained Class
                  </label>
                  <select
                    value={selectedClassIdx ?? ''}
                    onChange={(e) =>
                      setSelectedClassIdx(
                        e.target.value === '' ? undefined : Number(e.target.value)
                      )
                    }
                    className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-900"
                  >
                    <option value="">Predicted Class (Auto)</option>
                    {classLabels.map((lbl, idx) => (
                      <option key={lbl} value={idx}>
                        Class: {lbl}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7">
              <LocalShapWaterfallChart explanation={localExplanation} />
            </div>

            <div className="lg:col-span-5 space-y-3">
              <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4 space-y-2 text-xs">
                <div className="font-semibold text-slate-900">Shapley Efficiency Check</div>
                <div className="flex items-center justify-between font-mono">
                  <span className="text-slate-600">Baseline E[f(X)]:</span>
                  <span className="font-semibold text-slate-900">
                    {localExplanation.baseValue.toFixed(4)}
                  </span>
                </div>
                <div className="flex items-center justify-between font-mono">
                  <span className="text-slate-600">Sum of SHAP values:</span>
                  <span className="font-semibold text-slate-900">
                    {(localExplanation.predictedValue - localExplanation.baseValue).toFixed(4)}
                  </span>
                </div>
                <div className="flex items-center justify-between font-mono">
                  <span className="text-slate-600">Model Output f(x):</span>
                  <span className="font-semibold text-indigo-700">
                    {localExplanation.predictedValue.toFixed(4)}
                  </span>
                </div>
                <div className="pt-1 border-t border-slate-200 flex items-center justify-between font-mono">
                  <span className="text-slate-600">Additivity Error |Δ|:</span>
                  <span className="inline-flex items-center gap-1 text-emerald-700 font-semibold">
                    {localExplanation.additivityError < 1e-3 ? (
                      <CheckCircle2 className="w-3.5 h-3.5" />
                    ) : (
                      <AlertCircle className="w-3.5 h-3.5 text-amber-600" />
                    )}
                    {localExplanation.additivityError}
                  </span>
                </div>
              </div>

              {localExplanation.limitations.length > 0 && (
                <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-4 text-xs text-slate-700 space-y-1.5">
                  <div className="font-semibold text-slate-900">Local Explanation Assumptions</div>
                  {localExplanation.limitations.map((lim, idx) => (
                    <div key={idx}>• {lim}</div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
