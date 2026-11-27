import React, { useRef, useState } from 'react';
import {
  AlertTriangle,
  Download,
  FlaskConical,
  Loader2,
  Play,
  Square,
} from 'lucide-react';
import { BenchmarkCancelledError } from '../ml/evaluation/hpo';
import { runControlledResearchStudy, studyRowsToCsv } from '../ml/research/studyRunner';
import { loadSampleDataset } from '../ml/sampleDatasets';
import { ParsedDataset, StudyBenchmarkRow } from '../ml/types';

interface ResearchStudyPanelProps {
  currentDataset: ParsedDataset | null;
  currentTarget: string;
}

function downloadFile(content: string, name: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export const ResearchStudyPanel: React.FC<ResearchStudyPanelProps> = ({
  currentDataset,
  currentTarget,
}) => {
  const [isRunning, setIsRunning] = useState(false);
  const [statusText, setStatusText] = useState('');
  const [progressPct, setProgressPct] = useState(0);
  const [studyRows, setStudyRows] = useState<StudyBenchmarkRow[]>([]);
  const [seed, setSeed] = useState(42);
  const [includeCurrent, setIncludeCurrent] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const handleRunStudy = async () => {
    if (isRunning) return;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setIsRunning(true);
    setErrorMsg(null);
    setProgressPct(4);
    setStatusText('Initializing controlled research benchmark...');

    try {
      const dsList: { dataset: ParsedDataset; targetColumn: string }[] = [
        { dataset: loadSampleDataset('house_prices'), targetColumn: 'sale_price' },
        { dataset: loadSampleDataset('customer_churn'), targetColumn: 'churn' },
      ];

      if (
        includeCurrent &&
        currentDataset &&
        currentTarget &&
        currentDataset.id !== dsList[0].dataset.id &&
        currentDataset.id !== dsList[1].dataset.id
      ) {
        const tStat = currentDataset.columnStats.find((c) => c.name === currentTarget);
        if (tStat) {
          dsList.push({ dataset: currentDataset, targetColumn: currentTarget });
        }
      }

      const result = await runControlledResearchStudy({
        datasets: dsList,
        seed,
        cvFolds: 5,
        testRatio: 0.2,
        signal: ctrl.signal,
        onProgress: (status, done, total) => {
          setStatusText(status);
          setProgressPct(Math.round((done / Math.max(1, total)) * 100));
        },
      });
      setStudyRows(result.rows);
      setStatusText(`Completed ${result.rows.length} controlled evaluations (seed=${seed}).`);
    } catch (err) {
      if (err instanceof BenchmarkCancelledError) {
        setStatusText('Research study cancelled.');
      } else {
        setErrorMsg(
          err instanceof Error ? err.message : 'Research study failed unexpectedly.'
        );
      }
    } finally {
      setIsRunning(false);
      abortRef.current = null;
    }
  };

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1 max-w-2xl">
          <div className="flex items-center gap-2">
            <FlaskConical className="w-4 h-4 text-indigo-600" />
            <h3 className="text-base font-semibold text-slate-900">
              Controlled Research Evaluation Study
            </h3>
          </div>
          <p className="text-xs text-slate-500 leading-relaxed">
            Runs reproducible multi-dataset experiments comparing the legacy metadata heuristic selector,
            leak-free 5-fold CV AutoML + HPO, and every individual baseline model on identical holdout splits.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <label className="inline-flex items-center gap-1.5 text-xs text-slate-600">
            <span>Seed</span>
            <input
              type="number"
              value={seed}
              disabled={isRunning}
              onChange={(e) => setSeed(Number(e.target.value) || 42)}
              className="w-16 rounded-md border border-slate-300 bg-white px-2 py-1.5 text-xs font-mono text-slate-900"
            />
          </label>

          {currentDataset && (
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={includeCurrent}
                disabled={isRunning}
                onChange={(e) => setIncludeCurrent(e.target.checked)}
                className="rounded border-slate-300 text-indigo-600"
              />
              <span>Include Active Dataset</span>
            </label>
          )}

          {isRunning ? (
            <button
              type="button"
              onClick={() => abortRef.current?.abort()}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-red-200 bg-red-50 hover:bg-red-100 text-xs font-semibold text-red-700 cursor-pointer"
            >
              <Square className="w-3.5 h-3.5" />
              Cancel Study
            </button>
          ) : (
            <button
              type="button"
              onClick={handleRunStudy}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold transition-colors cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              Run Comparative Study
            </button>
          )}
        </div>
      </div>

      {isRunning && (
        <div className="space-y-2 rounded-lg border border-indigo-200 bg-indigo-50/50 p-3.5">
          <div className="flex items-center justify-between text-xs text-indigo-900">
            <span className="inline-flex items-center gap-2 font-medium">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              {statusText}
            </span>
            <span className="font-mono tabular-nums font-semibold">{progressPct}%</span>
          </div>
          <div className="h-1.5 w-full rounded-full bg-indigo-200/70 overflow-hidden">
            <div
              className="h-full rounded-full bg-indigo-600 transition-all duration-150"
              style={{ width: `${Math.max(4, progressPct)}%` }}
            />
          </div>
        </div>
      )}

      {errorMsg && (
        <div className="flex items-center gap-2 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      {studyRows.length > 0 && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs text-slate-600 font-medium">{statusText}</span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() =>
                  downloadFile(
                    studyRowsToCsv(studyRows),
                    `automl_research_study_seed_${seed}.csv`,
                    'text/csv'
                  )
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs font-medium text-slate-700 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                Export CSV
              </button>
              <button
                type="button"
                onClick={() =>
                  downloadFile(
                    JSON.stringify({ seed, rows: studyRows }, null, 2),
                    `automl_research_study_seed_${seed}.json`,
                    'application/json'
                  )
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs font-medium text-slate-700 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                Export JSON
              </button>
            </div>
          </div>

          <div className="overflow-x-auto border border-slate-200 rounded-lg">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/70 text-[11px] font-semibold text-slate-600">
                  <th className="py-2.5 px-3">Dataset</th>
                  <th className="py-2.5 px-3">Strategy</th>
                  <th className="py-2.5 px-3">Algorithm</th>
                  <th className="py-2.5 px-3 text-right">CV Val Score</th>
                  <th className="py-2.5 px-3 text-right">Holdout Score</th>
                  <th className="py-2.5 px-3 text-right">Train (ms)</th>
                  <th className="py-2.5 px-3 text-right">Pred (ms)</th>
                  <th className="py-2.5 px-3 text-right">Size (KB)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {studyRows.map((r, idx) => {
                  const isAuto = r.strategy === 'cv_automl';
                  const isHeuristic = r.strategy === 'heuristic_baseline';
                  return (
                    <tr
                      key={idx}
                      className={
                        isAuto
                          ? 'bg-emerald-50/50 font-medium'
                          : isHeuristic
                          ? 'bg-amber-50/40'
                          : 'hover:bg-slate-50/60'
                      }
                    >
                      <td className="py-2 px-3 text-slate-900">
                        {r.datasetName}{' '}
                        <span className="text-[10px] font-mono text-slate-500">
                          ({r.optimizationMetric.toUpperCase()})
                        </span>
                      </td>
                      <td className="py-2 px-3 font-mono text-[11px]">
                        {r.strategy === 'cv_automl'
                          ? 'CV AutoML'
                          : r.strategy === 'heuristic_baseline'
                          ? 'Heuristic Baseline'
                          : 'Individual'}
                      </td>
                      <td className="py-2 px-3 text-slate-800">
                        {r.algorithmName}
                        {r.isTuned ? ' (Tuned)' : ''}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600">
                        {r.validationScore !== null ? r.validationScore.toFixed(4) : '—'}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                        {r.testPrimaryScore.toFixed(4)}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600">
                        {r.trainingTimeMs}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600">
                        {r.predictionTimeMs}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600">
                        {r.estimatedMemoryKb}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
