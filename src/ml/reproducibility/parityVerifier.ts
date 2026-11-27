import { predictSingleRow } from '../algorithms';
import { generatePythonScript } from '../codeGenerator';
import { transformSingleRow } from '../preprocessor';
import { AutoMLRunResult, ParsedDataset } from '../types';

export interface ParityCheckResult {
  samplesChecked: number;
  maxAbsDiff: number;
  exactLabelMatches: number;
  passed: boolean;
  details: {
    rowIndex: number;
    browserPred: string | number;
    pythonPred: string | number;
    absDiff?: number;
    matched: boolean;
  }[];
}

/**
 * Generates an executable Python parity verification payload using the exported
 * script's `predict_with_browser_state(df)` function against browser predictions.
 */
export function buildPyodideParityCode(
  run: AutoMLRunResult,
  probeRows: Record<string, string>[]
): {
  pythonScript: string;
  browserPredictions: (string | number)[];
  verificationCode: string;
} {
  const pythonScript = generatePythonScript(run);
  const browserPredictions = probeRows.map((row) => {
    const x = transformSingleRow(row, run.preprocessor);
    return predictSingleRow(run.winner.weights, x, run.preprocessor).rawPrediction;
  });

  const verificationCode = `
import json
import pandas as pd

_probe_rows = json.loads(${JSON.stringify(JSON.stringify(probeRows))})
_df_probe = pd.DataFrame(_probe_rows)
_py_preds = predict_with_browser_state(_df_probe)
json.dumps([float(v) if isinstance(v, (int, float)) else str(v) for v in _py_preds])
`;

  return { pythonScript, browserPredictions, verificationCode };
}

export function compareParityOutputs(
  run: AutoMLRunResult,
  browserPreds: (string | number)[],
  pythonPreds: (string | number)[],
  tolerance = 1e-6
): ParityCheckResult {
  let maxAbsDiff = 0;
  let exactLabelMatches = 0;

  const details = browserPreds.map((bp, idx) => {
    const pp = pythonPreds[idx] ?? '';
    if (run.taskType === 'regression') {
      const diff = Math.abs(Number(bp) - Number(pp));
      if (diff > maxAbsDiff) maxAbsDiff = diff;
      const matched = Number.isFinite(diff) && diff <= tolerance;
      if (matched) exactLabelMatches++;
      return {
        rowIndex: idx + 1,
        browserPred: Number(Number(bp).toFixed(6)),
        pythonPred: Number(Number(pp).toFixed(6)),
        absDiff: Number(diff.toExponential(3)),
        matched,
      };
    }
    const matched = String(bp) === String(pp);
    if (matched) exactLabelMatches++;
    return {
      rowIndex: idx + 1,
      browserPred: bp,
      pythonPred: pp,
      matched,
    };
  });

  return {
    samplesChecked: browserPreds.length,
    maxAbsDiff,
    exactLabelMatches,
    passed: exactLabelMatches === browserPreds.length,
    details,
  };
}

export function extractProbeRows(
  dataset: ParsedDataset,
  count = 8
): Record<string, string>[] {
  if (dataset.rows.length <= count) return dataset.rows;
  const step = Math.floor(dataset.rows.length / count);
  const out: Record<string, string>[] = [];
  for (let i = 0; i < count; i++) {
    out.push(dataset.rows[Math.min(dataset.rows.length - 1, i * step)]);
  }
  return out;
}
