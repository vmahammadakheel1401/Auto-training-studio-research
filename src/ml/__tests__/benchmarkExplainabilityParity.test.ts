import { describe, expect, it } from 'vitest';
import { execFileSync } from 'child_process';
import { generatePythonScript } from '../codeGenerator';
import { buildDatasetFromCSV } from '../csvParser';
import { runSupervisedBenchmark } from '../evaluation/benchmark';
import { BenchmarkCancelledError } from '../evaluation/hpo';
import {
  computeGlobalExplanation,
  explainLocalPrediction,
} from '../explainability/explainer';
import { createRng } from '../math/linalg';
import {
  buildExperimentRecord,
  clearExperimentHistory,
  exportExperimentsJson,
  loadExperimentHistory,
  saveExperimentRecord,
} from '../reproducibility/experimentStore';
import {
  buildPyodideParityCode,
  compareParityOutputs,
  extractProbeRows,
} from '../reproducibility/parityVerifier';

function buildLinearSignalDataset(seed = 33) {
  const rng = createRng(seed);
  const lines = ['signal_a,signal_b,pure_noise,target'];
  for (let i = 0; i < 70; i++) {
    const a = (rng() - 0.5) * 10;
    const b = (rng() - 0.5) * 4;
    const n = (rng() - 0.5) * 10;
    const y = 10 + 5.0 * a - 1.5 * b + (rng() - 0.5) * 0.2;
    lines.push(`${a.toFixed(4)},${b.toFixed(4)},${n.toFixed(4)},${y.toFixed(4)}`);
  }
  return buildDatasetFromCSV(lines.join('\n'), 'linear_signal.csv');
}

describe('AutoML Benchmarking, Explainability & Export Parity', () => {
  it('selects models via leak-free CV and reproduces identical results for same seed', async () => {
    const ds = buildLinearSignalDataset(11);
    const cfg = {
      cvFolds: 4,
      stratified: false,
      testRatio: 0.2,
      randomSeed: 42,
      optimizationMetric: 'r2' as const,
      hpoMode: 'grid' as const,
      hpoMaxTrials: 3,
      innerCvFolds: 3,
      candidateKeys: ['linear_regression', 'ridge', 'decision_tree'] as (
        | 'linear_regression'
        | 'ridge'
        | 'decision_tree'
      )[],
    };

    const runA = await runSupervisedBenchmark({
      dataset: ds,
      targetColumn: 'target',
      droppedIdColumns: [],
      config: cfg,
    });
    const runB = await runSupervisedBenchmark({
      dataset: ds,
      targetColumn: 'target',
      droppedIdColumns: [],
      config: cfg,
    });

    expect(runA.runResult.winner.key).toBe(runB.runResult.winner.key);
    expect(runA.runResult.winner.metrics.r2).toBeCloseTo(
      runB.runResult.winner.metrics.r2 ?? 0,
      8
    );
    expect(runA.runResult.benchmark?.selectionExplanation).toContain('cross-validation');
  });

  it('supports deterministic cancellation via AbortSignal', async () => {
    const ds = buildLinearSignalDataset(22);
    const controller = new AbortController();
    controller.abort();

    await expect(
      runSupervisedBenchmark({
        dataset: ds,
        targetColumn: 'target',
        droppedIdColumns: [],
        config: {
          cvFolds: 3,
          stratified: false,
          testRatio: 0.2,
          randomSeed: 42,
          optimizationMetric: 'r2',
          hpoMode: 'none',
          hpoMaxTrials: 2,
          innerCvFolds: 2,
        },
        signal: controller.signal,
      })
    ).rejects.toThrow(BenchmarkCancelledError);
  });

  it('computes exact Shapley additivity (LinearSHAP, TreeSHAP, KernelSHAP) & global permutation importance', async () => {
    const ds = buildLinearSignalDataset(44);
    const bench = await runSupervisedBenchmark({
      dataset: ds,
      targetColumn: 'target',
      droppedIdColumns: [],
      config: {
        cvFolds: 3,
        stratified: false,
        testRatio: 0.2,
        randomSeed: 42,
        optimizationMetric: 'r2',
        hpoMode: 'none',
        hpoMaxTrials: 2,
        innerCvFolds: 2,
        candidateKeys: ['linear_regression', 'decision_tree', 'knn'],
      },
    });

    for (const modelKey of ['linear_regression', 'decision_tree', 'knn'] as const) {
      const m = bench.runResult.models.find((x) => x.key === modelKey)!;
      const runForModel = { ...bench.runResult, winner: m };

      const local = explainLocalPrediction({
        run: runForModel,
        x: bench.XTest[0],
        rawRow: bench.testRows[0],
        backgroundXTrain: bench.XTrain,
        rowIndex: 1,
      });

      expect(local.additivityError).toBeLessThan(1e-3);
      const sumPhi = local.contributions.reduce((a, c) => a + c.shapValue, 0);
      expect(local.baseValue + sumPhi).toBeCloseTo(local.predictedValue, 2);

      const global = computeGlobalExplanation({
        run: runForModel,
        XTrain: bench.XTrain,
        XTest: bench.XTest,
        yTest: bench.yTest,
        testRows: bench.testRows,
        optimizationMetric: 'r2',
      });

      // True signal_a (coeff=5.0) must outrank pure_noise in holdout permutation importance
      expect(global.permutationImportances[0].feature).toBe('signal_a');
      expect(global.modelSpecificMethod).toContain('Not SHAP');
    }
  });

  it('tracks, exports, and manages reproducible ExperimentRecord entries', async () => {
    clearExperimentHistory();
    const ds = buildLinearSignalDataset(55);
    const bench = await runSupervisedBenchmark({
      dataset: ds,
      targetColumn: 'target',
      droppedIdColumns: [],
      config: {
        cvFolds: 3,
        stratified: false,
        testRatio: 0.2,
        randomSeed: 7,
        optimizationMetric: 'rmse',
        hpoMode: 'none',
        hpoMaxTrials: 2,
        innerCvFolds: 2,
        candidateKeys: ['ridge'],
      },
    });

    const record = buildExperimentRecord(bench.runResult, ds, null);
    const saved = saveExperimentRecord(record);
    expect(saved).toHaveLength(1);
    expect(loadExperimentHistory()[0].datasetFingerprint).toBe(ds.fingerprint);

    const exported = JSON.parse(exportExperimentsJson(saved));
    expect(exported.count).toBe(1);
    expect(exported.experiments[0].randomSeed).toBe(7);
    clearExperimentHistory();
  });

  it('generates Python export with exact browser artifact and matches Python predictions if Python+pandas exist', async () => {
    const ds = buildLinearSignalDataset(66);
    const bench = await runSupervisedBenchmark({
      dataset: ds,
      targetColumn: 'target',
      droppedIdColumns: [],
      config: {
        cvFolds: 3,
        stratified: false,
        testRatio: 0.2,
        randomSeed: 42,
        optimizationMetric: 'r2',
        hpoMode: 'none',
        hpoMaxTrials: 2,
        innerCvFolds: 2,
        candidateKeys: ['ridge'],
      },
    });

    const script = generatePythonScript(bench.runResult);
    expect(script).toContain('BROWSER_ARTIFACT_JSON');
    expect(script).toContain('def predict_with_browser_state(');

    const probes = extractProbeRows(ds, 6);
    const { pythonScript, browserPredictions, verificationCode } = buildPyodideParityCode(
      bench.runResult,
      probes
    );

    // Try executing real Python parity check if python3 + pandas are available in host environment
    let hasPythonPandas = false;
    try {
      execFileSync('python3', ['-c', 'import pandas, numpy'], { stdio: 'ignore' });
      hasPythonPandas = true;
    } catch {
      hasPythonPandas = false;
    }

    if (hasPythonPandas) {
      const execScript = `${pythonScript}\n${verificationCode
        .replace('json.dumps([float(v)', 'print(json.dumps([float(v)')
        .replace('for v in _py_preds])', 'for v in _py_preds]))')}`;
      const out = execFileSync('python3', ['-c', execScript], { encoding: 'utf8' }).trim();
      const lastLine = out.split('\n').pop() ?? '[]';
      const pyPreds = JSON.parse(lastLine) as (string | number)[];
      const parity = compareParityOutputs(bench.runResult, browserPredictions, pyPreds, 1e-5);
      expect(parity.passed).toBe(true);
      expect(parity.maxAbsDiff).toBeLessThan(1e-5);
    } else {
      expect(browserPredictions).toHaveLength(6);
    }
  });
});
