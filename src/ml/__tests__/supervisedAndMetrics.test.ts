import { describe, expect, it } from 'vitest';
import { trainSingleAlgorithm } from '../algorithms';
import { buildDatasetFromCSV } from '../csvParser';
import {
  computeBinaryRocAuc,
  evaluateClassification,
  evaluateRegression,
} from '../evaluation/metrics';
import { createRng } from '../math/linalg';
import { getCandidateModelsForTask } from '../models/hyperparameters';
import { prepareTrainingData } from '../preprocessor';

describe('Metrics & Supervised Algorithms', () => {
  it('computes exact regression metrics (MAE, MSE, RMSE, R2)', () => {
    const res = evaluateRegression([10, 20, 30], [12, 18, 30]);
    expect(res.mae).toBeCloseTo(4 / 3, 4);
    expect(res.mse).toBeCloseTo(8 / 3, 4);
    expect(res.rmse).toBeCloseTo(Math.sqrt(8 / 3), 4);
    expect(res.r2).toBeCloseTo(1 - 8 / 200, 4);
  });

  it('computes exact classification metrics and binary ROC-AUC', () => {
    const evalRes = evaluateClassification(
      [0, 0, 1, 1],
      [0, 1, 1, 1],
      ['Neg', 'Pos'],
      [
        [0.9, 0.1],
        [0.4, 0.6],
        [0.2, 0.8],
        [0.1, 0.9],
      ]
    );
    expect(evalRes.metrics.accuracy).toBeCloseTo(0.75, 6);
    expect(evalRes.metrics.rocAuc).toBeGreaterThanOrEqual(0.75);
    expect(evalRes.rocCurve?.length).toBeGreaterThan(2);

    const perfectAuc = computeBinaryRocAuc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]);
    expect(perfectAuc.auc).toBeCloseTo(1, 6);
  });

  it('trains all 8 regression algorithms cleanly even with collinear and constant columns', async () => {
    const rng = createRng(101);
    const lines = ['x1,x1_dup,const_col,noise,target'];
    for (let i = 0; i < 80; i++) {
      const x1 = (rng() - 0.5) * 10;
      const noise = (rng() - 0.5) * 0.4;
      const y = 3.5 * x1 + 12 + noise;
      lines.push(`${x1.toFixed(4)},${(x1 * 2).toFixed(4)},5,${noise.toFixed(4)},${y.toFixed(4)}`);
    }

    const ds = buildDatasetFromCSV(lines.join('\n'), 'reg_synthetic.csv');
    const split = prepareTrainingData(ds, 'target', 'regression', [], {
      testRatio: 0.2,
      seed: 42,
    });

    const models = getCandidateModelsForTask('regression');
    expect(models).toHaveLength(8);

    for (const key of models) {
      const trained = await trainSingleAlgorithm(key, split, { seed: 42 });
      expect(Number.isFinite(trained.metrics.r2 ?? NaN)).toBe(true);
      expect(Number.isFinite(trained.metrics.mse ?? NaN)).toBe(true);
      expect(Number.isFinite(trained.metrics.rmse ?? NaN)).toBe(true);
      expect(Number.isFinite(trained.metrics.mae ?? NaN)).toBe(true);
      expect((trained.metrics.r2 ?? -1) > 0.7).toBe(true);
    }
  });

  it('trains all 9 classification algorithms cleanly on binary & multiclass data', async () => {
    const rng = createRng(202);
    const lines = ['f1,f2,cat,cls'];
    for (let i = 0; i < 90; i++) {
      const c = i % 3;
      const f1 = c * 3.5 + (rng() - 0.5) * 0.8;
      const f2 = (2 - c) * 2.5 + (rng() - 0.5) * 0.8;
      const cat = c === 0 ? 'Low' : c === 1 ? 'Med' : 'High';
      lines.push(`${f1.toFixed(3)},${f2.toFixed(3)},${cat},Class_${c}`);
    }

    const ds = buildDatasetFromCSV(lines.join('\n'), 'cls_multi.csv');
    const split = prepareTrainingData(ds, 'cls', 'classification', [], {
      testRatio: 0.2,
      seed: 42,
    });
    const models = getCandidateModelsForTask('classification');
    expect(models).toHaveLength(9);

    for (const key of models) {
      const trained = await trainSingleAlgorithm(key, split, { seed: 42 });
      expect(trained.metrics.accuracy).toBeGreaterThan(0.75);
      expect(trained.metrics.f1).toBeGreaterThan(0.7);
      expect(Number.isFinite(trained.metrics.rocAuc ?? 0)).toBe(true);
    }
  });
});
