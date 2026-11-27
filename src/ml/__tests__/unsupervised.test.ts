import { describe, expect, it } from 'vitest';
import { buildDatasetFromCSV } from '../csvParser';
import { createRng } from '../math/linalg';
import {
  computeFullPCAProjection,
  prepareUnsupervisedData,
  trainUnsupervisedAlgorithm,
} from '../unsupervised';

describe('Unsupervised ML Improvements', () => {
  it('computes PCA across ALL p = 65 features (>48) without slicing columns', async () => {
    const p = 65;
    const n = 50;
    const rng = createRng(77);
    const headers = Array.from({ length: p }, (_, j) => `f_${j + 1}`);
    const lines = [headers.join(',')];

    for (let i = 0; i < n; i++) {
      const latent = (i - n / 2) / 5;
      const row = Array.from({ length: p }, (_, j) => {
        // Put correlated signal on column 1 and columns 59..63 (> 48), independent noise elsewhere
        return j === 0 || (j >= 58 && j <= 62)
          ? (latent + (rng() - 0.5) * 0.1).toFixed(4)
          : ((rng() - 0.5) * 2.0).toFixed(4);
      });
      lines.push(row.join(','));
    }

    const ds = buildDatasetFromCSV(lines.join('\n'), 'wide_pca.csv');
    const prepared = prepareUnsupervisedData(ds, []);
    expect(prepared.preprocessor.encodedFeatureCount).toBe(65);

    const pca = await trainUnsupervisedAlgorithm('pca', prepared);
    expect(pca.pcaVectors?.[0].length).toBe(65);
    // Column 60 (index 59) is > 48 and shares the true latent signal; loading must be strong
    expect(Math.abs(pca.pcaVectors![0][59])).toBeGreaterThan(0.3);

    // Check orthogonality between PC1 and PC2
    const v1 = pca.pcaVectors![0];
    const v2 = pca.pcaVectors![1];
    let dot = 0;
    for (let j = 0; j < v1.length; j++) dot += v1[j] * v2[j];
    expect(Math.abs(dot)).toBeLessThan(1e-4);

    // Total cumulative variance across components stays bounded <= 1.0001
    const lastCum = pca.pcaComponents?.[pca.pcaComponents.length - 1]?.cumulativeVarianceRatio ?? 0;
    expect(lastCum).toBeLessThanOrEqual(1.0001);

    // Direct test on large p & large n deflated power solver (p = 130, n = 200)
    const bigX = Array.from({ length: 200 }, (_, i) =>
      Array.from({ length: 130 }, (_, j) =>
        (j === 125 ? (i - 100) * 0.2 : (rng() - 0.5) * 0.1)
      )
    );
    const largeProj = computeFullPCAProjection(bigX, 3);
    expect(largeProj.vectors[0].length).toBe(130);
    expect(Math.abs(largeProj.vectors[0][125])).toBeGreaterThan(0.5);
  });

  it('recovers well-separated clusters across K-Means, Hierarchical, and GMM with Davies-Bouldin', async () => {
    const rng = createRng(99);
    const lines = ['x,y,z'];
    const centers = [
      [0, 0, 0],
      [8, 8, 8],
      [-8, 8, -8],
    ];
    for (let i = 0; i < 60; i++) {
      const c = centers[i % 3];
      lines.push(
        `${(c[0] + (rng() - 0.5) * 0.6).toFixed(3)},${(c[1] + (rng() - 0.5) * 0.6).toFixed(3)},${(c[2] + (rng() - 0.5) * 0.6).toFixed(3)}`
      );
    }

    const ds = buildDatasetFromCSV(lines.join('\n'), 'clusters.csv');
    const prepared = prepareUnsupervisedData(ds, []);

    const km = await trainUnsupervisedAlgorithm('kmeans', prepared, { nInit: 5, seed: 42 });
    expect(km.numClusters).toBe(3);
    expect(km.silhouetteScore).toBeGreaterThan(0.75);
    expect(km.daviesBouldinIndex).toBeLessThan(0.5);
    expect(km.nInitUsed).toBe(5);

    const hc = await trainUnsupervisedAlgorithm('hierarchical', prepared, { seed: 42 });
    expect(hc.numClusters).toBe(3);
    expect(hc.daviesBouldinIndex).toBeLessThan(0.5);

    const gmm = await trainUnsupervisedAlgorithm('gmm', prepared, { nInit: 4, seed: 42 });
    expect(gmm.numClusters).toBe(3);
    expect(gmm.daviesBouldinIndex).toBeLessThan(0.5);
  });

  it('parses thousand-separated numbers safely without misclassifying as transaction baskets', async () => {
    const lines = ['revenue,items'];
    for (let i = 0; i < 20; i++) {
      const rev = i % 2 === 0 ? '"1,250"' : '"2,500"';
      const basket = i % 2 === 0 ? '"milk;bread;butter"' : '"milk;eggs"';
      lines.push(`${rev},${basket}`);
    }
    const ds = buildDatasetFromCSV(lines.join('\n'), 'baskets.csv');
    const prepared = prepareUnsupervisedData(ds, []);
    expect(prepared.preprocessor.isTransactional).toBe(true);
    expect(prepared.transactions[0]).not.toContain('1');
    const ap = await trainUnsupervisedAlgorithm('apriori', prepared);
    expect((ap.associationRules?.length ?? 0) > 0).toBe(true);
  });
});
