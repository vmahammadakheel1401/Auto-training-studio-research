import { createRng } from '../math/linalg';
import {
  HyperparameterConfig,
  ModelAlgorithmKey,
  SupervisedModelKey,
  SupervisedTaskType,
} from '../types';

export const ALGORITHM_VERSIONS: Record<ModelAlgorithmKey, string> = {
  linear_regression: 'ols-qr-1.1.0',
  ridge: 'ridge-l2-1.1.0',
  lasso: 'lasso-cd-1.1.0',
  svr: 'svr-subgrad-1.1.0',
  knn: 'knn-1.1.0',
  decision_tree: 'cart-1.1.0',
  random_forest: 'rf-bagging-1.1.0',
  gradient_boosting: 'gbdt-newton-1.2.0',
  logistic: 'logistic-gd-1.1.0',
  svm: 'linear-svm-1.1.0',
  naive_bayes: 'nb-gaussian-multinomial-1.1.0',
  lda: 'lda-shrinkage-1.1.0',
  adaboost: 'adaboost-samme-1.1.0',
  pca: 'pca-jacobi-dual-1.2.0',
  kmeans: 'kmeans-pp-multiinit-1.2.0',
  hierarchical: 'ward-agglomerative-1.1.0',
  gmm: 'gmm-diag-em-1.1.0',
  apriori: 'apriori-levelwise-1.1.0',
};

export const DEFAULT_SUPERVISED_HYPERPARAMS: Record<
  SupervisedModelKey,
  HyperparameterConfig
> = {
  linear_regression: { ridgeFallback: 1e-6 },
  ridge: { alpha: 1.5 },
  lasso: { alpha: 0.025, maxIter: 240 },
  svr: { C: 1.0, epsilon: 0.08, epochs: 280 },
  knn: { k: 5, weights: 'distance' },
  decision_tree: { maxDepth: 6, minSamplesSplit: 5, minSamplesLeaf: 2 },
  random_forest: { nEstimators: 24, maxDepth: 7, minSamplesSplit: 4, minSamplesLeaf: 2 },
  gradient_boosting: {
    nEstimators: 36,
    learningRate: 0.1,
    maxDepth: 3,
    minSamplesSplit: 5,
    minSamplesLeaf: 2,
  },
  logistic: { l2: 0.01, epochs: 280 },
  svm: { C: 1.0, epochs: 280 },
  naive_bayes: { varSmoothing: 1e-4, alpha: 1.0 },
  lda: { shrinkage: 0.08 },
  adaboost: { nEstimators: 30, learningRate: 0.8 },
};

export const SUPERVISED_GRID_SPACES: Record<
  SupervisedModelKey,
  HyperparameterConfig[]
> = {
  linear_regression: [{ ridgeFallback: 1e-6 }],
  ridge: [{ alpha: 0.1 }, { alpha: 1.0 }, { alpha: 5.0 }, { alpha: 20.0 }],
  lasso: [
    { alpha: 0.005, maxIter: 240 },
    { alpha: 0.025, maxIter: 240 },
    { alpha: 0.08, maxIter: 240 },
    { alpha: 0.2, maxIter: 240 },
  ],
  svr: [
    { C: 0.5, epsilon: 0.05, epochs: 260 },
    { C: 1.0, epsilon: 0.08, epochs: 260 },
    { C: 3.0, epsilon: 0.05, epochs: 260 },
    { C: 5.0, epsilon: 0.12, epochs: 260 },
  ],
  knn: [
    { k: 3, weights: 'distance' },
    { k: 5, weights: 'distance' },
    { k: 7, weights: 'distance' },
    { k: 9, weights: 'uniform' },
  ],
  decision_tree: [
    { maxDepth: 3, minSamplesSplit: 5, minSamplesLeaf: 2 },
    { maxDepth: 5, minSamplesSplit: 5, minSamplesLeaf: 2 },
    { maxDepth: 7, minSamplesSplit: 4, minSamplesLeaf: 2 },
    { maxDepth: 9, minSamplesSplit: 4, minSamplesLeaf: 1 },
  ],
  random_forest: [
    { nEstimators: 20, maxDepth: 5, minSamplesSplit: 4, minSamplesLeaf: 2 },
    { nEstimators: 24, maxDepth: 7, minSamplesSplit: 4, minSamplesLeaf: 2 },
    { nEstimators: 32, maxDepth: 9, minSamplesSplit: 3, minSamplesLeaf: 1 },
  ],
  gradient_boosting: [
    { nEstimators: 25, learningRate: 0.08, maxDepth: 2, minSamplesSplit: 5, minSamplesLeaf: 2 },
    { nEstimators: 36, learningRate: 0.1, maxDepth: 3, minSamplesSplit: 5, minSamplesLeaf: 2 },
    { nEstimators: 45, learningRate: 0.15, maxDepth: 3, minSamplesSplit: 4, minSamplesLeaf: 2 },
    { nEstimators: 35, learningRate: 0.1, maxDepth: 4, minSamplesSplit: 5, minSamplesLeaf: 2 },
  ],
  logistic: [
    { l2: 0.001, epochs: 280 },
    { l2: 0.01, epochs: 280 },
    { l2: 0.05, epochs: 280 },
    { l2: 0.2, epochs: 280 },
  ],
  svm: [
    { C: 0.25, epochs: 260 },
    { C: 1.0, epochs: 260 },
    { C: 3.0, epochs: 260 },
    { C: 8.0, epochs: 260 },
  ],
  naive_bayes: [
    { varSmoothing: 1e-6, alpha: 0.5 },
    { varSmoothing: 1e-4, alpha: 1.0 },
    { varSmoothing: 1e-2, alpha: 2.0 },
  ],
  lda: [{ shrinkage: 0.01 }, { shrinkage: 0.08 }, { shrinkage: 0.25 }],
  adaboost: [
    { nEstimators: 20, learningRate: 0.5 },
    { nEstimators: 30, learningRate: 0.8 },
    { nEstimators: 45, learningRate: 1.0 },
  ],
};

export function sampleRandomSearchConfigs(
  key: SupervisedModelKey,
  maxTrials: number,
  seed: number
): HyperparameterConfig[] {
  const rng = createRng(seed + key.length * 193);
  const def = DEFAULT_SUPERVISED_HYPERPARAMS[key];
  const configs: HyperparameterConfig[] = [{ ...def }];
  const seen = new Set<string>([JSON.stringify(def)]);

  const pick = <T,>(arr: T[]): T => arr[Math.floor(rng() * arr.length)];
  const logUniform = (low: number, high: number) =>
    Number(Math.exp(Math.log(low) + rng() * (Math.log(high) - Math.log(low))).toPrecision(3));

  let attempts = 0;
  while (configs.length < maxTrials && attempts < maxTrials * 12) {
    attempts++;
    let cand: HyperparameterConfig = { ...def };

    switch (key) {
      case 'linear_regression':
        break;
      case 'ridge':
        cand = { alpha: logUniform(0.05, 50) };
        break;
      case 'lasso':
        cand = { alpha: logUniform(0.002, 0.35), maxIter: 240 };
        break;
      case 'svr':
        cand = {
          C: logUniform(0.2, 10),
          epsilon: pick([0.02, 0.05, 0.08, 0.12, 0.18]),
          epochs: 260,
        };
        break;
      case 'knn':
        cand = {
          k: pick([2, 3, 4, 5, 7, 9, 11, 15]),
          weights: pick(['uniform', 'distance']),
        };
        break;
      case 'decision_tree':
        cand = {
          maxDepth: pick([2, 3, 4, 5, 6, 7, 8, 10]),
          minSamplesSplit: pick([2, 4, 6, 10]),
          minSamplesLeaf: pick([1, 2, 3, 5]),
        };
        break;
      case 'random_forest':
        cand = {
          nEstimators: pick([16, 24, 32, 40]),
          maxDepth: pick([4, 6, 7, 9]),
          minSamplesSplit: pick([2, 4, 6]),
          minSamplesLeaf: pick([1, 2, 3]),
        };
        break;
      case 'gradient_boosting':
        cand = {
          nEstimators: pick([20, 30, 40, 50]),
          learningRate: pick([0.04, 0.08, 0.1, 0.15, 0.2]),
          maxDepth: pick([2, 3, 4]),
          minSamplesSplit: pick([3, 5, 8]),
          minSamplesLeaf: pick([1, 2, 3]),
        };
        break;
      case 'logistic':
        cand = { l2: logUniform(0.0005, 0.5), epochs: 280 };
        break;
      case 'svm':
        cand = { C: logUniform(0.1, 15), epochs: 260 };
        break;
      case 'naive_bayes':
        cand = { varSmoothing: logUniform(1e-6, 0.05), alpha: pick([0.2, 0.5, 1.0, 2.0]) };
        break;
      case 'lda':
        cand = { shrinkage: pick([0.01, 0.04, 0.08, 0.15, 0.3, 0.5]) };
        break;
      case 'adaboost':
        cand = {
          nEstimators: pick([15, 25, 35, 50]),
          learningRate: pick([0.3, 0.5, 0.8, 1.0, 1.2]),
        };
        break;
    }

    const sig = JSON.stringify(cand);
    if (!seen.has(sig)) {
      seen.add(sig);
      configs.push(cand);
    }
  }

  return configs;
}

export function getCandidateModelsForTask(
  taskType: SupervisedTaskType
): SupervisedModelKey[] {
  if (taskType === 'regression') {
    return [
      'linear_regression',
      'ridge',
      'lasso',
      'svr',
      'knn',
      'decision_tree',
      'random_forest',
      'gradient_boosting',
    ];
  }
  return [
    'logistic',
    'svm',
    'knn',
    'naive_bayes',
    'lda',
    'decision_tree',
    'random_forest',
    'gradient_boosting',
    'adaboost',
  ];
}
