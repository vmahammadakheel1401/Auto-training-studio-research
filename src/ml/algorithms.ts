import { evaluateClassification, evaluateRegression } from './evaluation/metrics';
import {
  createRng,
  sigmoid,
  softmax,
  solveLinearSystem,
  yieldToBrowser,
} from './math/linalg';
import {
  ALGORITHM_VERSIONS,
  DEFAULT_SUPERVISED_HYPERPARAMS,
} from './models/hyperparameters';
import { SplitPreparedData } from './preprocessor';
import { predictExtraVector, trainExtraSupervisedAlgorithm } from './supervisedExtra';
import {
  ExpandedSupervisedModelKey,
  FeatureImportanceItem,
  HyperparameterConfig,
  PredictionOutput,
  PreprocessorState,
  RegressionPoint,
  SerializedModelWeights,
  SerializedTreeNode,
  SupervisedModelKey,
  SupervisedTaskType,
  TrainedModelResult,
} from './types';

function aggregateImportances(
  encodedImportances: number[],
  preprocessor: PreprocessorState
): FeatureImportanceItem[] {
  const byRaw = new Map<string, number>();
  for (const name of preprocessor.featureNames) {
    byRaw.set(name, 0);
  }
  encodedImportances.forEach((val, idx) => {
    const rawName = preprocessor.encodedColumnToRaw[idx];
    if (rawName) {
      byRaw.set(rawName, (byRaw.get(rawName) ?? 0) + Math.abs(val));
    }
  });

  const total = Array.from(byRaw.values()).reduce((a, b) => a + b, 0);
  const items = Array.from(byRaw.entries()).map(([feature, rawVal]) => ({
    feature,
    importance: total > 1e-12 ? Number(((rawVal / total) * 100).toFixed(1)) : 0,
  }));

  items.sort((a, b) => b.importance - a.importance);
  return items;
}

function fitRidgeRegression(X: number[][], y: number[], alpha = 1.5) {
  const n = X.length;
  const p = X[0].length;
  const dim = p + 1;
  const XtX: number[][] = Array.from({ length: dim }, () => new Array(dim).fill(0));
  const Xty: number[] = new Array(dim).fill(0);

  for (let i = 0; i < n; i++) {
    const xi = X[i];
    const yi = y[i];
    Xty[0] += yi;
    XtX[0][0] += 1;
    for (let j = 0; j < p; j++) {
      const xij = xi[j];
      XtX[0][j + 1] += xij;
      XtX[j + 1][0] += xij;
      Xty[j + 1] += xij * yi;
      for (let k = j; k < p; k++) {
        XtX[j + 1][k + 1] += xij * xi[k];
      }
    }
  }

  for (let j = 0; j < p; j++) {
    for (let k = 0; k < j; k++) {
      XtX[j + 1][k + 1] = XtX[k + 1][j + 1];
    }
    XtX[j + 1][j + 1] += alpha;
  }

  const sol = solveLinearSystem(XtX, Xty, 1e-4);
  const bias = sol[0];
  const weights = sol.slice(1);
  return { bias, weights };
}

async function fitLogisticRegression(
  X: number[][],
  y: number[],
  numClasses: number,
  l2 = 0.01,
  epochs = 280
) {
  const n = X.length;
  const p = X[0].length;

  if (numClasses === 2) {
    const weights = new Array(p).fill(0);
    let bias = 0;
    const lr = 0.25;

    for (let ep = 0; ep < epochs; ep++) {
      if (ep > 0 && ep % 70 === 0) {
        await yieldToBrowser();
      }
      const gradW = new Array(p).fill(0);
      let gradB = 0;

      for (let i = 0; i < n; i++) {
        let z = bias;
        const xi = X[i];
        for (let j = 0; j < p; j++) z += weights[j] * xi[j];
        const pred = sigmoid(z);
        const err = pred - y[i];
        gradB += err;
        for (let j = 0; j < p; j++) gradW[j] += err * xi[j];
      }

      const step = lr / (1 + ep * 0.006);
      bias -= step * (gradB / n);
      let maxDelta = Math.abs(step * (gradB / n));
      for (let j = 0; j < p; j++) {
        const g = gradW[j] / n + l2 * weights[j];
        weights[j] -= step * g;
        if (Math.abs(step * g) > maxDelta) maxDelta = Math.abs(step * g);
      }
      if (maxDelta < 1e-6) break;
    }

    return {
      kind: 'linear' as const,
      weights,
      bias,
      isSigmoidProbability: true,
    };
  }

  const multiWeights: number[][] = Array.from({ length: numClasses }, () =>
    new Array(p).fill(0)
  );
  const multiBias = new Array(numClasses).fill(0);
  const lr = 0.25;

  for (let ep = 0; ep < epochs; ep++) {
    if (ep > 0 && ep % 50 === 0) {
      await yieldToBrowser();
    }
    const gradW: number[][] = Array.from({ length: numClasses }, () =>
      new Array(p).fill(0)
    );
    const gradB = new Array(numClasses).fill(0);

    for (let i = 0; i < n; i++) {
      const xi = X[i];
      const logits = new Array(numClasses);
      for (let c = 0; c < numClasses; c++) {
        let z = multiBias[c];
        for (let j = 0; j < p; j++) z += multiWeights[c][j] * xi[j];
        logits[c] = z;
      }
      const probs = softmax(logits);
      for (let c = 0; c < numClasses; c++) {
        const target = y[i] === c ? 1 : 0;
        const err = probs[c] - target;
        gradB[c] += err;
        for (let j = 0; j < p; j++) gradW[c][j] += err * xi[j];
      }
    }

    const step = lr / (1 + ep * 0.006);
    let maxDelta = 0;
    for (let c = 0; c < numClasses; c++) {
      const db = step * (gradB[c] / n);
      multiBias[c] -= db;
      if (Math.abs(db) > maxDelta) maxDelta = Math.abs(db);
      for (let j = 0; j < p; j++) {
        const dw = step * (gradW[c][j] / n + l2 * multiWeights[c][j]);
        multiWeights[c][j] -= dw;
        if (Math.abs(dw) > maxDelta) maxDelta = Math.abs(dw);
      }
    }
    if (maxDelta < 1e-6) break;
  }

  return {
    kind: 'linear' as const,
    weights: [],
    bias: 0,
    multiWeights,
    multiBias,
    isSigmoidProbability: true,
  };
}

interface TreeBuildOptions {
  maxDepth: number;
  minSamplesSplit: number;
  minSamplesLeaf: number;
  maxFeatures?: number;
  rng?: () => number;
}

function buildCartTree(
  X: number[][],
  y: number[],
  indices: number[],
  taskType: 'regression' | 'classification',
  numClasses: number,
  options: TreeBuildOptions,
  featureGainAccum: number[],
  depth = 0
): SerializedTreeNode {
  const n = indices.length;

  const makeLeaf = (): SerializedTreeNode => {
    if (taskType === 'regression') {
      let sum = 0;
      for (const idx of indices) sum += y[idx];
      return { isLeaf: true, value: sum / Math.max(1, n), sampleCount: n };
    }
    const counts = new Array(numClasses).fill(0);
    for (const idx of indices) counts[y[idx]]++;
    const probs = counts.map((c) => c / Math.max(1, n));
    return { isLeaf: true, probs, sampleCount: n };
  };

  if (
    depth >= options.maxDepth ||
    n < options.minSamplesSplit ||
    n < options.minSamplesLeaf * 2
  ) {
    return makeLeaf();
  }

  if (taskType === 'classification') {
    const first = y[indices[0]];
    if (indices.every((idx) => y[idx] === first)) {
      return makeLeaf();
    }
  } else {
    const first = y[indices[0]];
    if (indices.every((idx) => Math.abs(y[idx] - first) < 1e-9)) {
      return makeLeaf();
    }
  }

  const totalFeatures = X[0].length;
  let candidateFeatures: number[];
  if (
    options.maxFeatures &&
    options.maxFeatures < totalFeatures &&
    options.rng
  ) {
    const all = Array.from({ length: totalFeatures }, (_, i) => i);
    for (let i = all.length - 1; i > 0; i--) {
      const j = Math.floor(options.rng() * (i + 1));
      const tmp = all[i];
      all[i] = all[j];
      all[j] = tmp;
    }
    candidateFeatures = all.slice(0, options.maxFeatures);
  } else {
    candidateFeatures = Array.from({ length: totalFeatures }, (_, i) => i);
  }

  let parentImpurity = 0;
  let totalSum = 0;
  const totalCounts = new Array(numClasses).fill(0);

  if (taskType === 'regression') {
    for (const idx of indices) totalSum += y[idx];
    const mean = totalSum / n;
    let sse = 0;
    for (const idx of indices) sse += (y[idx] - mean) ** 2;
    parentImpurity = sse / n;
  } else {
    for (const idx of indices) totalCounts[y[idx]]++;
    let gini = 1;
    for (let c = 0; c < numClasses; c++) {
      const p = totalCounts[c] / n;
      gini -= p * p;
    }
    parentImpurity = gini;
  }

  let bestGain = 1e-9;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (const featIdx of candidateFeatures) {
    const sorted = [...indices].sort((a, b) => X[a][featIdx] - X[b][featIdx]);

    if (taskType === 'regression') {
      let leftSum = 0;
      let leftSqSum = 0;
      let totalSqSum = 0;
      for (const idx of sorted) totalSqSum += y[idx] * y[idx];

      for (let pos = 0; pos < n - 1; pos++) {
        const idx = sorted[pos];
        const yv = y[idx];
        leftSum += yv;
        leftSqSum += yv * yv;

        const nextIdx = sorted[pos + 1];
        if (Math.abs(X[idx][featIdx] - X[nextIdx][featIdx]) < 1e-9) continue;

        const leftCount = pos + 1;
        const rightCount = n - leftCount;
        if (leftCount < options.minSamplesLeaf || rightCount < options.minSamplesLeaf) {
          continue;
        }

        const rightSum = totalSum - leftSum;
        const rightSqSum = totalSqSum - leftSqSum;

        const leftSSE = leftSqSum - (leftSum * leftSum) / leftCount;
        const rightSSE = rightSqSum - (rightSum * rightSum) / rightCount;
        const weightedImpurity = (leftSSE + rightSSE) / n;
        const gain = parentImpurity - weightedImpurity;

        if (gain > bestGain) {
          bestGain = gain;
          bestFeature = featIdx;
          bestThreshold = (X[idx][featIdx] + X[nextIdx][featIdx]) / 2;
        }
      }
    } else {
      const leftCounts = new Array(numClasses).fill(0);
      for (let pos = 0; pos < n - 1; pos++) {
        const idx = sorted[pos];
        leftCounts[y[idx]]++;

        const nextIdx = sorted[pos + 1];
        if (Math.abs(X[idx][featIdx] - X[nextIdx][featIdx]) < 1e-9) continue;

        const leftCount = pos + 1;
        const rightCount = n - leftCount;
        if (leftCount < options.minSamplesLeaf || rightCount < options.minSamplesLeaf) {
          continue;
        }

        let leftGini = 1;
        let rightGini = 1;
        for (let c = 0; c < numClasses; c++) {
          const pl = leftCounts[c] / leftCount;
          const pr = (totalCounts[c] - leftCounts[c]) / rightCount;
          leftGini -= pl * pl;
          rightGini -= pr * pr;
        }
        const weightedGini = (leftCount * leftGini + rightCount * rightGini) / n;
        const gain = parentImpurity - weightedGini;

        if (gain > bestGain) {
          bestGain = gain;
          bestFeature = featIdx;
          bestThreshold = (X[idx][featIdx] + X[nextIdx][featIdx]) / 2;
        }
      }
    }
  }

  if (bestFeature === -1) {
    return makeLeaf();
  }

  featureGainAccum[bestFeature] += bestGain * n;

  const leftIndices: number[] = [];
  const rightIndices: number[] = [];
  for (const idx of indices) {
    if (X[idx][bestFeature] <= bestThreshold) {
      leftIndices.push(idx);
    } else {
      rightIndices.push(idx);
    }
  }

  if (leftIndices.length === 0 || rightIndices.length === 0) {
    return makeLeaf();
  }

  return {
    isLeaf: false,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    sampleCount: n,
    left: buildCartTree(
      X,
      y,
      leftIndices,
      taskType,
      numClasses,
      options,
      featureGainAccum,
      depth + 1
    ),
    right: buildCartTree(
      X,
      y,
      rightIndices,
      taskType,
      numClasses,
      options,
      featureGainAccum,
      depth + 1
    ),
  };
}

export function predictTreeNode(node: SerializedTreeNode, x: number[]): SerializedTreeNode {
  let curr = node;
  while (!curr.isLeaf) {
    const val = x[curr.featureIndex!];
    curr = val <= curr.threshold! ? curr.left! : curr.right!;
  }
  return curr;
}

/**
 * Exact Friedman Newton-Raphson leaf update for logistic loss GBDT trees.
 */
function updateGbdtNewtonLeaves(
  root: SerializedTreeNode,
  X: number[][],
  residuals: number[],
  hessians: number[],
  scaleFactor = 1
): void {
  const leafStats = new Map<SerializedTreeNode, { num: number; den: number }>();

  const collectLeaves = (node: SerializedTreeNode) => {
    if (node.isLeaf) {
      leafStats.set(node, { num: 0, den: 0 });
      return;
    }
    if (node.left) collectLeaves(node.left);
    if (node.right) collectLeaves(node.right);
  };
  collectLeaves(root);

  for (let i = 0; i < X.length; i++) {
    const leaf = predictTreeNode(root, X[i]);
    const st = leafStats.get(leaf);
    if (st) {
      st.num += residuals[i];
      st.den += hessians[i];
    }
  }

  for (const [leaf, st] of leafStats.entries()) {
    const step = st.den > 1e-8 ? (scaleFactor * st.num) / st.den : 0;
    leaf.value = Math.max(-5, Math.min(5, step));
  }
}

async function fitRandomForest(
  X: number[][],
  y: number[],
  taskType: 'regression' | 'classification',
  numClasses: number,
  params: HyperparameterConfig = {},
  seed = 7331
) {
  const n = X.length;
  const p = X[0].length;
  const nTrees = Number(
    params.nEstimators ?? DEFAULT_SUPERVISED_HYPERPARAMS.random_forest.nEstimators
  );
  const maxDepth = Number(
    params.maxDepth ?? DEFAULT_SUPERVISED_HYPERPARAMS.random_forest.maxDepth
  );
  const minSamplesSplit = Number(
    params.minSamplesSplit ??
      DEFAULT_SUPERVISED_HYPERPARAMS.random_forest.minSamplesSplit
  );
  const minSamplesLeaf = Number(
    params.minSamplesLeaf ??
      DEFAULT_SUPERVISED_HYPERPARAMS.random_forest.minSamplesLeaf
  );

  const maxFeatures = Math.max(1, Math.round(Math.sqrt(p)));
  const rng = createRng(seed);
  const trees: SerializedTreeNode[] = [];
  const gainAccum = new Array(p).fill(0);

  for (let t = 0; t < nTrees; t++) {
    if (t > 0 && t % 4 === 0) {
      await yieldToBrowser();
    }
    const sampleIndices: number[] = [];
    for (let i = 0; i < n; i++) {
      sampleIndices.push(Math.floor(rng() * n));
    }
    const tree = buildCartTree(
      X,
      y,
      sampleIndices,
      taskType,
      numClasses,
      {
        maxDepth,
        minSamplesSplit,
        minSamplesLeaf,
        maxFeatures,
        rng,
      },
      gainAccum
    );
    trees.push(tree);
  }

  return { trees, gainAccum };
}

async function fitGradientBoosting(
  X: number[][],
  y: number[],
  taskType: 'regression' | 'classification',
  numClasses: number,
  params: HyperparameterConfig = {}
) {
  const n = X.length;
  const p = X[0].length;
  const allIndices = Array.from({ length: n }, (_, i) => i);
  const gainAccum = new Array(p).fill(0);

  const learningRate = Number(
    params.learningRate ?? DEFAULT_SUPERVISED_HYPERPARAMS.gradient_boosting.learningRate
  );
  const nEstimators = Number(
    params.nEstimators ?? DEFAULT_SUPERVISED_HYPERPARAMS.gradient_boosting.nEstimators
  );
  const maxDepth = Number(
    params.maxDepth ?? DEFAULT_SUPERVISED_HYPERPARAMS.gradient_boosting.maxDepth
  );
  const minSamplesSplit = Number(
    params.minSamplesSplit ??
      DEFAULT_SUPERVISED_HYPERPARAMS.gradient_boosting.minSamplesSplit
  );
  const minSamplesLeaf = Number(
    params.minSamplesLeaf ??
      DEFAULT_SUPERVISED_HYPERPARAMS.gradient_boosting.minSamplesLeaf
  );

  if (taskType === 'regression') {
    const baseScore = y.reduce((a, b) => a + b, 0) / n;
    const preds = new Array(n).fill(baseScore);
    const trees: SerializedTreeNode[] = [];

    for (let m = 0; m < nEstimators; m++) {
      if (m > 0 && m % 6 === 0) {
        await yieldToBrowser();
      }
      const residuals = y.map((yi, i) => yi - preds[i]);
      const tree = buildCartTree(
        X,
        residuals,
        allIndices,
        'regression',
        1,
        { maxDepth, minSamplesSplit, minSamplesLeaf },
        gainAccum
      );
      trees.push(tree);
      for (let i = 0; i < n; i++) {
        preds[i] += learningRate * (predictTreeNode(tree, X[i]).value ?? 0);
      }
    }

    return {
      weights: {
        kind: 'gbdt' as const,
        learningRate,
        baseScore,
        trees,
      },
      gainAccum,
    };
  }

  if (numClasses === 2) {
    const posRate = Math.min(
      0.99,
      Math.max(0.01, y.reduce((a, b) => a + b, 0) / n)
    );
    const baseScore = Math.log(posRate / (1 - posRate));
    const rawF = new Array(n).fill(baseScore);
    const trees: SerializedTreeNode[] = [];

    for (let m = 0; m < nEstimators; m++) {
      if (m > 0 && m % 6 === 0) {
        await yieldToBrowser();
      }
      const probs = rawF.map((f) => sigmoid(f));
      const pseudoResiduals = y.map((yi, i) => yi - probs[i]);
      const hessians = probs.map((pr) => Math.max(1e-6, pr * (1 - pr)));

      const tree = buildCartTree(
        X,
        pseudoResiduals,
        allIndices,
        'regression',
        1,
        { maxDepth, minSamplesSplit, minSamplesLeaf },
        gainAccum
      );
      // Exact Newton-Raphson leaf step (replaces arbitrary 2.2 scalar)
      updateGbdtNewtonLeaves(tree, X, pseudoResiduals, hessians, 1.0);
      trees.push(tree);

      for (let i = 0; i < n; i++) {
        rawF[i] += learningRate * (predictTreeNode(tree, X[i]).value ?? 0);
      }
    }

    return {
      weights: {
        kind: 'gbdt' as const,
        learningRate,
        baseScore,
        trees,
      },
      gainAccum,
    };
  }

  // Multiclass GBDT with Friedman (K-1)/K Newton leaf updates
  const multiRounds = Math.min(nEstimators, 30);
  const multiBaseScores = new Array(numClasses).fill(0);
  const rawF: number[][] = Array.from({ length: n }, () =>
    new Array(numClasses).fill(0)
  );
  const multiTrees: SerializedTreeNode[][] = [];
  const kScale = (numClasses - 1) / numClasses;

  for (let m = 0; m < multiRounds; m++) {
    if (m > 0 && m % 4 === 0) {
      await yieldToBrowser();
    }
    const roundTrees: SerializedTreeNode[] = [];
    const probsMatrix = rawF.map((row) => softmax(row));

    for (let c = 0; c < numClasses; c++) {
      const residuals = y.map((yi, i) => (yi === c ? 1 : 0) - probsMatrix[i][c]);
      const hessians = residuals.map((r) => Math.max(1e-6, Math.abs(r) * (1 - Math.abs(r))));
      const tree = buildCartTree(
        X,
        residuals,
        allIndices,
        'regression',
        1,
        { maxDepth, minSamplesSplit, minSamplesLeaf },
        gainAccum
      );
      updateGbdtNewtonLeaves(tree, X, residuals, hessians, kScale);
      roundTrees.push(tree);

      for (let i = 0; i < n; i++) {
        rawF[i][c] += learningRate * (predictTreeNode(tree, X[i]).value ?? 0);
      }
    }
    multiTrees.push(roundTrees);
  }

  return {
    weights: {
      kind: 'gbdt' as const,
      learningRate,
      baseScore: 0,
      multiBaseScores,
      multiTrees,
    },
    gainAccum,
  };
}

export function predictEncodedVector(
  weights: SerializedModelWeights,
  x: number[],
  taskType: SupervisedTaskType,
  numClasses: number
): { value: number; probs?: number[] } {
  if (
    weights.kind === 'knn' ||
    weights.kind === 'naive_bayes' ||
    weights.kind === 'adaboost'
  ) {
    return predictExtraVector(weights, x, taskType, numClasses);
  }
  if (weights.kind === 'linear') {
    if (taskType === 'regression') {
      let sum = weights.bias;
      for (let j = 0; j < x.length; j++) sum += weights.weights[j] * x[j];
      return { value: sum };
    }
    if (weights.multiWeights && weights.multiBias) {
      const logits = weights.multiWeights.map((wRow, c) => {
        let z = weights.multiBias![c];
        for (let j = 0; j < x.length; j++) z += wRow[j] * x[j];
        return z;
      });
      const probs = softmax(logits);
      const bestClass = probs.indexOf(Math.max(...probs));
      return { value: bestClass, probs };
    }
    let z = weights.bias;
    for (let j = 0; j < x.length; j++) z += weights.weights[j] * x[j];
    const p1 = sigmoid(z);
    const probs = [1 - p1, p1];
    return { value: p1 >= 0.5 ? 1 : 0, probs };
  }

  if (weights.kind === 'tree') {
    const leaf = predictTreeNode(weights.tree, x);
    if (taskType === 'regression') {
      return { value: leaf.value ?? 0 };
    }
    const probs = leaf.probs ?? new Array(numClasses).fill(1 / numClasses);
    return { value: probs.indexOf(Math.max(...probs)), probs };
  }

  if (weights.kind === 'forest') {
    if (taskType === 'regression') {
      let sum = 0;
      for (const tree of weights.trees) {
        sum += predictTreeNode(tree, x).value ?? 0;
      }
      return { value: sum / weights.trees.length };
    }
    const avgProbs = new Array(numClasses).fill(0);
    for (const tree of weights.trees) {
      const leafProbs = predictTreeNode(tree, x).probs ?? [];
      for (let c = 0; c < numClasses; c++) {
        avgProbs[c] += (leafProbs[c] ?? 0) / weights.trees.length;
      }
    }
    return { value: avgProbs.indexOf(Math.max(...avgProbs)), probs: avgProbs };
  }

  if (taskType === 'regression') {
    let score = weights.baseScore;
    for (const tree of weights.trees ?? []) {
      score += weights.learningRate * (predictTreeNode(tree, x).value ?? 0);
    }
    return { value: score };
  }

  if (weights.multiTrees && weights.multiBaseScores) {
    const logits = [...weights.multiBaseScores];
    for (const round of weights.multiTrees) {
      for (let c = 0; c < numClasses; c++) {
        logits[c] += weights.learningRate * (predictTreeNode(round[c], x).value ?? 0);
      }
    }
    const probs = softmax(logits);
    return { value: probs.indexOf(Math.max(...probs)), probs };
  }

  let logOdds = weights.baseScore;
  for (const tree of weights.trees ?? []) {
    logOdds += weights.learningRate * (predictTreeNode(tree, x).value ?? 0);
  }
  const p1 = sigmoid(logOdds);
  const probs = [1 - p1, p1];
  return { value: p1 >= 0.5 ? 1 : 0, probs };
}

export function predictSingleRow(
  weights: SerializedModelWeights,
  x: number[],
  preprocessor: PreprocessorState
): PredictionOutput {
  const numClasses = preprocessor.classLabels?.length ?? 2;
  const out = predictEncodedVector(weights, x, preprocessor.taskType, numClasses);

  if (preprocessor.taskType === 'regression') {
    const val = out.value;
    const absMax = Math.max(
      Math.abs(preprocessor.targetMin ?? 0),
      Math.abs(preprocessor.targetMax ?? 0)
    );
    const formatted =
      absMax >= 1000
        ? val.toLocaleString(undefined, { maximumFractionDigits: 0 })
        : val.toLocaleString(undefined, { maximumFractionDigits: 2 });

    return {
      taskType: 'regression',
      rawPrediction: val,
      formattedPrediction: formatted,
    };
  }

  const labels = preprocessor.classLabels ?? ['0', '1'];
  const probs = out.probs ?? labels.map((_, i) => (i === out.value ? 1 : 0));
  const bestIdx = out.value;
  const bestLabel = labels[bestIdx] ?? String(bestIdx);
  const confidence = probs[bestIdx] ?? 1;

  return {
    taskType: 'classification',
    rawPrediction: bestLabel,
    formattedPrediction: bestLabel,
    confidence,
    classProbabilities: labels.map((label, idx) => ({
      label,
      probability: probs[idx] ?? 0,
    })),
  };
}

const EXTRA_SUPERVISED_KEYS = new Set<ExpandedSupervisedModelKey>([
  'linear_regression',
  'lasso',
  'svr',
  'knn',
  'svm',
  'naive_bayes',
  'lda',
  'adaboost',
]);

export interface FitSupervisedParams {
  algoKey: SupervisedModelKey;
  XTrain: number[][];
  yTrain: number[];
  taskType: SupervisedTaskType;
  numClasses: number;
  preprocessor: PreprocessorState;
  hyperparameters?: HyperparameterConfig;
  seed?: number;
}

export async function fitSupervisedModel(params: FitSupervisedParams): Promise<{
  name: string;
  sklearnName: string;
  family: string;
  weights: SerializedModelWeights;
  featureImportances: FeatureImportanceItem[];
  resolvedHyperparams: HyperparameterConfig;
  trainingTimeMs: number;
}> {
  const {
    algoKey,
    XTrain,
    yTrain,
    taskType,
    numClasses,
    preprocessor,
    hyperparameters,
    seed = 42,
  } = params;

  const defaultHp = DEFAULT_SUPERVISED_HYPERPARAMS[algoKey];
  const resolvedHyperparams: HyperparameterConfig = {
    ...defaultHp,
    ...(hyperparameters ?? {}),
  };

  const t0 = performance.now();
  let name = '';
  let sklearnName = '';
  let family = '';
  let weights: SerializedModelWeights;
  let encodedImportances: number[] = new Array(preprocessor.encodedFeatureCount).fill(0);

  if (EXTRA_SUPERVISED_KEYS.has(algoKey as ExpandedSupervisedModelKey)) {
    const extraRes = await trainExtraSupervisedAlgorithm(
      algoKey as ExpandedSupervisedModelKey,
      XTrain,
      yTrain,
      taskType,
      numClasses,
      resolvedHyperparams,
      seed
    );
    name = extraRes.name;
    sklearnName = extraRes.sklearnName;
    family = extraRes.family;
    weights = extraRes.weights;
    encodedImportances = extraRes.encodedImportances;
  } else if (algoKey === 'ridge') {
    name = 'Ridge Regression';
    sklearnName = 'Ridge';
    family = 'Linear (L2)';
    const alpha = Number(resolvedHyperparams.alpha ?? 1.5);
    const res = fitRidgeRegression(XTrain, yTrain, alpha);
    weights = { kind: 'linear', weights: res.weights, bias: res.bias };
    encodedImportances = res.weights.map((w) => Math.abs(w));
  } else if (algoKey === 'logistic') {
    name = 'Logistic Regression';
    sklearnName = 'LogisticRegression';
    family = 'Linear (L2)';
    const l2 = Number(resolvedHyperparams.l2 ?? 0.01);
    const epochs = Number(resolvedHyperparams.epochs ?? 280);
    const res = await fitLogisticRegression(XTrain, yTrain, numClasses, l2, epochs);
    weights = res;
    if (res.multiWeights) {
      encodedImportances = new Array(preprocessor.encodedFeatureCount).fill(0);
      for (const wRow of res.multiWeights) {
        wRow.forEach((w, idx) => {
          encodedImportances[idx] += Math.abs(w);
        });
      }
    } else {
      encodedImportances = res.weights.map((w) => Math.abs(w));
    }
  } else if (algoKey === 'decision_tree') {
    name = 'Decision Tree';
    sklearnName =
      taskType === 'regression' ? 'DecisionTreeRegressor' : 'DecisionTreeClassifier';
    family = 'CART Tree';
    const maxDepth = Number(resolvedHyperparams.maxDepth ?? 6);
    const minSamplesSplit = Number(resolvedHyperparams.minSamplesSplit ?? 5);
    const minSamplesLeaf = Number(resolvedHyperparams.minSamplesLeaf ?? 2);
    const gainAccum = new Array(preprocessor.encodedFeatureCount).fill(0);
    const allIdx = Array.from({ length: XTrain.length }, (_, i) => i);
    await yieldToBrowser();
    const tree = buildCartTree(
      XTrain,
      yTrain,
      allIdx,
      taskType,
      numClasses,
      { maxDepth, minSamplesSplit, minSamplesLeaf },
      gainAccum
    );
    weights = { kind: 'tree', tree };
    encodedImportances = gainAccum;
  } else if (algoKey === 'random_forest') {
    const nTrees = Number(resolvedHyperparams.nEstimators ?? 24);
    name = 'Random Forest';
    sklearnName =
      taskType === 'regression' ? 'RandomForestRegressor' : 'RandomForestClassifier';
    family = `Bagged Ensemble (${nTrees} Trees)`;
    const res = await fitRandomForest(
      XTrain,
      yTrain,
      taskType,
      numClasses,
      resolvedHyperparams,
      seed + 7331
    );
    weights = { kind: 'forest', trees: res.trees };
    encodedImportances = res.gainAccum;
  } else {
    const nEst = Number(resolvedHyperparams.nEstimators ?? 36);
    name = 'Gradient Boosting';
    sklearnName =
      taskType === 'regression'
        ? 'GradientBoostingRegressor'
        : 'GradientBoostingClassifier';
    family = `Boosted Ensemble (${nEst} Stages)`;
    const res = await fitGradientBoosting(
      XTrain,
      yTrain,
      taskType,
      numClasses,
      resolvedHyperparams
    );
    weights = res.weights;
    encodedImportances = res.gainAccum;
  }

  const trainingTimeMs = Math.max(1, Math.round(performance.now() - t0));
  const featureImportances = aggregateImportances(encodedImportances, preprocessor);

  return {
    name,
    sklearnName,
    family,
    weights,
    featureImportances,
    resolvedHyperparams,
    trainingTimeMs,
  };
}

export async function trainSingleAlgorithm(
  algoKey: SupervisedModelKey,
  data: SplitPreparedData,
  options?: {
    hyperparameters?: HyperparameterConfig;
    seed?: number;
  }
): Promise<TrainedModelResult> {
  const { preprocessor, XTrain, yTrain, XTest, yTest } = data;
  const taskType = preprocessor.taskType;
  const numClasses = preprocessor.classLabels?.length ?? 2;

  const fitted = await fitSupervisedModel({
    algoKey,
    XTrain,
    yTrain,
    taskType,
    numClasses,
    preprocessor,
    hyperparameters: options?.hyperparameters,
    seed: options?.seed ?? preprocessor.randomSeed ?? 42,
  });

  const predStart = performance.now();
  const outs = XTest.map((x) =>
    predictEncodedVector(fitted.weights, x, taskType, numClasses)
  );
  const predictionTimeMs = Math.max(0.1, Number((performance.now() - predStart).toFixed(2)));
  const yPred = outs.map((o) => o.value);

  const defaultParams = DEFAULT_SUPERVISED_HYPERPARAMS[algoKey];
  const isTuned =
    JSON.stringify(fitted.resolvedHyperparams) !== JSON.stringify(defaultParams);

  if (taskType === 'regression') {
    const metrics = evaluateRegression(yTest, yPred);
    const regressionPoints: RegressionPoint[] = yTest.map((actual, i) => ({
      actual,
      predicted: yPred[i],
      rowIndex: i + 1,
    }));

    return {
      key: algoKey,
      name: fitted.name,
      sklearnName: fitted.sklearnName,
      family: fitted.family,
      algorithmVersion: ALGORITHM_VERSIONS[algoKey],
      hyperparameters: fitted.resolvedHyperparams,
      defaultHyperparameters: defaultParams,
      isTuned,
      trainingTimeMs: fitted.trainingTimeMs,
      predictionTimeMs,
      primaryScore: metrics.r2 ?? 0,
      metrics,
      featureImportances: fitted.featureImportances,
      regressionPoints,
      weights: fitted.weights,
      isWinner: false,
    };
  }

  const yProbs = outs.map(
    (o) => o.probs ?? preprocessor.classLabels!.map((_, idx) => (idx === o.value ? 1 : 0))
  );
  const { metrics, confusionMatrix, rocCurve } = evaluateClassification(
    yTest,
    yPred,
    preprocessor.classLabels!,
    yProbs
  );

  return {
    key: algoKey,
    name: fitted.name,
    sklearnName: fitted.sklearnName,
    family: fitted.family,
    algorithmVersion: ALGORITHM_VERSIONS[algoKey],
    hyperparameters: fitted.resolvedHyperparams,
    defaultHyperparameters: defaultParams,
    isTuned,
    trainingTimeMs: fitted.trainingTimeMs,
    predictionTimeMs,
    primaryScore: metrics.accuracy ?? 0,
    metrics,
    featureImportances: fitted.featureImportances,
    confusionMatrix,
    rocCurve,
    weights: fitted.weights,
    isWinner: false,
  };
}
