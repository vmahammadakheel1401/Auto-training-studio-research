import { predictEncodedVector, predictTreeNode } from '../algorithms';
import { toOptimizationObjective } from '../evaluation/metrics';
import { createRng, seededShuffle, solveLinearSystem } from '../math/linalg';
import {
  AutoMLRunResult,
  FeatureImportanceItem,
  GlobalExplanation,
  LocalContributionItem,
  LocalExplanation,
  OptimizationMetric,
  PermutationImportanceItem,
  PreprocessorState,
  SerializedModelWeights,
  SerializedTreeNode,
  SupervisedTaskType,
} from '../types';

// ============================================================================
// Scalar Model Output Helper (for unified margin / regression / probability)
// ============================================================================

function getScalarOutput(
  weights: SerializedModelWeights,
  x: number[],
  taskType: SupervisedTaskType,
  numClasses: number,
  targetClassIdx: number
): { value: number; isLogOdds: boolean } {
  if (taskType === 'regression') {
    return {
      value: predictEncodedVector(weights, x, 'regression', 1).value,
      isLogOdds: false,
    };
  }

  if (weights.kind === 'linear') {
    if (weights.multiWeights && weights.multiBias) {
      let z = weights.multiBias[targetClassIdx] ?? 0;
      const wRow = weights.multiWeights[targetClassIdx] ?? [];
      for (let j = 0; j < x.length; j++) z += (wRow[j] ?? 0) * x[j];
      return { value: z, isLogOdds: true };
    }
    let z = weights.bias;
    for (let j = 0; j < x.length; j++) z += (weights.weights[j] ?? 0) * x[j];
    const signed = targetClassIdx === 1 ? z : -z;
    return { value: signed, isLogOdds: true };
  }

  if (weights.kind === 'tree') {
    const leaf = predictTreeNode(weights.tree, x);
    return { value: leaf.probs?.[targetClassIdx] ?? 0, isLogOdds: false };
  }

  if (weights.kind === 'forest') {
    let sum = 0;
    for (const t of weights.trees) {
      const leaf = predictTreeNode(t, x);
      sum += leaf.probs?.[targetClassIdx] ?? 0;
    }
    return { value: sum / Math.max(1, weights.trees.length), isLogOdds: false };
  }

  if (weights.kind === 'gbdt') {
    if (weights.multiTrees && weights.multiBaseScores) {
      let z = weights.multiBaseScores[targetClassIdx] ?? 0;
      for (const round of weights.multiTrees) {
        z += weights.learningRate * (predictTreeNode(round[targetClassIdx], x).value ?? 0);
      }
      return { value: z, isLogOdds: true };
    }
    let z = weights.baseScore;
    for (const t of weights.trees ?? []) {
      z += weights.learningRate * (predictTreeNode(t, x).value ?? 0);
    }
    return { value: targetClassIdx === 1 ? z : -z, isLogOdds: true };
  }

  const out = predictEncodedVector(weights, x, 'classification', numClasses);
  return {
    value: out.probs?.[targetClassIdx] ?? (out.value === targetClassIdx ? 1 : 0),
    isLogOdds: false,
  };
}

// ============================================================================
// Exact TreeSHAP (Lundberg et al., 2020 - Path-Dependent Algorithm 2)
// ============================================================================

interface PathElem {
  d: number;
  z: number;
  o: number;
  w: number;
}

function extendPath(
  path: PathElem[],
  pzero: number,
  pone: number,
  featureIndex: number
): PathElem[] {
  const depth = path.length;
  const next = path.map((e) => ({ ...e }));
  next.push({
    d: featureIndex,
    z: pzero,
    o: pone,
    w: depth === 0 ? 1 : 0,
  });

  for (let i = depth - 1; i >= 0; i--) {
    next[i + 1].w += (pone * next[i].w * (i + 1)) / (depth + 1);
    next[i].w = (pzero * next[i].w * (depth - i)) / (depth + 1);
  }
  return next;
}

function unwindPath(path: PathElem[], idx: number): PathElem[] {
  const depth = path.length - 1;
  const next = path.map((e) => ({ ...e }));
  let n = next[depth].w;
  const one = next[idx].o;
  const zero = next[idx].z;

  if (one !== 0) {
    for (let j = depth - 1; j >= 0; j--) {
      const t = next[j].w;
      next[j].w = (n * (depth + 1)) / ((j + 1) * one);
      n = t - (next[j].w * zero * (depth - j)) / (depth + 1);
    }
  } else {
    for (let j = depth - 1; j >= 0; j--) {
      next[j].w = (next[j].w * (depth + 1)) / (zero * (depth - j));
    }
  }

  for (let j = idx; j < depth; j++) {
    next[j].d = next[j + 1].d;
    next[j].z = next[j + 1].z;
    next[j].o = next[j + 1].o;
  }
  next.pop();
  return next;
}

function unwoundSum(path: PathElem[], idx: number): number {
  const depth = path.length - 1;
  let total = 0;
  let n = path[depth].w;
  const one = path[idx].o;
  const zero = path[idx].z;

  if (one !== 0) {
    for (let j = depth - 1; j >= 0; j--) {
      const tmp = (n * (depth + 1)) / ((j + 1) * one);
      total += tmp;
      n = path[j].w - (tmp * zero * (depth - j)) / (depth + 1);
    }
  } else {
    for (let j = depth - 1; j >= 0; j--) {
      total += (path[j].w * (depth + 1)) / (zero * (depth - j));
    }
  }
  return total;
}

function getLeafScalar(
  node: SerializedTreeNode,
  taskType: SupervisedTaskType,
  targetClassIdx: number,
  isGbdtLeaf: boolean
): number {
  if (isGbdtLeaf || taskType === 'regression') {
    return node.value ?? 0;
  }
  return node.probs?.[targetClassIdx] ?? 0;
}

function computeTreeExpectedValue(
  node: SerializedTreeNode,
  taskType: SupervisedTaskType,
  targetClassIdx: number,
  isGbdtLeaf: boolean
): number {
  if (node.isLeaf) {
    return getLeafScalar(node, taskType, targetClassIdx, isGbdtLeaf);
  }
  const nParent = Math.max(1, node.sampleCount ?? 2);
  const nLeft = node.left?.sampleCount ?? 1;
  const nRight = node.right?.sampleCount ?? 1;
  const wLeft = nLeft / nParent;
  const wRight = nRight / nParent;
  return (
    wLeft * computeTreeExpectedValue(node.left!, taskType, targetClassIdx, isGbdtLeaf) +
    wRight * computeTreeExpectedValue(node.right!, taskType, targetClassIdx, isGbdtLeaf)
  );
}

function treeShapEncoded(
  tree: SerializedTreeNode,
  x: number[],
  encodedFeatureCount: number,
  taskType: SupervisedTaskType,
  targetClassIdx: number,
  isGbdtLeaf: boolean
): { phi: number[]; expectedValue: number } {
  const phi = new Array<number>(encodedFeatureCount).fill(0);

  function recurse(
    node: SerializedTreeNode,
    path: PathElem[],
    pzero: number,
    pone: number,
    parentFeature: number
  ) {
    if (pone === 0 && pzero === 0) return;
    const extPath = extendPath(path, pzero, pone, parentFeature);

    if (node.isLeaf) {
      const val = getLeafScalar(node, taskType, targetClassIdx, isGbdtLeaf);
      for (let i = 1; i < extPath.length; i++) {
        const w = unwoundSum(extPath, i);
        const featIdx = extPath[i].d;
        if (featIdx >= 0 && featIdx < encodedFeatureCount) {
          phi[featIdx] += w * (extPath[i].o - extPath[i].z) * val;
        }
      }
      return;
    }

    const splitFeat = node.featureIndex!;
    const threshold = node.threshold!;
    const hotChild = x[splitFeat] <= threshold ? node.left! : node.right!;
    const coldChild = x[splitFeat] <= threshold ? node.right! : node.left!;

    const nParent = Math.max(1, node.sampleCount ?? 2);
    const rHot = Math.max(1e-9, (hotChild.sampleCount ?? 1) / nParent);
    const rCold = Math.max(1e-9, (coldChild.sampleCount ?? 1) / nParent);

    let iz = 1;
    let io = 1;
    let workingPath = extPath;
    const existingIdx = workingPath.findIndex((e, idx) => idx > 0 && e.d === splitFeat);
    if (existingIdx >= 0) {
      iz = workingPath[existingIdx].z;
      io = workingPath[existingIdx].o;
      workingPath = unwindPath(workingPath, existingIdx);
    }

    recurse(hotChild, workingPath, iz * rHot, io, splitFeat);
    recurse(coldChild, workingPath, iz * rCold, 0, splitFeat);
  }

  recurse(tree, [], 1, 1, -1);
  const expectedValue = computeTreeExpectedValue(tree, taskType, targetClassIdx, isGbdtLeaf);
  return { phi, expectedValue };
}

function hasCompleteSampleCounts(node: SerializedTreeNode): boolean {
  if (node.sampleCount === undefined) return false;
  if (node.isLeaf) return true;
  return (
    !!node.left &&
    !!node.right &&
    hasCompleteSampleCounts(node.left) &&
    hasCompleteSampleCounts(node.right)
  );
}

// ============================================================================
// KernelSHAP (Constrained Coalition Regression over Raw Features)
// ============================================================================

function nChooseK(n: number, k: number): number {
  if (k <= 0 || k >= n) return 1;
  const kk = Math.min(k, n - k);
  let num = 1;
  let den = 1;
  for (let i = 1; i <= kk; i++) {
    num *= n - kk + i;
    den *= i;
  }
  return num / den;
}

function kernelShapRawFeatures(params: {
  weights: SerializedModelWeights;
  x: number[];
  backgroundRows: number[][];
  preprocessor: PreprocessorState;
  taskType: SupervisedTaskType;
  numClasses: number;
  targetClassIdx: number;
  seed: number;
}): {
  rawShap: number[];
  baseValue: number;
  predictedValue: number;
  exactEnumeration: boolean;
} {
  const {
    weights,
    x,
    backgroundRows,
    preprocessor,
    taskType,
    numClasses,
    targetClassIdx,
    seed,
  } = params;

  const M = preprocessor.specs.length;
  const bgSample = backgroundRows.slice(0, 18);
  const bgCount = Math.max(1, bgSample.length);

  const evalCoalitionMask = (mask: number[]): number => {
    let sum = 0;
    for (let b = 0; b < bgCount; b++) {
      const hybrid = [...bgSample[b]];
      for (let f = 0; f < M; f++) {
        if (mask[f] === 1) {
          const spec = preprocessor.specs[f];
          for (let off = 0; off < spec.encodedLength; off++) {
            hybrid[spec.encodedStartIndex + off] = x[spec.encodedStartIndex + off];
          }
        }
      }
      sum += getScalarOutput(weights, hybrid, taskType, numClasses, targetClassIdx).value;
    }
    return sum / bgCount;
  };

  const baseValue = evalCoalitionMask(new Array(M).fill(0));
  const predictedValue = getScalarOutput(
    weights,
    x,
    taskType,
    numClasses,
    targetClassIdx
  ).value;

  if (M === 0) {
    return { rawShap: [], baseValue, predictedValue, exactEnumeration: true };
  }
  if (M === 1) {
    return {
      rawShap: [predictedValue - baseValue],
      baseValue,
      predictedValue,
      exactEnumeration: true,
    };
  }

  const coalitions: { mask: number[]; weight: number }[] = [];
  let exactEnumeration = false;

  if (M <= 7) {
    exactEnumeration = true;
    const totalMasks = 1 << M;
    for (let bits = 1; bits < totalMasks - 1; bits++) {
      const mask = new Array(M).fill(0);
      let s = 0;
      for (let f = 0; f < M; f++) {
        if (bits & (1 << f)) {
          mask[f] = 1;
          s++;
        }
      }
      const w = (M - 1) / (nChooseK(M, s) * s * (M - s));
      coalitions.push({ mask, weight: w });
    }
  } else {
    const rng = createRng(seed);
    const seen = new Set<string>();
    const addCoalition = (mask: number[]) => {
      const s = mask.reduce((a, b) => a + b, 0);
      if (s === 0 || s === M) return;
      const sig = mask.join('');
      if (seen.has(sig)) return;
      seen.add(sig);
      const w = (M - 1) / (nChooseK(M, s) * s * (M - s));
      coalitions.push({ mask, weight: w });
    };

    // Singletons & Leave-One-Out coalitions first (highest Shapley weight)
    for (let f = 0; f < M; f++) {
      const single = new Array(M).fill(0);
      single[f] = 1;
      addCoalition(single);
      const loo = new Array(M).fill(1);
      loo[f] = 0;
      addCoalition(loo);
    }

    const targetSize = Math.min(140, Math.max(64, M * 10));
    let attempts = 0;
    while (coalitions.length < targetSize && attempts < targetSize * 8) {
      attempts++;
      const s = 1 + Math.floor(rng() * (M - 1));
      const idxs = seededShuffle(
        Array.from({ length: M }, (_, i) => i),
        seed + attempts * 19
      ).slice(0, s);
      const mask = new Array(M).fill(0);
      for (const idx of idxs) mask[idx] = 1;
      addCoalition(mask);
    }
  }

  // Solve Weighted Least Squares with KKT efficiency constraint: sum(phi) = pred - base
  const A: number[][] = Array.from({ length: M }, () => new Array(M).fill(0));
  const bVec: number[] = new Array(M).fill(0);

  for (const col of coalitions) {
    const yDiff = evalCoalitionMask(col.mask) - baseValue;
    const w = col.weight;
    for (let i = 0; i < M; i++) {
      if (col.mask[i] === 0) continue;
      bVec[i] += w * yDiff;
      for (let j = 0; j < M; j++) {
        if (col.mask[j] === 1) A[i][j] += w;
      }
    }
  }

  // Build (M + 1) x (M + 1) KKT matrix [A, 1; 1^T, 0] * [phi; lambda] = [b; pred - base]
  const kktA: number[][] = Array.from({ length: M + 1 }, () => new Array(M + 1).fill(0));
  const kktB: number[] = new Array(M + 1).fill(0);
  for (let i = 0; i < M; i++) {
    kktB[i] = bVec[i];
    for (let j = 0; j < M; j++) {
      kktA[i][j] = A[i][j] + (i === j ? 1e-6 : 0);
    }
    kktA[i][M] = 1;
    kktA[M][i] = 1;
  }
  kktB[M] = predictedValue - baseValue;

  const sol = solveLinearSystem(kktA, kktB, 1e-6);
  const rawShap = sol.slice(0, M);

  return {
    rawShap,
    baseValue,
    predictedValue,
    exactEnumeration,
  };
}

// ============================================================================
// Public Local Prediction Explanation
// ============================================================================

export function explainLocalPrediction(params: {
  run: AutoMLRunResult;
  x: number[];
  rawRow: Record<string, string | number>;
  backgroundXTrain: number[][];
  rowIndex?: number;
  targetClassIdx?: number;
}): LocalExplanation {
  const {
    run,
    x,
    rawRow,
    backgroundXTrain,
    rowIndex = 0,
    targetClassIdx: explicitClassIdx,
  } = params;
  const { winner, preprocessor, taskType } = run;
  const weights = winner.weights;
  const numClasses = preprocessor.classLabels?.length ?? 2;
  const pEnc = preprocessor.encodedFeatureCount;

  // Determine class being explained (default: predicted class)
  let targetClassIdx = explicitClassIdx ?? 0;
  if (taskType === 'classification' && explicitClassIdx === undefined) {
    targetClassIdx = predictEncodedVector(weights, x, 'classification', numClasses).value;
  }
  const targetClassLabel =
    taskType === 'classification'
      ? preprocessor.classLabels?.[targetClassIdx] ?? String(targetClassIdx)
      : undefined;

  // Background encoded feature means from training split
  const bg = backgroundXTrain.length > 0 ? backgroundXTrain : [x];
  const bgMeans = new Array<number>(pEnc).fill(0);
  for (const row of bg) {
    for (let j = 0; j < pEnc; j++) bgMeans[j] += row[j] ?? 0;
  }
  for (let j = 0; j < pEnc; j++) bgMeans[j] /= Math.max(1, bg.length);

  let rawShap = new Array<number>(preprocessor.specs.length).fill(0);
  let baseValue = 0;
  let predictedValue = 0;
  let method: LocalExplanation['method'] = 'kernel_shap';
  let methodLabel = 'KernelSHAP';
  let isExactShap = true;
  const limitations: string[] = [];

  const aggregateEncodedShap = (encPhi: number[]): number[] => {
    return preprocessor.specs.map((spec) => {
      let s = 0;
      for (let off = 0; off < spec.encodedLength; off++) {
        s += encPhi[spec.encodedStartIndex + off] ?? 0;
      }
      return s;
    });
  };

  if (weights.kind === 'linear') {
    method = 'linear_shap';
    methodLabel = 'Exact Linear SHAP';
    isExactShap = true;

    let wVec: number[];
    let bVal: number;
    if (taskType === 'classification') {
      if (weights.multiWeights && weights.multiBias) {
        wVec = weights.multiWeights[targetClassIdx] ?? new Array(pEnc).fill(0);
        bVal = weights.multiBias[targetClassIdx] ?? 0;
      } else {
        const sign = targetClassIdx === 1 ? 1 : -1;
        wVec = weights.weights.map((w) => w * sign);
        bVal = weights.bias * sign;
      }
      limitations.push(
        `Linear SHAP explains the log-odds / margin score for class "${targetClassLabel}" (probability = sigmoid/softmax of margin).`
      );
    } else {
      wVec = weights.weights;
      bVal = weights.bias;
    }

    let base = bVal;
    let pred = bVal;
    const encPhi = new Array<number>(pEnc).fill(0);
    for (let j = 0; j < pEnc; j++) {
      const wj = wVec[j] ?? 0;
      base += wj * bgMeans[j];
      pred += wj * (x[j] ?? 0);
      encPhi[j] = wj * ((x[j] ?? 0) - bgMeans[j]);
    }
    baseValue = base;
    predictedValue = pred;
    rawShap = aggregateEncodedShap(encPhi);
    limitations.push(
      'Assumes independent feature expectations across the training background mean.'
    );
  } else if (
    (weights.kind === 'tree' && hasCompleteSampleCounts(weights.tree)) ||
    (weights.kind === 'forest' &&
      weights.trees.length > 0 &&
      hasCompleteSampleCounts(weights.trees[0])) ||
    (weights.kind === 'gbdt' &&
      ((weights.trees && weights.trees.length > 0 && hasCompleteSampleCounts(weights.trees[0])) ||
        (weights.multiTrees &&
          weights.multiTrees.length > 0 &&
          hasCompleteSampleCounts(weights.multiTrees[0][0]))))
  ) {
    method = 'tree_shap';
    methodLabel = 'Exact TreeSHAP (Path-Dependent)';
    isExactShap = true;

    if (weights.kind === 'tree') {
      const res = treeShapEncoded(
        weights.tree,
        x,
        pEnc,
        taskType,
        targetClassIdx,
        false
      );
      baseValue = res.expectedValue;
      predictedValue = getScalarOutput(weights, x, taskType, numClasses, targetClassIdx).value;
      rawShap = aggregateEncodedShap(res.phi);
    } else if (weights.kind === 'forest') {
      const encPhi = new Array<number>(pEnc).fill(0);
      let baseSum = 0;
      const mTrees = weights.trees.length;
      for (const t of weights.trees) {
        const res = treeShapEncoded(t, x, pEnc, taskType, targetClassIdx, false);
        baseSum += res.expectedValue;
        for (let j = 0; j < pEnc; j++) encPhi[j] += res.phi[j] / mTrees;
      }
      baseValue = baseSum / Math.max(1, mTrees);
      predictedValue = getScalarOutput(weights, x, taskType, numClasses, targetClassIdx).value;
      rawShap = aggregateEncodedShap(encPhi);
    } else {
      // GBDT
      const encPhi = new Array<number>(pEnc).fill(0);
      if (weights.multiTrees && weights.multiBaseScores) {
        let baseSum = weights.multiBaseScores[targetClassIdx] ?? 0;
        for (const round of weights.multiTrees) {
          const t = round[targetClassIdx];
          const res = treeShapEncoded(t, x, pEnc, 'regression', targetClassIdx, true);
          baseSum += weights.learningRate * res.expectedValue;
          for (let j = 0; j < pEnc; j++) encPhi[j] += weights.learningRate * res.phi[j];
        }
        baseValue = baseSum;
        predictedValue = getScalarOutput(weights, x, taskType, numClasses, targetClassIdx).value;
        rawShap = aggregateEncodedShap(encPhi);
        limitations.push(
          `Gradient Boosting TreeSHAP explains the raw logit for "${targetClassLabel}" before softmax normalization.`
        );
      } else {
        const sign = taskType === 'classification' && targetClassIdx === 0 ? -1 : 1;
        let baseSum = weights.baseScore * sign;
        for (const t of weights.trees ?? []) {
          const res = treeShapEncoded(t, x, pEnc, 'regression', 0, true);
          baseSum += sign * weights.learningRate * res.expectedValue;
          for (let j = 0; j < pEnc; j++) {
            encPhi[j] += sign * weights.learningRate * res.phi[j];
          }
        }
        baseValue = baseSum;
        predictedValue = getScalarOutput(weights, x, taskType, numClasses, targetClassIdx).value;
        rawShap = aggregateEncodedShap(encPhi);
        if (taskType === 'classification') {
          limitations.push(
            `Binary GBDT TreeSHAP explains log-odds for class "${targetClassLabel}" before sigmoid transform.`
          );
        }
      }
    }

    if (preprocessor.specs.some((s) => s.type === 'categorical' && s.encodedLength > 1)) {
      limitations.push(
        'One-hot encoded indicator SHAP values are summed back per categorical feature.'
      );
    }
  } else {
    // KernelSHAP for KNN, Naive Bayes, AdaBoost, or legacy trees missing sampleCount
    const kRes = kernelShapRawFeatures({
      weights,
      x,
      backgroundRows: bg,
      preprocessor,
      taskType,
      numClasses,
      targetClassIdx,
      seed: (run.randomSeed ?? 42) + rowIndex * 41,
    });
    method = 'kernel_shap';
    methodLabel = kRes.exactEnumeration
      ? 'Exact KernelSHAP (Coalition Regression)'
      : 'KernelSHAP (Sampled Coalitions)';
    isExactShap = kRes.exactEnumeration;
    rawShap = kRes.rawShap;
    baseValue = kRes.baseValue;
    predictedValue = kRes.predictedValue;
    limitations.push(
      `Estimated over ${Math.min(18, bg.length)} training background rows using constrained coalition regression; interventional feature independence is assumed.`
    );
  }

  const contributions: LocalContributionItem[] = preprocessor.specs
    .map((spec, idx) => {
      const sv = rawShap[idx] ?? 0;
      const rawVal = rawRow[spec.rawName] ?? spec.median ?? spec.mode ?? '';
      return {
        feature: spec.rawName,
        rawValue: rawVal,
        shapValue: Number(sv.toFixed(6)),
        absContribution: Math.abs(sv),
      };
    })
    .sort((a, b) => b.absContribution - a.absContribution);

  const sumShap = rawShap.reduce((a, b) => a + b, 0);
  const additivityError = Math.abs(baseValue + sumShap - predictedValue);

  return {
    rowIndex,
    baseValue: Number(baseValue.toFixed(6)),
    predictedValue: Number(predictedValue.toFixed(6)),
    targetClassLabel,
    method,
    methodLabel,
    isExactShap,
    additivityError: Number(additivityError.toExponential(3)),
    contributions,
    limitations,
  };
}

// ============================================================================
// Global Explanations: Permutation Importance + Model-Specific + Mean |SHAP|
// ============================================================================

function computeHoldoutScore(
  weights: SerializedModelWeights,
  X: number[][],
  y: number[],
  taskType: SupervisedTaskType,
  numClasses: number,
  metric: OptimizationMetric
): number {
  const outs = X.map((row) => predictEncodedVector(weights, row, taskType, numClasses));
  if (taskType === 'regression') {
    const yPred = outs.map((o) => o.value);
    const n = Math.max(1, y.length);
    let ssRes = 0;
    let absErr = 0;
    let meanY = 0;
    for (let i = 0; i < y.length; i++) meanY += y[i];
    meanY /= n;
    let ssTot = 0;
    for (let i = 0; i < y.length; i++) {
      const e = y[i] - yPred[i];
      ssRes += e * e;
      absErr += Math.abs(e);
      ssTot += (y[i] - meanY) ** 2;
    }
    const mse = ssRes / n;
    const rmse = Math.sqrt(mse);
    const mae = absErr / n;
    const r2 = ssTot > 1e-12 ? 1 - ssRes / ssTot : 0;
    return toOptimizationObjective({ r2, rmse, mae, mse }, metric);
  }

  let correct = 0;
  const k = Math.max(2, numClasses);
  const mat: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
  for (let i = 0; i < y.length; i++) {
    const p = outs[i].value;
    if (p === y[i]) correct++;
    if (y[i] >= 0 && y[i] < k && p >= 0 && p < k) mat[y[i]][p]++;
  }
  const accuracy = correct / Math.max(1, y.length);
  let sumPrec = 0;
  let sumRec = 0;
  let sumF1 = 0;
  let present = 0;
  for (let c = 0; c < k; c++) {
    const tp = mat[c][c];
    let fp = 0;
    let fn = 0;
    for (let r = 0; r < k; r++) {
      if (r !== c) {
        fp += mat[r][c];
        fn += mat[c][r];
      }
    }
    if (tp + fp > 0 || tp + fn > 0) present++;
    const pr = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rc = tp + fn > 0 ? tp / (tp + fn) : 0;
    sumPrec += pr;
    sumRec += rc;
    sumF1 += pr + rc > 0 ? (2 * pr * rc) / (pr + rc) : 0;
  }
  const denom = Math.max(1, present);
  const objMetric = metric === 'roc_auc' ? 'f1' : metric;
  return toOptimizationObjective(
    {
      accuracy,
      precision: sumPrec / denom,
      recall: sumRec / denom,
      f1: sumF1 / denom,
    },
    objMetric
  );
}

export function computeGlobalExplanation(params: {
  run: AutoMLRunResult;
  XTrain: number[][];
  XTest: number[][];
  yTest: number[];
  testRows: Record<string, string>[];
  optimizationMetric?: OptimizationMetric;
}): GlobalExplanation {
  const {
    run,
    XTrain,
    XTest,
    yTest,
    testRows,
    optimizationMetric,
  } = params;
  const { winner, preprocessor, taskType } = run;
  const numClasses = preprocessor.classLabels?.length ?? 2;
  const seed = run.randomSeed ?? 42;
  const metric =
    optimizationMetric ??
    run.optimizationMetric ??
    (taskType === 'regression' ? 'r2' : 'f1');

  // 1) Permutation Importance strictly on holdout XTest (subsampled deterministically if > 160 rows)
  const evalIndices =
    XTest.length <= 160
      ? XTest.map((_, i) => i)
      : seededShuffle(
          XTest.map((_, i) => i),
          seed + 501
        ).slice(0, 160);

  const XEval = evalIndices.map((i) => XTest[i]);
  const yEval = evalIndices.map((i) => yTest[i]);
  const baseScore = computeHoldoutScore(
    winner.weights,
    XEval,
    yEval,
    taskType,
    numClasses,
    metric
  );

  const nRepeats = 5;
  const permItems: PermutationImportanceItem[] = [];

  for (let fIdx = 0; fIdx < preprocessor.specs.length; fIdx++) {
    const spec = preprocessor.specs[fIdx];
    const drops: number[] = [];

    for (let rep = 0; rep < nRepeats; rep++) {
      const shuffledOrder = seededShuffle(
        Array.from({ length: XEval.length }, (_, i) => i),
        seed + fIdx * 101 + rep * 17
      );
      const XPerm = XEval.map((row, rIdx) => {
        const donor = XEval[shuffledOrder[rIdx]];
        const copy = [...row];
        for (let off = 0; off < spec.encodedLength; off++) {
          copy[spec.encodedStartIndex + off] = donor[spec.encodedStartIndex + off];
        }
        return copy;
      });
      const permScore = computeHoldoutScore(
        winner.weights,
        XPerm,
        yEval,
        taskType,
        numClasses,
        metric
      );
      drops.push(Math.max(0, baseScore - permScore));
    }

    const meanDrop = drops.reduce((a, b) => a + b, 0) / nRepeats;
    const variance =
      drops.reduce((a, d) => a + (d - meanDrop) ** 2, 0) / nRepeats;
    permItems.push({
      feature: spec.rawName,
      importanceMean: Number(meanDrop.toFixed(5)),
      importanceStd: Number(Math.sqrt(variance).toFixed(5)),
      normalizedPct: 0,
    });
  }

  const totalPerm = permItems.reduce((a, b) => a + b.importanceMean, 0);
  permItems.forEach((item) => {
    item.normalizedPct =
      totalPerm > 1e-9 ? Number(((item.importanceMean / totalPerm) * 100).toFixed(1)) : 0;
  });
  permItems.sort((a, b) => b.importanceMean - a.importanceMean);

  // 2) Mean |SHAP| across deterministic sample of holdout instances
  const shapSampleCount = Math.min(25, XTest.length);
  const sampleIdxs = seededShuffle(
    XTest.map((_, i) => i),
    seed + 909
  ).slice(0, shapSampleCount);

  const absShapSums = new Map<string, number>();
  for (const s of preprocessor.specs) absShapSums.set(s.rawName, 0);

  let sampleLocalMethodLabel = 'SHAP';
  let sampleIsExact = true;
  const globalLimits = new Set<string>();

  for (const rIdx of sampleIdxs) {
    const local = explainLocalPrediction({
      run,
      x: XTest[rIdx],
      rawRow: testRows[rIdx] ?? {},
      backgroundXTrain: XTrain,
      rowIndex: rIdx,
    });
    sampleLocalMethodLabel = local.methodLabel;
    sampleIsExact = sampleIsExact && local.isExactShap;
    for (const lim of local.limitations) globalLimits.add(lim);
    for (const c of local.contributions) {
      absShapSums.set(c.feature, (absShapSums.get(c.feature) ?? 0) + c.absContribution);
    }
  }

  const totalMeanShap = Array.from(absShapSums.values()).reduce((a, b) => a + b, 0);
  const meanAbsShapImportances: FeatureImportanceItem[] = Array.from(
    absShapSums.entries()
  )
    .map(([feature, sumAbs]) => ({
      feature,
      importance:
        totalMeanShap > 1e-12 ? Number(((sumAbs / totalMeanShap) * 100).toFixed(1)) : 0,
    }))
    .sort((a, b) => b.importance - a.importance);

  const modelSpecificMethod = (() => {
    switch (winner.key) {
      case 'linear_regression':
      case 'ridge':
      case 'lasso':
      case 'svr':
      case 'logistic':
      case 'svm':
      case 'lda':
        return 'Standardized Linear Coefficient Magnitudes (Not SHAP)';
      case 'decision_tree':
      case 'random_forest':
      case 'gradient_boosting':
      case 'adaboost':
        return 'Split Impurity / Variance Gain Reduction (Not SHAP)';
      case 'naive_bayes':
        return 'Cross-Class Mean / Probability Separation (Not SHAP)';
      case 'knn':
      default:
        return 'Correlation Magnitude Heuristic (Instance Model, Not SHAP)';
    }
  })();

  globalLimits.add(
    `Permutation Importance (evaluated on ${XEval.length} holdout rows over ${nRepeats} seeded repeats) measures sensitivity when a feature is shuffled, which can dilute correlated features across splits.`
  );

  return {
    modelKey: winner.key,
    modelName: winner.name,
    modelSpecificMethod,
    modelSpecificImportances: winner.featureImportances,
    permutationImportances: permItems,
    permutationMetric: metric,
    meanAbsShapImportances,
    shapMethodLabel: sampleLocalMethodLabel,
    isExactShap: sampleIsExact,
    shapSampleCount,
    limitations: Array.from(globalLimits),
  };
}
