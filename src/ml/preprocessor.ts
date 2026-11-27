import { isMissingValue } from './csvParser';
import { medianOf, seededShuffle } from './math/linalg';
import {
  ColumnStat,
  FeatureEncoderSpec,
  ParsedDataset,
  PreprocessorState,
  SupervisedTaskType,
} from './types';

export interface SplitPreparedData {
  preprocessor: PreprocessorState;
  XTrain: number[][];
  yTrain: number[];
  XTest: number[][];
  yTest: number[];
  trainRows: Record<string, string>[];
  testRows: Record<string, string>[];
}

export interface FoldSplit {
  foldIndex: number;
  trainIndices: number[];
  valIndices: number[];
}

export function parseNumericClean(val: string | undefined): number | null {
  if (isMissingValue(val)) return null;
  const cleaned = val!.trim().replace(/[$,%]/g, '');
  if (cleaned === '') return null;
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
}

export function filterValidRows(
  dataset: ParsedDataset,
  targetColumn: string,
  taskType: SupervisedTaskType
): Record<string, string>[] {
  const validRows = dataset.rows.filter((row) => {
    const tVal = row[targetColumn];
    if (isMissingValue(tVal)) return false;
    if (taskType === 'regression') {
      return parseNumericClean(tVal) !== null;
    }
    return true;
  });

  if (validRows.length < 10) {
    throw new Error(
      `Need at least 10 valid rows with non-missing "${targetColumn}" values to train.`
    );
  }

  return validRows;
}

/**
 * Deterministic train/test split (stratified by class label for classification).
 */
export function splitTrainTestRows(
  validRows: Record<string, string>[],
  targetColumn: string,
  taskType: SupervisedTaskType,
  testRatio = 0.2,
  seed = 42
): {
  trainRows: Record<string, string>[];
  testRows: Record<string, string>[];
  stratified: boolean;
} {
  const clampedRatio = Math.min(0.45, Math.max(0.1, testRatio));
  const indices = validRows.map((_, i) => i);
  let trainIndices: number[] = [];
  let testIndices: number[] = [];

  if (taskType === 'classification') {
    const rawTargets = validRows.map((r) => r[targetColumn].trim());
    const uniqueLabels = Array.from(new Set(rawTargets)).sort((a, b) =>
      a.localeCompare(b, undefined, { numeric: true })
    );
    if (uniqueLabels.length < 2) {
      throw new Error(`Target "${targetColumn}" must have at least 2 distinct classes.`);
    }

    const byClass = new Map<string, number[]>();
    for (const label of uniqueLabels) byClass.set(label, []);
    indices.forEach((idx) => {
      byClass.get(rawTargets[idx])!.push(idx);
    });

    for (let cIdx = 0; cIdx < uniqueLabels.length; cIdx++) {
      const label = uniqueLabels[cIdx];
      const clsIndices = seededShuffle(byClass.get(label)!, seed + (cIdx + 1) * 131);
      const clsTestCount =
        clsIndices.length >= 2
          ? Math.max(1, Math.min(clsIndices.length - 1, Math.round(clsIndices.length * clampedRatio)))
          : 0;
      const splitPoint = clsIndices.length - clsTestCount;
      trainIndices.push(...clsIndices.slice(0, splitPoint));
      testIndices.push(...clsIndices.slice(splitPoint));
    }

    if (testIndices.length === 0) {
      const splitPoint = Math.max(2, Math.floor(indices.length * (1 - clampedRatio)));
      const allShuffled = seededShuffle(indices, seed);
      trainIndices = allShuffled.slice(0, splitPoint);
      testIndices = allShuffled.slice(splitPoint);
    } else {
      trainIndices = seededShuffle(trainIndices, seed + 101);
      testIndices = seededShuffle(testIndices, seed + 202);
    }

    return {
      trainRows: trainIndices.map((i) => validRows[i]),
      testRows: testIndices.map((i) => validRows[i]),
      stratified: true,
    };
  }

  const shuffled = seededShuffle(indices, seed);
  const splitPoint = Math.max(2, Math.min(indices.length - 2, Math.round(shuffled.length * (1 - clampedRatio))));
  trainIndices = shuffled.slice(0, splitPoint);
  testIndices = shuffled.slice(splitPoint);

  return {
    trainRows: trainIndices.map((i) => validRows[i]),
    testRows: testIndices.map((i) => validRows[i]),
    stratified: false,
  };
}

/**
 * Create K-fold (stratified for classification) cross-validation splits strictly over training rows.
 */
export function createKFoldSplits(
  rowCount: number,
  rawTargets: string[],
  taskType: SupervisedTaskType,
  requestedFolds: number,
  seed = 42,
  stratified = true
): FoldSplit[] {
  const k = Math.max(2, Math.min(requestedFolds, rowCount));
  const folds: number[][] = Array.from({ length: k }, () => []);

  if (taskType === 'classification' && stratified) {
    const uniqueLabels = Array.from(new Set(rawTargets)).sort((a, b) =>
      a.localeCompare(b, undefined, { numeric: true })
    );
    const byClass = new Map<string, number[]>();
    for (const label of uniqueLabels) byClass.set(label, []);
    for (let i = 0; i < rowCount; i++) {
      byClass.get(rawTargets[i])?.push(i);
    }

    let offset = 0;
    for (let cIdx = 0; cIdx < uniqueLabels.length; cIdx++) {
      const clsIndices = seededShuffle(byClass.get(uniqueLabels[cIdx])!, seed + (cIdx + 1) * 97);
      for (let i = 0; i < clsIndices.length; i++) {
        folds[(offset + i) % k].push(clsIndices[i]);
      }
      offset = (offset + clsIndices.length) % k;
    }
  } else {
    const shuffled = seededShuffle(
      Array.from({ length: rowCount }, (_, i) => i),
      seed
    );
    for (let i = 0; i < shuffled.length; i++) {
      folds[i % k].push(shuffled[i]);
    }
  }

  const allIndices = Array.from({ length: rowCount }, (_, i) => i);
  const result: FoldSplit[] = [];
  for (let f = 0; f < k; f++) {
    const valSet = new Set(folds[f]);
    const valIndices = folds[f];
    const trainIndices = allIndices.filter((idx) => !valSet.has(idx));
    if (trainIndices.length === 0 || valIndices.length === 0) continue;
    result.push({
      foldIndex: f,
      trainIndices,
      valIndices,
    });
  }

  return result;
}

/**
 * Fit preprocessing encoder strictly on `trainRows` — zero information leaks from validation/test splits.
 */
export function fitPreprocessor(params: {
  trainRows: Record<string, string>[];
  featureStats: ColumnStat[];
  targetColumn: string;
  taskType: SupervisedTaskType;
  droppedIdColumns: string[];
  scalingMode?: 'standard' | 'minmax';
  testCount?: number;
  stratifiedSplit?: boolean;
  testRatio?: number;
  randomSeed?: number;
}): PreprocessorState {
  const {
    trainRows,
    featureStats,
    targetColumn,
    taskType,
    droppedIdColumns,
    scalingMode = 'standard',
    testCount = 0,
    stratifiedSplit,
    testRatio,
    randomSeed,
  } = params;

  if (featureStats.length === 0) {
    throw new Error('No input feature columns remain after excluding target and ID columns.');
  }

  const specs: FeatureEncoderSpec[] = [];
  const encodedColumnToRaw: string[] = [];
  let encodedOffset = 0;

  for (const stat of featureStats) {
    if (stat.inferredType === 'numeric') {
      const nums: number[] = [];
      for (const r of trainRows) {
        const parsed = parseNumericClean(r[stat.name]);
        if (parsed !== null) nums.push(parsed);
      }
      const median = nums.length > 0 ? medianOf(nums) : 0;
      const imputed = trainRows.map((r) => parseNumericClean(r[stat.name]) ?? median);

      let min = imputed[0] ?? 0;
      let max = imputed[0] ?? 0;
      let sum = 0;
      for (let i = 0; i < imputed.length; i++) {
        const v = imputed[i];
        sum += v;
        if (v < min) min = v;
        if (v > max) max = v;
      }
      const mean = sum / Math.max(1, imputed.length);
      let sqSum = 0;
      for (let i = 0; i < imputed.length; i++) {
        sqSum += (imputed[i] - mean) ** 2;
      }
      const variance = sqSum / Math.max(1, imputed.length);
      const std = Math.sqrt(variance) > 1e-8 ? Math.sqrt(variance) : 1;

      specs.push({
        rawName: stat.name,
        type: 'numeric',
        median,
        mean,
        std,
        min,
        max,
        step: stat.step ?? 1,
        encodedStartIndex: encodedOffset,
        encodedLength: 1,
      });
      encodedColumnToRaw.push(stat.name);
      encodedOffset += 1;
    } else {
      // Learn categorical vocabulary & Top-20 + "Other" strictly from trainRows
      const freq = new Map<string, number>();
      for (const r of trainRows) {
        const raw = r[stat.name];
        if (!isMissingValue(raw)) {
          const val = raw.trim();
          freq.set(val, (freq.get(val) ?? 0) + 1);
        }
      }
      const sortedCats = Array.from(freq.entries())
        .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
        .map(([k]) => k);

      const mode = sortedCats[0] ?? 'Unknown';
      const hasOverflow = sortedCats.length > 20;
      const top20 = sortedCats.slice(0, 20);
      const keptCategories =
        top20.length === 0 ? [mode] : hasOverflow ? [...top20, 'Other'] : top20;
      const encLen = Math.max(1, keptCategories.length);

      specs.push({
        rawName: stat.name,
        type: 'categorical',
        mode,
        categories: keptCategories,
        hasOtherBucket: hasOverflow,
        encodedStartIndex: encodedOffset,
        encodedLength: encLen,
      });
      for (let k = 0; k < encLen; k++) {
        encodedColumnToRaw.push(stat.name);
      }
      encodedOffset += encLen;
    }
  }

  let classLabels: string[] | undefined;
  let targetMin: number | undefined;
  let targetMax: number | undefined;
  let targetMean: number | undefined;

  if (taskType === 'classification') {
    const trainTargets = trainRows.map((r) => r[targetColumn].trim());
    classLabels = Array.from(new Set(trainTargets)).sort((a, b) =>
      a.localeCompare(b, undefined, { numeric: true })
    );
    if (classLabels.length < 2) {
      throw new Error(
        `Training split for "${targetColumn}" contains fewer than 2 distinct classes.`
      );
    }
  } else {
    const yTrainVals = trainRows.map((r) => parseNumericClean(r[targetColumn]) ?? 0);
    targetMin = Math.min(...yTrainVals);
    targetMax = Math.max(...yTrainVals);
    targetMean = yTrainVals.reduce((a, b) => a + b, 0) / Math.max(1, yTrainVals.length);
  }

  return {
    taskType,
    targetColumn,
    droppedIdColumns,
    featureNames: featureStats.map((s) => s.name),
    encodedFeatureCount: encodedOffset,
    specs,
    encodedColumnToRaw,
    classLabels,
    targetMin,
    targetMax,
    targetMean,
    trainCount: trainRows.length,
    testCount,
    scalingMode,
    stratifiedSplit,
    testRatio,
    randomSeed,
  };
}

export function encodeTargets(
  rows: Record<string, string>[],
  targetColumn: string,
  taskType: SupervisedTaskType,
  classLabels?: string[]
): number[] {
  if (taskType === 'regression') {
    return rows.map((r) => parseNumericClean(r[targetColumn]) ?? 0);
  }
  const labels = classLabels ?? [];
  return rows.map((r) => {
    const raw = r[targetColumn].trim();
    const idx = labels.indexOf(raw);
    return idx >= 0 ? idx : 0;
  });
}

export function transformSingleRow(
  row: Record<string, string | number>,
  preprocessor: PreprocessorState
): number[] {
  const vec = new Array<number>(preprocessor.encodedFeatureCount).fill(0);
  const scaling = preprocessor.scalingMode ?? 'standard';

  for (const spec of preprocessor.specs) {
    const rawVal = row[spec.rawName];

    if (spec.type === 'numeric') {
      let num: number | null = null;
      if (typeof rawVal === 'number') {
        num = Number.isFinite(rawVal) ? rawVal : null;
      } else {
        num = parseNumericClean(rawVal);
      }
      const imputed = num ?? spec.median ?? 0;

      if (scaling === 'minmax') {
        const min = spec.min ?? 0;
        const max = spec.max ?? min + 1;
        const span = max - min > 1e-8 ? max - min : 1;
        // Clamp to [0, 1] for non-negativity safety (e.g., MultinomialNB)
        vec[spec.encodedStartIndex] = Math.max(0, Math.min(1, (imputed - min) / span));
      } else {
        const mean = spec.mean ?? 0;
        const std = spec.std ?? 1;
        vec[spec.encodedStartIndex] = (imputed - mean) / std;
      }
    } else {
      const strVal =
        rawVal === undefined || rawVal === null || isMissingValue(String(rawVal))
          ? spec.mode ?? ''
          : String(rawVal).trim();
      const cats = spec.categories ?? [];
      let idx = cats.indexOf(strVal);
      if (idx < 0 && spec.hasOtherBucket) {
        idx = cats.indexOf('Other');
      }
      if (idx >= 0) {
        vec[spec.encodedStartIndex + idx] = 1;
      }
      // Note: unseen category with no "Other" bucket cleanly encodes to an all-zero one-hot vector
    }
  }

  return vec;
}

export function transformRows(
  rows: Record<string, string | number>[],
  preprocessor: PreprocessorState
): number[][] {
  return rows.map((r) => transformSingleRow(r, preprocessor));
}

export function prepareTrainingData(
  dataset: ParsedDataset,
  targetColumn: string,
  taskType: SupervisedTaskType,
  droppedIdColumns: string[],
  options?: {
    testRatio?: number;
    seed?: number;
    scalingMode?: 'standard' | 'minmax';
  }
): SplitPreparedData {
  const testRatio = options?.testRatio ?? 0.2;
  const seed = options?.seed ?? 42;
  const scalingMode = options?.scalingMode ?? 'standard';

  const validRows = filterValidRows(dataset, targetColumn, taskType);
  const droppedSet = new Set([...droppedIdColumns, targetColumn]);
  const featureStats = dataset.columnStats.filter((c) => !droppedSet.has(c.name));

  const { trainRows, testRows, stratified } = splitTrainTestRows(
    validRows,
    targetColumn,
    taskType,
    testRatio,
    seed
  );

  const preprocessor = fitPreprocessor({
    trainRows,
    featureStats,
    targetColumn,
    taskType,
    droppedIdColumns,
    scalingMode,
    testCount: testRows.length,
    stratifiedSplit: stratified,
    testRatio,
    randomSeed: seed,
  });

  const XTrain = transformRows(trainRows, preprocessor);
  const XTest = transformRows(testRows, preprocessor);
  const yTrain = encodeTargets(trainRows, targetColumn, taskType, preprocessor.classLabels);
  const yTest = encodeTargets(testRows, targetColumn, taskType, preprocessor.classLabels);

  return {
    preprocessor,
    XTrain,
    yTrain,
    XTest,
    yTest,
    trainRows,
    testRows,
  };
}
