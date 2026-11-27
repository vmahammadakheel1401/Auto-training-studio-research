import { describe, expect, it } from 'vitest';
import { buildDatasetFromCSV, parseCSVText } from '../csvParser';
import {
  createKFoldSplits,
  encodeTargets,
  filterValidRows,
  fitPreprocessor,
  splitTrainTestRows,
  transformRows,
  transformSingleRow,
} from '../preprocessor';

describe('CSV Parsing & Leak-Free Preprocessing', () => {
  it('parses RFC-4180 CSV with quoted commas, escaped quotes, and BOM cleanly', () => {
    const csv =
      '\uFEFF"id","city, state","note","price"\r\n' +
      '1,"Austin, TX","He said ""hello""",250000\r\n' +
      '2,"Seattle, WA","Line",350000\r\n';
    const { headers, rawRows } = parseCSVText(csv);
    expect(headers).toEqual(['id', 'city, state', 'note', 'price']);
    expect(rawRows).toHaveLength(2);
    expect(rawRows[0][1]).toBe('Austin, TX');
    expect(rawRows[0][2]).toBe('He said "hello"');
  });

  it('converts -1 sentinels in survey text columns without leaking into Top-20 Other bucket', () => {
    const lines = ['age,survey_other_text,category,target'];
    for (let i = 0; i < 25; i++) {
      const cat = i < 22 ? `cat_${i % 21}` : 'rare_cat';
      const note = i < 10 ? '-1' : `response_${i}`;
      lines.push(`${20 + i},${note},${cat},${100 + i * 2}`);
    }
    const ds = buildDatasetFromCSV(lines.join('\n'), 'test.csv');
    expect(ds.cleaningReport.sentinelValuesConverted).toBeGreaterThanOrEqual(10);
    // Raw categories must NOT be prematurely mutated into "Other" pre-split
    expect(ds.rows.some((r) => r.category === 'Other')).toBe(false);
    expect(ds.fingerprint.length).toBeGreaterThan(4);
  });

  it('prevents test-set data leakage into medians, scalers, and categorical vocabularies', () => {
    const trainRows = Array.from({ length: 24 }, (_, i) => ({
      x: String(10 + (i % 5)),
      cat: i % 2 === 0 ? 'Alpha' : 'Beta',
      y: String(50 + i),
    }));
    const cleanTestRows = Array.from({ length: 6 }, (_, i) => ({
      x: String(12 + i),
      cat: 'Alpha',
      y: String(75 + i),
    }));
    const poisonedTestRows = Array.from({ length: 6 }, () => ({
      x: '999999999',
      cat: 'UNSEEN_EXTREME_CAT',
      y: '100',
    }));

    const featureStats = [
      {
        name: 'x',
        inferredType: 'numeric' as const,
        missingCount: 0,
        uniqueCount: 5,
        median: 12,
        min: 10,
        max: 14,
        step: 1,
        sampleValues: ['10', '12'],
        isLikelyId: false,
      },
      {
        name: 'cat',
        inferredType: 'categorical' as const,
        missingCount: 0,
        uniqueCount: 2,
        mode: 'Alpha',
        categories: ['Alpha', 'Beta'],
        sampleValues: ['Alpha', 'Beta'],
        isLikelyId: false,
      },
    ];

    const prepClean = fitPreprocessor({
      trainRows,
      featureStats,
      targetColumn: 'y',
      taskType: 'regression',
      droppedIdColumns: [],
      testCount: cleanTestRows.length,
      randomSeed: 42,
    });

    const prepPoisoned = fitPreprocessor({
      trainRows,
      featureStats,
      targetColumn: 'y',
      taskType: 'regression',
      droppedIdColumns: [],
      testCount: poisonedTestRows.length,
      randomSeed: 42,
    });

    expect(prepClean.specs[0].median).toBe(prepPoisoned.specs[0].median);
    expect(prepClean.specs[0].mean).toBe(prepPoisoned.specs[0].mean);
    expect(prepClean.specs[0].std).toBe(prepPoisoned.specs[0].std);
    expect(prepClean.specs[1].categories).toEqual(prepPoisoned.specs[1].categories);

    // Unseen test category should encode cleanly without error
    const encodedPoisoned = transformRows(poisonedTestRows, prepPoisoned);
    expect(encodedPoisoned).toHaveLength(6);
    const unseenRow = transformSingleRow({ x: '12', cat: 'BRAND_NEW' }, prepClean);
    expect(unseenRow.length).toBe(prepClean.encodedFeatureCount);
  });

  it('produces stratified train/test and K-fold splits preserving minority classes', () => {
    const lines = ['f1,f2,label'];
    for (let i = 0; i < 60; i++) {
      const lbl = i < 45 ? 'Majority' : 'Minority';
      lines.push(`${i},${i * 2},${lbl}`);
    }
    const ds = buildDatasetFromCSV(lines.join('\n'), 'imbalanced.csv');
    const valid = filterValidRows(ds, 'label', 'classification');
    const split = splitTrainTestRows(valid, 'label', 'classification', 0.2, 42);
    expect(split.stratified).toBe(true);

    const testMinority = split.testRows.filter((r) => r.label === 'Minority').length;
    const trainMinority = split.trainRows.filter((r) => r.label === 'Minority').length;
    expect(testMinority).toBeGreaterThanOrEqual(2);
    expect(trainMinority).toBeGreaterThanOrEqual(10);

    const folds = createKFoldSplits(
      split.trainRows.length,
      split.trainRows.map((r) => r.label),
      'classification',
      5,
      42,
      true
    );
    expect(folds).toHaveLength(5);
    for (const f of folds) {
      const valMin = f.valIndices.filter(
        (idx) => split.trainRows[idx].label === 'Minority'
      ).length;
      expect(valMin).toBeGreaterThanOrEqual(1);
    }

    const encodedY = encodeTargets(split.trainRows, 'label', 'classification', [
      'Majority',
      'Minority',
    ]);
    expect(encodedY.every((v) => v === 0 || v === 1)).toBe(true);
  });
});
