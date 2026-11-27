export const SOFTWARE_VERSION = '2.1.0-research';

export type ColumnType = 'numeric' | 'categorical' | 'id';
export type LearningMode = 'supervised' | 'unsupervised';
export type SupervisedTaskType = 'regression' | 'classification';
export type UnsupervisedTaskType = 'pca' | 'clustering' | 'association';
export type TaskType = SupervisedTaskType | UnsupervisedTaskType;

export type RegressionMetricKey = 'r2' | 'rmse' | 'mae' | 'mse';
export type ClassificationMetricKey = 'f1' | 'accuracy' | 'roc_auc' | 'precision' | 'recall';
export type ClusteringMetricKey = 'silhouette' | 'davies_bouldin' | 'inertia';
export type OptimizationMetric =
  | RegressionMetricKey
  | ClassificationMetricKey
  | ClusteringMetricKey;

export type HpoSearchMode = 'none' | 'grid' | 'random';
export type HyperparameterValue = number | string | boolean;
export type HyperparameterConfig = Record<string, HyperparameterValue>;

export interface ColumnStat {
  name: string;
  inferredType: ColumnType;
  missingCount: number;
  uniqueCount: number;
  min?: number;
  max?: number;
  mean?: number;
  median?: number;
  step?: number;
  mode?: string;
  categories?: string[];
  hasOtherBucket?: boolean;
  sampleValues: string[];
  isLikelyId: boolean;
  idReason?: string;
}

export interface DroppedColumnInfo {
  name: string;
  reason: 'sparse' | 'constant';
  detail: string;
}

export interface CleaningReport {
  originalRowCount: number;
  cleanedRowCount: number;
  sampledRowCount: number;
  wasSampled: boolean;
  originalColumnCount: number;
  cleanedColumnCount: number;
  strippedSubHeaderRows: number;
  subHeaderSampleText?: string;
  sentinelValuesConverted: number;
  sentinelColumns: string[];
  droppedColumns: DroppedColumnInfo[];
  droppedSparseCount: number;
  droppedConstantCount: number;
  cappedCategoricalColumns: string[];
}

export interface ParsedDataset {
  id: string;
  fingerprint: string;
  fileName: string;
  label: string;
  headers: string[];
  rows: Record<string, string>[];
  columnStats: ColumnStat[];
  totalRows: number;
  totalColumns: number;
  missingCells: number;
  numericCount: number;
  categoricalCount: number;
  idCount: number;
  defaultTarget: string;
  cleaningReport: CleaningReport;
}

export interface FeatureEncoderSpec {
  rawName: string;
  type: 'numeric' | 'categorical';
  // For numeric (learned strictly on training split / fold)
  median?: number;
  mean?: number;
  std?: number;
  min?: number;
  max?: number;
  step?: number;
  // For categorical (learned strictly on training split / fold)
  mode?: string;
  categories?: string[];
  hasOtherBucket?: boolean;
  encodedStartIndex: number;
  encodedLength: number;
}

export interface PreprocessorState {
  taskType: SupervisedTaskType;
  targetColumn: string;
  droppedIdColumns: string[];
  featureNames: string[];
  encodedFeatureCount: number;
  specs: FeatureEncoderSpec[];
  encodedColumnToRaw: string[];
  classLabels?: string[];
  targetMin?: number;
  targetMax?: number;
  targetMean?: number;
  trainCount: number;
  testCount: number;
  scalingMode?: 'standard' | 'minmax';
  stratifiedSplit?: boolean;
  testRatio?: number;
  randomSeed?: number;
}

export interface UnsupervisedPreprocessorState {
  droppedIdColumns: string[];
  featureNames: string[];
  encodedFeatureCount: number;
  specs: FeatureEncoderSpec[];
  encodedColumnToRaw: string[];
  rowCount: number;
  isTransactional: boolean;
  transactionItemsCatalog: string[];
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number; // 0..100 percentage
}

export interface PermutationImportanceItem {
  feature: string;
  importanceMean: number;
  importanceStd: number;
  normalizedPct: number;
}

export interface LocalContributionItem {
  feature: string;
  rawValue: string | number;
  shapValue: number;
  absContribution: number;
}

export interface LocalExplanation {
  rowIndex: number;
  baseValue: number;
  predictedValue: number;
  targetClassLabel?: string;
  method: 'linear_shap' | 'tree_shap' | 'kernel_shap' | 'perturbation';
  methodLabel: string;
  isExactShap: boolean;
  additivityError: number;
  contributions: LocalContributionItem[];
  limitations: string[];
}

export interface GlobalExplanation {
  modelKey: SupervisedModelKey;
  modelName: string;
  modelSpecificMethod: string;
  modelSpecificImportances: FeatureImportanceItem[];
  permutationImportances: PermutationImportanceItem[];
  permutationMetric: string;
  meanAbsShapImportances: FeatureImportanceItem[];
  shapMethodLabel: string;
  isExactShap: boolean;
  shapSampleCount: number;
  limitations: string[];
}

export interface RegressionPoint {
  actual: number;
  predicted: number;
  rowIndex: number;
}

export interface RocCurvePoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface ConfusionMatrixData {
  labels: string[];
  matrix: number[][]; // [actualIdx][predIdx]
}

export type ExistingSupervisedModelKey =
  | 'ridge'
  | 'logistic'
  | 'decision_tree'
  | 'random_forest'
  | 'gradient_boosting';

export type ExpandedSupervisedModelKey =
  | 'linear_regression'
  | 'lasso'
  | 'svr'
  | 'knn'
  | 'svm'
  | 'naive_bayes'
  | 'lda'
  | 'adaboost';

export type SupervisedModelKey =
  | ExistingSupervisedModelKey
  | ExpandedSupervisedModelKey;

export type UnsupervisedModelKey =
  | 'pca'
  | 'kmeans'
  | 'hierarchical'
  | 'gmm'
  | 'apriori';

export type ModelAlgorithmKey = SupervisedModelKey | UnsupervisedModelKey;

export interface SerializedTreeNode {
  isLeaf: boolean;
  value?: number; // regression prediction or binary log-odds / class prob
  probs?: number[]; // multiclass probabilities
  sampleCount?: number; // node sample count for exact TreeSHAP
  featureIndex?: number;
  threshold?: number;
  left?: SerializedTreeNode;
  right?: SerializedTreeNode;
}

export type SerializedModelWeights =
  | {
      kind: 'linear';
      weights: number[]; // for regression or binary logistic / SVM
      bias: number;
      multiWeights?: number[][]; // [classIdx][featIdx] for multiclass
      multiBias?: number[];
      isSigmoidProbability?: boolean;
    }
  | {
      kind: 'tree';
      tree: SerializedTreeNode;
    }
  | {
      kind: 'forest';
      trees: SerializedTreeNode[];
    }
  | {
      kind: 'gbdt';
      learningRate: number;
      baseScore: number;
      trees?: SerializedTreeNode[]; // regression or binary classification
      multiBaseScores?: number[];
      multiTrees?: SerializedTreeNode[][]; // [round][class]
    }
  | {
      kind: 'knn';
      k: number;
      XTrain: number[][];
      yTrain: number[];
    }
  | {
      kind: 'naive_bayes';
      variant: 'gaussian' | 'multinomial';
      priors: number[];
      means?: number[][]; // [class][feat]
      variances?: number[][]; // [class][feat]
      logProbs?: number[][]; // [class][feat] for multinomial
    }
  | {
      kind: 'adaboost';
      numClasses: number;
      stumps: SerializedTreeNode[];
      alphas: number[];
    };

export interface ModelMetrics {
  // Regression
  r2?: number;
  rmse?: number;
  mae?: number;
  mse?: number;
  // Classification
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  rocAuc?: number;
}

export interface CrossValidationSummary {
  folds: number;
  stratified: boolean;
  foldMetrics: ModelMetrics[];
  meanMetrics: ModelMetrics;
  stdMetrics: ModelMetrics;
}

export interface HpoTrialResult {
  trialIndex: number;
  params: HyperparameterConfig;
  cvScore: number;
  cvStd: number;
  durationMs: number;
  isDefault: boolean;
}

export interface BenchmarkCandidateResult {
  key: SupervisedModelKey;
  name: string;
  sklearnName: string;
  family: string;
  rank: number;
  isWinner: boolean;
  isTuned: boolean;
  defaultParams: HyperparameterConfig;
  bestParams: HyperparameterConfig;
  defaultCvScore: number;
  tunedCvScore: number;
  selectionMetric: OptimizationMetric;
  cvSummary: CrossValidationSummary;
  hpoTrials?: HpoTrialResult[];
  trainingTimeMs: number;
}

export interface BenchmarkConfig {
  cvFolds: number;
  stratified: boolean;
  testRatio: number;
  randomSeed: number;
  optimizationMetric: OptimizationMetric;
  hpoMode: HpoSearchMode;
  hpoMaxTrials: number;
  innerCvFolds: number;
  candidateKeys?: SupervisedModelKey[];
}

export interface BenchmarkReport {
  config: BenchmarkConfig;
  candidates: BenchmarkCandidateResult[];
  winnerKey: SupervisedModelKey;
  heuristicBaselineKey: SupervisedModelKey;
  heuristicMatchesWinner: boolean;
  selectionExplanation: string;
  totalBenchmarkTimeMs: number;
}

export interface TrainedModelResult {
  key: SupervisedModelKey;
  name: string;
  sklearnName: string;
  family: string;
  algorithmVersion?: string;
  hyperparameters?: HyperparameterConfig;
  defaultHyperparameters?: HyperparameterConfig;
  isTuned?: boolean;
  trainingTimeMs: number;
  predictionTimeMs?: number;
  primaryScore: number; // R2 for regression, Accuracy or chosen metric
  metrics: ModelMetrics;
  cvSummary?: CrossValidationSummary;
  featureImportances: FeatureImportanceItem[];
  regressionPoints?: RegressionPoint[];
  confusionMatrix?: ConfusionMatrixData;
  rocCurve?: RocCurvePoint[];
  weights: SerializedModelWeights;
  isWinner: boolean;
}

export interface PCAComponentInfo {
  component: string; // e.g., "PC1"
  eigenvalue: number;
  explainedVarianceRatio: number; // 0..1
  cumulativeVarianceRatio: number; // 0..1
  topLoadings: { feature: string; loading: number }[];
}

export interface ProjectionPoint {
  x: number;
  y: number;
  rowIndex: number;
  cluster?: number;
  probability?: number;
  label?: string;
}

export interface ClusterProfile {
  clusterId: number;
  label: string;
  count: number;
  percentage: number;
  centroid: number[];
  topFeatures: { feature: string; meanLabel: string; zScore: number }[];
}

export interface KDiagnosticPoint {
  k: number;
  silhouette: number;
  daviesBouldin?: number;
  inertia?: number;
  bic?: number;
}

export interface HierarchicalMergeStep {
  step: number;
  size: number;
  distance: number;
}

export interface FrequentItemset {
  items: string[];
  support: number; // 0..1
  count: number;
}

export interface AssociationRule {
  antecedents: string[];
  consequents: string[];
  support: number; // 0..1
  confidence: number; // 0..1
  lift: number;
  conviction: number;
}

export interface UnsupervisedModelResult {
  key: UnsupervisedModelKey;
  name: string;
  sklearnName: string;
  family: string;
  unsupervisedTask: UnsupervisedTaskType;
  trainingTimeMs: number;
  assumptions?: string[];
  limitations?: string[];
  // PCA
  pcaComponents?: PCAComponentInfo[];
  pcaVectors?: number[][]; // [componentIdx][featIdx]
  pcaMeans?: number[];
  totalVarianceExplained2D?: number;
  // Clustering (KMeans, Hierarchical, GMM)
  numClusters?: number;
  silhouetteScore?: number;
  daviesBouldinIndex?: number;
  inertia?: number;
  bic?: number;
  aic?: number;
  logLikelihood?: number;
  nInitUsed?: number;
  clusterProfiles?: ClusterProfile[];
  kDiagnostics?: KDiagnosticPoint[];
  mergeHistory?: HierarchicalMergeStep[];
  gmmWeights?: number[];
  gmmVariances?: number[][];
  // Shared 2D projection points (for PCA & Clustering)
  projectionPoints?: ProjectionPoint[];
  projectionAxisLabels?: [string, string];
  // Apriori
  totalTransactions?: number;
  uniqueItemsCount?: number;
  avgBasketSize?: number;
  minSupportUsed?: number;
  maxItemsetLengthUsed?: number;
  truncatedCatalog?: boolean;
  frequentItemsets?: FrequentItemset[];
  associationRules?: AssociationRule[];
}

export interface ModelSelectionInfo {
  learningMode: LearningMode;
  taskType: TaskType;
  selectedModelKey: ModelAlgorithmKey;
  autoRecommendedModelKey: ModelAlgorithmKey;
  selectionStrategy?: 'cv_benchmark' | 'heuristic_baseline' | 'manual';
  isManualOverride: boolean;
  reason: string;
  signals: string[];
}

export interface AutoMLRunResult {
  runId: string;
  learningMode: 'supervised';
  datasetName: string;
  fileName: string;
  datasetFingerprint?: string;
  taskType: SupervisedTaskType;
  targetColumn: string;
  preprocessor: PreprocessorState;
  models: TrainedModelResult[];
  winner: TrainedModelResult;
  selection: ModelSelectionInfo;
  benchmark?: BenchmarkReport;
  globalExplanation?: GlobalExplanation;
  optimizationMetric?: OptimizationMetric;
  randomSeed?: number;
  totalDurationMs: number;
  createdAt: string;
}

export interface UnsupervisedRunResult {
  runId: string;
  learningMode: 'unsupervised';
  datasetName: string;
  fileName: string;
  datasetFingerprint?: string;
  taskType: UnsupervisedTaskType;
  preprocessor: UnsupervisedPreprocessorState;
  model: UnsupervisedModelResult;
  selection: ModelSelectionInfo;
  randomSeed?: number;
  totalDurationMs: number;
  createdAt: string;
}

export type AnyRunResult = AutoMLRunResult | UnsupervisedRunResult;

export interface PredictionOutput {
  taskType: SupervisedTaskType;
  rawPrediction: string | number;
  formattedPrediction: string;
  confidence?: number;
  classProbabilities?: { label: string; probability: number }[];
}

export interface UnsupervisedPredictionOutput {
  modelKey: UnsupervisedModelKey;
  // PCA
  projectedCoords?: { component: string; value: number }[];
  // Clustering
  assignedCluster?: number;
  assignedClusterLabel?: string;
  clusterProbabilities?: { clusterId: number; label: string; probability: number }[];
  centroidDistances?: { clusterId: number; label: string; distance: number }[];
}

export interface ExperimentRecord {
  experimentId: string;
  datasetFingerprint: string;
  datasetName: string;
  fileName: string;
  datasetDimensions: {
    rows: number;
    columns: number;
    featureCount: number;
    encodedFeatures: number;
  };
  targetColumn: string;
  learningMode: LearningMode;
  taskType: TaskType;
  selectedAlgorithm: ModelAlgorithmKey;
  algorithmName: string;
  algorithmVersion: string;
  selectionStrategy: 'cv_benchmark' | 'heuristic_baseline' | 'manual';
  optimizationMetric?: OptimizationMetric;
  hyperparameters: HyperparameterConfig;
  isTuned: boolean;
  hpoConfig?: {
    mode: HpoSearchMode;
    maxTrials: number;
    innerCvFolds: number;
  };
  preprocessingConfig: {
    missingNumericStrategy: 'median';
    missingCategoricalStrategy: 'mode';
    scaling: string;
    encoding: string;
    maxCategories: number;
    droppedIdColumns: string[];
  };
  splitConfig: {
    testRatio: number;
    stratified: boolean;
    trainCount: number;
    testCount: number;
  };
  cvConfig?: {
    folds: number;
    stratified: boolean;
  };
  randomSeed: number;
  validationMetrics?: ModelMetrics;
  testMetrics?: ModelMetrics;
  unsupervisedMetrics?: {
    silhouetteScore?: number;
    daviesBouldinIndex?: number;
    inertia?: number;
    bic?: number;
    totalVarianceExplained2D?: number;
    rulesCount?: number;
  };
  trainingDurationMs: number;
  predictionDurationMs?: number;
  timestamp: string;
  softwareVersion: string;
  selectionReason: string;
  sampleKey?: string | null;
}

export interface StudyBenchmarkRow {
  datasetName: string;
  taskType: SupervisedTaskType;
  rows: number;
  features: number;
  strategy: 'heuristic_baseline' | 'cv_automl' | 'manual_model';
  algorithmKey: SupervisedModelKey;
  algorithmName: string;
  optimizationMetric: OptimizationMetric;
  validationScore: number | null;
  testPrimaryScore: number;
  testMetrics: ModelMetrics;
  trainingTimeMs: number;
  predictionTimeMs: number;
  estimatedMemoryKb: number;
  isTuned: boolean;
  seed: number;
}
