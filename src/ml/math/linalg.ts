/**
 * Shared deterministic PRNG, statistics, and numerically stable linear algebra utilities.
 */

export function yieldToBrowser(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Mulberry32 deterministic 32-bit PRNG (substantially better statistical quality than LCG).
 */
export function createRng(seed: number): () => number {
  let state = (seed >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function seededShuffle<T>(arr: readonly T[], seed: number): T[] {
  const copy = [...arr];
  const rng = createRng(seed);
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = copy[i];
    copy[i] = copy[j];
    copy[j] = tmp;
  }
  return copy;
}

export function sigmoid(z: number): number {
  if (z > 30) return 1 - 1e-13;
  if (z < -30) return 1e-13;
  return 1 / (1 + Math.exp(-z));
}

export function softmax(logits: number[]): number[] {
  if (logits.length === 0) return [];
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(Math.max(-50, Math.min(50, v - maxL))));
  const sum = exps.reduce((a, b) => a + b, 0);
  return sum > 1e-15 ? exps.map((e) => e / sum) : logits.map(() => 1 / logits.length);
}

export function medianOf(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1] + sorted[mid]) / 2
    : sorted[mid];
}

export function meanOf(values: readonly number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  return sum / values.length;
}

export function stdOf(values: readonly number[], ddof = 0): number {
  if (values.length <= ddof) return 0;
  const m = meanOf(values);
  let ss = 0;
  for (let i = 0; i < values.length; i++) {
    const d = values[i] - m;
    ss += d * d;
  }
  return Math.sqrt(ss / Math.max(1, values.length - ddof));
}

export function sqDist(a: readonly number[], b: readonly number[]): number {
  let s = 0;
  for (let j = 0; j < a.length; j++) {
    const d = a[j] - b[j];
    s += d * d;
  }
  return s;
}

export function euclideanDist(a: readonly number[], b: readonly number[]): number {
  return Math.sqrt(sqDist(a, b));
}

/**
 * Numerically stable Gaussian elimination with partial pivoting and safe ridge fallback
 * when encountering rank-deficient / collinear systems.
 */
export function solveLinearSystem(
  A: number[][],
  b: number[],
  fallbackRidge = 1e-6
): number[] {
  const n = b.length;
  if (n === 0) return [];
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const absV = Math.abs(M[r][col]);
      if (absV > maxVal) {
        maxVal = absV;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    let pivot = M[col][col];
    if (Math.abs(pivot) < 1e-11) {
      // If matrix is singular/nearly collinear, retry with small Tikhonov diagonal stabilization
      if (fallbackRidge > 0 && fallbackRidge < 1e-1) {
        const regA = A.map((row, rIdx) =>
          row.map((val, cIdx) => (rIdx === cIdx ? val + fallbackRidge : val))
        );
        return solveLinearSystem(regA, b, fallbackRidge * 10);
      }
      pivot = pivot >= 0 ? 1e-9 : -1e-9;
    }

    for (let j = col; j <= n; j++) {
      M[col][j] /= pivot;
    }

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (Math.abs(factor) < 1e-15) continue;
      for (let j = col; j <= n; j++) {
        M[r][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => (Number.isFinite(row[n]) ? row[n] : 0));
}

/**
 * Compute eigenvalues & unit eigenvectors of a symmetric matrix via Jacobi rotations
 * with deterministic sign convention (largest-magnitude entry positive).
 */
export function jacobiEigenSymmetric(A: number[][]): {
  eigenvalues: number[];
  eigenvectors: number[][];
} {
  const p = A.length;
  if (p === 0) return { eigenvalues: [], eigenvectors: [] };
  if (p === 1) {
    return {
      eigenvalues: [Math.max(0, A[0][0])],
      eigenvectors: [[1]],
    };
  }

  const M = A.map((row) => [...row]);
  const V: number[][] = Array.from({ length: p }, (_, i) =>
    Array.from({ length: p }, (__, j) => (i === j ? 1 : 0))
  );

  const maxSweeps = Math.min(120, Math.max(40, p * 5));
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    let pIdx = 0;
    let qIdx = 1;

    for (let i = 0; i < p; i++) {
      for (let j = i + 1; j < p; j++) {
        const val = Math.abs(M[i][j]);
        if (val > maxOff) {
          maxOff = val;
          pIdx = i;
          qIdx = j;
        }
      }
    }

    if (maxOff < 1e-11) break;

    const app = M[pIdx][pIdx];
    const aqq = M[qIdx][qIdx];
    const apq = M[pIdx][qIdx];
    if (Math.abs(apq) < 1e-15) continue;

    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    M[pIdx][pIdx] = app - t * apq;
    M[qIdx][qIdx] = aqq + t * apq;
    M[pIdx][qIdx] = 0;
    M[qIdx][pIdx] = 0;

    for (let k = 0; k < p; k++) {
      if (k !== pIdx && k !== qIdx) {
        const mkp = M[k][pIdx];
        const mkq = M[k][qIdx];
        M[k][pIdx] = c * mkp - s * mkq;
        M[pIdx][k] = M[k][pIdx];
        M[k][qIdx] = s * mkp + c * mkq;
        M[qIdx][k] = M[k][qIdx];
      }
    }

    for (let k = 0; k < p; k++) {
      const vkp = V[k][pIdx];
      const vkq = V[k][qIdx];
      V[k][pIdx] = c * vkp - s * vkq;
      V[k][qIdx] = s * vkp + c * vkq;
    }
  }

  const pairs = Array.from({ length: p }, (_, idx) => {
    const vec = V.map((row) => row[idx]);
    // Deterministic sign convention (SVD/PCA standard): largest abs loading is positive
    let maxIdx = 0;
    for (let k = 1; k < vec.length; k++) {
      if (Math.abs(vec[k]) > Math.abs(vec[maxIdx])) maxIdx = k;
    }
    if (vec[maxIdx] < 0) {
      for (let k = 0; k < vec.length; k++) vec[k] = -vec[k];
    }
    return {
      val: Math.max(0, M[idx][idx]),
      vec,
    };
  }).sort((a, b) => b.val - a.val);

  return {
    eigenvalues: pairs.map((pr) => pr.val),
    eigenvectors: pairs.map((pr) => pr.vec),
  };
}

/**
 * Deterministic 64-bit FNV-1a fingerprint string for synchronous browser/Node usage.
 */
export function computeDeterministicFingerprint(text: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x811c9dc5 ^ 0x9e3779b9;
  for (let i = 0; i < text.length; i++) {
    const ch = text.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= ch ^ ((i & 0xff) << 1);
    h2 = Math.imul(h2, 0x01000193) >>> 0;
  }
  return `${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`;
}
