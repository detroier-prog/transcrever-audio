/**
 * Groups voiceprints (speaker embeddings) into speakers, across ALL parts of a recording,
 * so the same person keeps the same number from the first to the last part.
 *
 * Pure code with no imports: it runs in the worker and can be unit-tested in Node.
 */

/** A known voice: the average voiceprint of everything this speaker said so far. */
export type SpeakerProfile = { centroid: Float32Array; count: number };

export type ClusterOptions = {
  /** Exact number of people speaking, when the user knows it. */
  numSpeakers?: number | null;
  /** Voices already numbered in earlier runs (e.g. other parts of the same video). */
  registry?: SpeakerProfile[];
};

export type ClusterResult = {
  /** 1-based speaker number for each embedding (same order as the input). */
  labels: number[];
  registry: SpeakerProfile[];
  /** Similarity threshold that was used (for diagnostics). */
  threshold: number;
};

/** Above this many voiceprints, only the longest ones drive the grouping (keeps it fast). */
const MAX_CLUSTERED = 2500;
/** Voiceprints shorter than this are assigned to a group, but don't help form the groups. */
const MIN_GROUPING_SECONDS = 1;

function normalize(v: Float32Array): Float32Array {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i]! * v[i]!;
  n = Math.sqrt(n) || 1;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i]! / n;
  return out;
}

function dot(a: Float32Array, b: Float32Array) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!;
  return s;
}

/**
 * Picks the similarity that best separates "same person" pairs from "different person" pairs
 * (Otsu's method on the histogram of pairwise similarities), within sensible limits.
 */
function adaptiveThreshold(sim: Float32Array, n: number): number {
  const BINS = 200;
  const hist = new Float64Array(BINS);
  const step = Math.max(1, Math.floor((n * n) / 2 / 300000));
  let counter = 0;
  let total = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (counter++ % step !== 0) continue;
      const s = Math.max(-1, Math.min(1, sim[i * n + j]!));
      hist[Math.min(BINS - 1, Math.floor(((s + 1) / 2) * BINS))]! += 1;
      total++;
    }
  }
  if (total < 3) return 0.45;

  let sumAll = 0;
  for (let b = 0; b < BINS; b++) sumAll += b * hist[b]!;
  let weightB = 0;
  let sumB = 0;
  let best = 0;
  let bestBin = BINS / 2;
  for (let b = 0; b < BINS; b++) {
    weightB += hist[b]!;
    if (weightB === 0) continue;
    const weightF = total - weightB;
    if (weightF === 0) break;
    sumB += b * hist[b]!;
    const mB = sumB / weightB;
    const mF = (sumAll - sumB) / weightF;
    const between = weightB * weightF * (mB - mF) * (mB - mF);
    if (between > best) {
      best = between;
      bestBin = b;
    }
  }
  const threshold = ((bestBin + 1) / BINS) * 2 - 1;
  // Never merge clearly different voices, never split clearly identical ones.
  return Math.max(0.3, Math.min(0.6, threshold));
}

/**
 * Average-linkage agglomerative clustering on cosine similarity: keeps joining the two most
 * similar groups until no pair is more similar than `threshold`. Returns a group id per item.
 * `sim` is modified.
 */
function agglomerate(sim: Float32Array, n: number, threshold: number): Int32Array {
  const size = new Float64Array(n).fill(1);
  const active = new Uint8Array(n).fill(1);
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;

  // Best neighbour of each cluster (highest average similarity).
  const nn = new Int32Array(n).fill(-1);
  const nnSim = new Float64Array(n).fill(-Infinity);
  const refresh = (i: number) => {
    let best = -1;
    let bestSim = -Infinity;
    const row = i * n;
    for (let k = 0; k < n; k++) {
      if (k === i || !active[k]) continue;
      const s = sim[row + k]!;
      if (s > bestSim) {
        bestSim = s;
        best = k;
      }
    }
    nn[i] = best;
    nnSim[i] = bestSim;
  };
  for (let i = 0; i < n; i++) refresh(i);

  let clusters = n;
  while (clusters > 1) {
    let i = -1;
    let best = -Infinity;
    for (let k = 0; k < n; k++) {
      if (active[k] && nnSim[k]! > best) {
        best = nnSim[k]!;
        i = k;
      }
    }
    if (i < 0 || best < threshold) break;
    const j = nn[i]!;
    if (j < 0) break;

    // Merge j into i (Lance–Williams update for average linkage).
    const wi = size[i]!;
    const wj = size[j]!;
    for (let k = 0; k < n; k++) {
      if (!active[k] || k === i || k === j) continue;
      const s = (wi * sim[i * n + k]! + wj * sim[j * n + k]!) / (wi + wj);
      sim[i * n + k] = s;
      sim[k * n + i] = s;
    }
    size[i] = wi + wj;
    active[j] = 0;
    parent[j] = i;
    clusters--;

    refresh(i);
    for (let k = 0; k < n; k++) {
      if (!active[k] || k === i) continue;
      if (nn[k] === i || nn[k] === j) refresh(k);
      else if (sim[k * n + i]! > nnSim[k]!) {
        nn[k] = i;
        nnSim[k] = sim[k * n + i]!;
      }
    }
  }

  const find = (x: number): number => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]!]!;
      x = parent[x]!;
    }
    return x;
  };
  const out = new Int32Array(n);
  for (let i = 0; i < n; i++) out[i] = find(i);
  return out;
}

/**
 * Assigns a speaker number to every voiceprint.
 * @param embeddings voiceprints in time order (part 1 first), any length/scale
 * @param durations seconds of speech behind each voiceprint
 */
export function clusterSpeakers(
  embeddings: Float32Array[],
  durations: number[],
  options: ClusterOptions = {},
): ClusterResult {
  const registry = (options.registry ?? []).map((p) => ({ centroid: p.centroid, count: p.count }));
  const numSpeakers = options.numSpeakers && options.numSpeakers > 0 ? options.numSpeakers : null;
  if (embeddings.length === 0) return { labels: [], registry, threshold: 0 };

  const units = embeddings.map(normalize);

  // Very short voiceprints are unreliable: they don't shape the groups, they just join the closest one.
  let core = units.map((_, i) => i).filter((i) => (durations[i] ?? 0) >= MIN_GROUPING_SECONDS);
  if (core.length < 2) core = units.map((_, i) => i);
  // Use the longest voiceprints for the grouping when there are very many.
  if (core.length > MAX_CLUSTERED) {
    core = core.sort((a, b) => durations[b]! - durations[a]!).slice(0, MAX_CLUSTERED).sort((a, b) => a - b);
  }
  const n = core.length;
  const sim = new Float32Array(n * n);
  for (let a = 0; a < n; a++) {
    sim[a * n + a] = 1;
    for (let b = a + 1; b < n; b++) {
      const s = dot(units[core[a]!]!, units[core[b]!]!);
      sim[a * n + b] = s;
      sim[b * n + a] = s;
    }
  }
  const threshold = adaptiveThreshold(sim, n);

  // A "speaker" needs some minimum amount of speech; smaller groups are noise, laughs, etc.
  const totalSpeech = core.reduce((acc, i) => acc + (durations[i] ?? 0), 0);
  const minDuration = Math.min(8, Math.max(2, totalSpeech * 0.03));

  type Cluster = { members: number[]; duration: number; sum: Float32Array; first: number };
  const dim = units[0]!.length;
  const groupAt = (thr: number): Cluster[] => {
    const roots = agglomerate(sim.slice(), n, thr);
    const byRoot = new Map<number, Cluster>();
    for (let a = 0; a < n; a++) {
      const idx = core[a]!;
      let c = byRoot.get(roots[a]!);
      if (!c) {
        c = { members: [], duration: 0, sum: new Float32Array(dim), first: idx };
        byRoot.set(roots[a]!, c);
      }
      c.members.push(idx);
      c.duration += durations[idx] ?? 0;
      c.first = Math.min(c.first, idx);
      const u = units[idx]!;
      for (let d = 0; d < dim; d++) c.sum[d]! += u[d]!;
    }
    return [...byRoot.values()];
  };
  const isBig = (c: Cluster) => c.duration >= minDuration;
  const mergeInto = (into: Cluster, c: Cluster) => {
    into.members.push(...c.members);
    into.duration += c.duration;
    into.first = Math.min(into.first, c.first);
    for (let d = 0; d < dim; d++) into.sum[d]! += c.sum[d]!;
  };

  let clusters = groupAt(threshold);
  if (numSpeakers) {
    // Fewer distinct voices than the user said: group more strictly until they appear.
    let thr = threshold;
    while (clusters.filter(isBig).length < numSpeakers && thr < 0.9) {
      thr += 0.03;
      clusters = groupAt(thr);
    }
  }

  // Fold tiny groups (noise, laughs, a cough) into the most similar real speaker.
  clusters.sort((a, b) => b.duration - a.duration);
  const big = clusters.filter(isBig);
  for (const c of clusters) {
    if (!numSpeakers || big.length >= numSpeakers) break;
    if (!big.includes(c)) big.push(c);
  }
  if (big.length === 0) big.push(clusters[0]!);
  const bigCentroids = big.map((c) => normalize(c.sum));
  for (const c of clusters) {
    if (big.includes(c)) continue;
    const v = normalize(c.sum);
    let best = 0;
    let bestSim = -Infinity;
    bigCentroids.forEach((cen, k) => {
      const s = dot(v, cen);
      if (s > bestSim) {
        bestSim = s;
        best = k;
      }
    });
    mergeInto(big[best]!, c);
  }
  clusters = big;

  // More voices than the user said: join the most similar ones.
  while (numSpeakers && clusters.length > numSpeakers) {
    const cents = clusters.map((c) => normalize(c.sum));
    let pair: [number, number] = [0, 1];
    let bestSim = -Infinity;
    for (let a = 0; a < clusters.length; a++) {
      for (let b = a + 1; b < clusters.length; b++) {
        const s = dot(cents[a]!, cents[b]!);
        if (s > bestSim) {
          bestSim = s;
          pair = [a, b];
        }
      }
    }
    mergeInto(clusters[pair[0]]!, clusters[pair[1]]!);
    clusters.splice(pair[1], 1);
  }

  // Refinement: move each voiceprint to the group whose average voice it resembles most,
  // a few rounds (fixes early mistakes of the step-by-step grouping).
  if (clusters.length > 1) {
    const weight = (i: number) => Math.min(10, Math.max(0.5, durations[i] ?? 1));
    let members = clusters.map((c) => c.members.slice());
    for (let round = 0; round < 6; round++) {
      const centers = members.map((list) => {
        const sum = new Float32Array(dim);
        for (const m of list) {
          const w = weight(m);
          const u = units[m]!;
          for (let d = 0; d < dim; d++) sum[d]! += w * u[d]!;
        }
        return normalize(sum);
      });
      const next: number[][] = members.map(() => []);
      let moved = 0;
      members.forEach((list, from) => {
        for (const m of list) {
          let best = from;
          let bestSim = dot(units[m]!, centers[from]!);
          centers.forEach((cen, k) => {
            const s = dot(units[m]!, cen);
            if (s > bestSim + 0.02) {
              best = k;
              bestSim = s;
            }
          });
          if (best !== from) moved++;
          next[best]!.push(m);
        }
      });
      if (moved === 0 || next.some((list) => list.length === 0)) break;
      members = next;
    }
    clusters = members.map((list) => {
      const sum = new Float32Array(dim);
      for (const m of list) {
        const u = units[m]!;
        for (let d = 0; d < dim; d++) sum[d]! += u[d]!;
      }
      return {
        members: list,
        duration: list.reduce((acc, m) => acc + (durations[m] ?? 0), 0),
        sum,
        first: Math.min(...list),
      };
    });
  }
  clusters.sort((a, b) => a.first - b.first);

  // Match the groups with voices already known from earlier runs (greedy, best match first).
  const centroids = clusters.map((c) => normalize(c.sum));
  const speakerOf = new Array<number>(clusters.length).fill(0);
  const pairs: { c: number; p: number; s: number }[] = [];
  registry.forEach((profile, p) => {
    const pc = normalize(profile.centroid);
    centroids.forEach((cen, c) => pairs.push({ c, p, s: dot(cen, pc) }));
  });
  pairs.sort((a, b) => b.s - a.s);
  const usedProfile = new Set<number>();
  const matchThreshold = Math.max(0.3, Math.min(0.55, threshold));
  for (const { c, p, s } of pairs) {
    if (speakerOf[c] || usedProfile.has(p) || s < matchThreshold) continue;
    speakerOf[c] = p + 1;
    usedProfile.add(p);
  }
  // New voices get the next numbers — unless the user said everyone is already known.
  clusters.forEach((_, c) => {
    if (speakerOf[c]) return;
    if (numSpeakers && registry.length >= numSpeakers) {
      let best = 0;
      let bestSim = -Infinity;
      registry.forEach((profile, p) => {
        const s = dot(centroids[c]!, normalize(profile.centroid));
        if (s > bestSim) {
          bestSim = s;
          best = p;
        }
      });
      speakerOf[c] = best + 1;
      return;
    }
    registry.push({ centroid: new Float32Array(dim), count: 0 });
    speakerOf[c] = registry.length;
  });

  // Update the known voices with what was heard now.
  clusters.forEach((cl, c) => {
    const profile = registry[speakerOf[c]! - 1]!;
    const merged = new Float32Array(dim);
    const old = normalize(profile.centroid);
    for (let d = 0; d < dim; d++) merged[d] = old[d]! * profile.count + cl.sum[d]!;
    profile.centroid = profile.count === 0 ? normalize(cl.sum) : normalize(merged);
    profile.count += cl.members.length;
  });

  // Label every voiceprint (including the ones left out of the grouping).
  const labels = new Array<number>(units.length).fill(0);
  clusters.forEach((cl, c) => cl.members.forEach((m) => (labels[m] = speakerOf[c]!)));
  for (let i = 0; i < units.length; i++) {
    if (labels[i]) continue;
    let best = 0;
    let bestSim = -Infinity;
    centroids.forEach((cen, c) => {
      const s = dot(units[i]!, cen);
      if (s > bestSim) {
        bestSim = s;
        best = c;
      }
    });
    labels[i] = speakerOf[best] ?? 1;
  }

  return { labels, registry, threshold };
}
