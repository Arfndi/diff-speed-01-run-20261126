// diff-speed entry: a faster drop-in for makefun-diff 1.0.0. run(input) returns exactly makefun-diff 1.0.0's
// patch for { old, new } on every input, by the same rule its header states: lines cut after every "\n" (a last
// line without one is a line too, equality code unit for code unit, newline included); the common prefix kept,
// then the common suffix of what is left; between them Myers's greedy search keeping on each diagonal the path
// furthest into the old text, the deletion when a deletion and an insertion reach the same point, never past
// either end, no diagonal pruned, every run of equal lines followed as far as it goes; the patch with 3 lines
// of context, hunks shared at most 6 kept lines apart, "%" after a line that ends its text with no newline.
//
// The speed is in the representation, not the rule: lines are interned to small integers once, so every
// comparison in the search is an integer compare; the search frontier is a typed array updated in place (the
// parity of the diagonals makes the in-place update read only the previous level's values); each level's
// furthest points are kept in one growable typed-array trace, and the script is recovered by backtracking that
// trace with the reference's own candidate choice (furthest point, deletion on a tie), so the recovered script
// is the reference's script, run for run. A greedy common subsequence bounds the edit distance from above, and
// a diagonal too far from the target diagonal to reach it within that bound is skipped: no shortest path, the
// reference's included, ever stands on such a diagonal, and every kept diagonal's two inputs are kept too, so
// every furthest point the search computes is the reference's.

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** A text's lines (each with its "\n", the last without when the text ends so) and their interned ids. */
function tokenizeIntern(text, map) {
  const lines = [];
  const ids = [];
  let start = 0;
  let idx;
  while ((idx = text.indexOf('\n', start)) !== -1) {
    const line = text.slice(start, idx + 1);
    lines.push(line);
    let id = map.get(line);
    if (id === undefined) {
      id = map.size;
      map.set(line, id);
    }
    ids.push(id);
    start = idx + 1;
  }
  if (start < text.length) {
    const line = text.slice(start);
    lines.push(line);
    let id = map.get(line);
    if (id === undefined) {
      id = map.size;
      map.set(line, id);
    }
    ids.push(id);
  }
  return { lines, ids: Int32Array.from(ids) };
}

/**
 * An upper bound on the edit distance of A into B: N + M - 2C for a common subsequence of C lines (delete the
 * unmatched old lines, insert the unmatched new ones), so never below the true distance. The subsequence is
 * the lines unique in both texts taken in order (a longest increasing run of their new positions), with each
 * gap between two such anchors filled greedily.
 */
function editUpperBound(A, N, B, M, idCount) {
  const countA = new Int32Array(idCount);
  const countB = new Int32Array(idCount);
  const positions = new Array(idCount);
  for (let i = 0; i < N; i++) countA[A[i]]++;
  for (let j = 0; j < M; j++) {
    const id = B[j];
    countB[id]++;
    let arr = positions[id];
    if (arr === undefined) {
      arr = [];
      positions[id] = arr;
    }
    arr.push(j);
  }
  // The anchors: lines occurring once in each text, in old order, longest run increasing in new position.
  const anchorA = [];
  const anchorB = [];
  for (let i = 0; i < N; i++) {
    const id = A[i];
    if (countA[id] === 1 && countB[id] === 1) {
      anchorA.push(i);
      anchorB.push(positions[id][0]);
    }
  }
  const tails = [];
  const tailIdx = [];
  const prev = new Int32Array(anchorB.length).fill(-1);
  for (let t = 0; t < anchorB.length; t++) {
    const x = anchorB[t];
    let lo = 0;
    let hi = tails.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (tails[mid] < x) lo = mid + 1;
      else hi = mid;
    }
    tails[lo] = x;
    tailIdx[lo] = t;
    prev[t] = lo > 0 ? tailIdx[lo - 1] : -1;
  }
  const anchors = [];
  for (let cur = tails.length > 0 ? tailIdx[tails.length - 1] : -1; cur !== -1; cur = prev[cur]) anchors.push(cur);
  anchors.reverse();
  // Fill each gap greedily: every old line matched to the first new line of its kind at or after the last match.
  let common = anchors.length;
  let aFrom = 0;
  let bFrom = 0;
  const fillGap = (aTo, bTo) => {
    let j = bFrom;
    for (let i = aFrom; i < aTo; i++) {
      const arr = positions[A[i]];
      if (arr === undefined) continue;
      let lo = 0;
      let hi = arr.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (arr[mid] < j) lo = mid + 1;
        else hi = mid;
      }
      if (lo < arr.length && arr[lo] < bTo) {
        common++;
        j = arr[lo] + 1;
      }
    }
  };
  for (const t of anchors) {
    fillGap(anchorA[t], anchorB[t]);
    aFrom = anchorA[t] + 1;
    bFrom = anchorB[t] + 1;
  }
  fillGap(N, M);
  return N + M - 2 * common;
}

/**
 * The edit script of A into B (the trimmed middles) by the header's search, emitted through pushRun(kind,
 * count) in order. V[k] is the furthest old position (a count of old lines consumed) a path of d edits reaches
 * on diagonal k = x - y after following its run of equal lines; -1 marks a diagonal no path reaches.
 */
function myers(A, N, B, M, idCount, pushRun) {
  if (N === 0) {
    if (M > 0) pushRun(INSERT, M);
    return;
  }
  if (M === 0) {
    pushRun(DELETE, N);
    return;
  }
  const bound = editUpperBound(A, N, B, M, idCount);
  const targetK = N - M;
  const offset = N + M + 1;
  const V = new Int32Array(2 * (N + M) + 3).fill(-1);
  // The trace: level d's kept diagonals' furthest points, (k - kMin(d)) / 2 indexed, in one growable buffer.
  let cap = 65536;
  let buf = new Int32Array(cap);
  let used = 0;
  const offs = new Int32Array(bound + 1);
  // The first kept diagonal at level d: |targetK - k| <= bound - d, and k of d's parity.
  const kMinOf = (d) => {
    let kMin = Math.max(-d, targetK - (bound - d));
    if ((kMin - d) & 1) kMin++;
    return kMin;
  };

  // d = 0: the run of equal lines from the first lines.
  let x0 = 0;
  while (x0 < N && x0 < M && A[x0] === B[x0]) x0++;
  V[offset] = x0;
  offs[0] = 0;
  buf[0] = x0;
  used = 1;
  let dStar = -1;
  if (x0 === N && x0 === M) dStar = 0;

  for (let d = 1; dStar < 0 && d <= bound; d++) {
    const kMin = kMinOf(d);
    const kMax = Math.min(d, targetK + (bound - d));
    const need = ((kMax - kMin) >> 1) + 1;
    if (used + need > cap) {
      let nc = cap * 2;
      while (nc < used + need) nc *= 2;
      const nb = new Int32Array(nc);
      nb.set(buf);
      buf = nb;
      cap = nc;
    }
    const base = used;
    offs[d] = base;
    used += need;
    let t = base;
    for (let k = kMin; k <= kMax; k += 2, t++) {
      const idx = offset + k;
      const vd = V[idx - 1];
      const vi = V[idx + 1];
      // A deletion reaches one old line past diagonal k-1's point; an insertion keeps diagonal k+1's old
      // position. A move past either text's end is no candidate.
      const xDel = vd >= 0 && vd < N ? vd + 1 : -1;
      const xIns = vi >= 0 && vi - k - 1 < M ? vi : -1;
      if (xDel < 0 && xIns < 0) {
        V[idx] = -1;
        buf[t] = -1;
        continue;
      }
      // The candidate further into the old text, and the deletion when both reach the same point.
      let x = xDel >= xIns ? xDel : xIns;
      let y = x - k;
      while (x < N && y < M && A[x] === B[y]) {
        x++;
        y++;
      }
      V[idx] = x;
      buf[t] = x;
      if (k === targetK && x === N) {
        dStar = d;
        break;
      }
    }
  }

  // Backtrack the trace from (N, M): at each level the run of equal lines is x minus the chosen candidate's
  // landing point, the candidate chosen by the same furthest-point rule from the previous level's trace.
  const revKinds = [];
  const revCounts = [];
  const pushRev = (kind, count) => {
    const l = revKinds.length - 1;
    if (l >= 0 && revKinds[l] === kind) revCounts[l] += count;
    else {
      revKinds.push(kind);
      revCounts.push(count);
    }
  };
  let x = N;
  let k = targetK;
  for (let d = dStar; d >= 1; d--) {
    const basePrev = offs[d - 1];
    const kMinPrev = kMinOf(d - 1);
    const spanPrev = ((Math.min(d - 1, targetK + (bound - (d - 1))) - kMinPrev) >> 1);
    const iDel = (k - 1 - kMinPrev) >> 1;
    const iIns = (k + 1 - kMinPrev) >> 1;
    const vd = iDel >= 0 && iDel <= spanPrev ? buf[basePrev + iDel] : -1;
    const vi = iIns >= 0 && iIns <= spanPrev ? buf[basePrev + iIns] : -1;
    const xDel = vd >= 0 && vd < N ? vd + 1 : -1;
    const xIns = vi >= 0 && vi - k - 1 < M ? vi : -1;
    let landing;
    let deletion;
    if (xDel >= xIns) {
      landing = xDel;
      deletion = true;
    } else {
      landing = xIns;
      deletion = false;
    }
    const snake = x - landing;
    if (snake > 0) pushRev(KEEP, snake);
    if (deletion) {
      pushRev(DELETE, 1);
      x = landing - 1;
      k = k - 1;
    } else {
      pushRev(INSERT, 1);
      x = landing;
      k = k + 1;
    }
  }
  if (x > 0) pushRev(KEEP, x);
  for (let i = revKinds.length - 1; i >= 0; i--) pushRun(revKinds[i], revCounts[i]);
}

/** The patch of the script (kinds/counts runs) over the two texts' lines, by the header's patch rule. */
function buildPatch(aLines, bLines, kinds, counts) {
  const n = aLines.length;
  const m = bLines.length;
  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o, new p.
  const co = [];
  const cp = [];
  const cd = [];
  const ci = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let i = 0; i < kinds.length; i++) {
    const kind = kinds[i];
    const count = counts[i];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    const last = co.length - 1;
    if (last < 0 || co[last] + cd[last] !== o || cp[last] + ci[last] !== p) {
      co.push(o);
      cp.push(p);
      cd.push(0);
      ci.push(0);
    }
    const c = co.length - 1;
    if (kind === DELETE) {
      cd[c] += count;
      o += count;
      deleted += count;
    } else {
      ci[c] += count;
      p += count;
      inserted += count;
    }
  }
  // The hunks: change runs at most 6 kept lines apart share one. hunkStarts holds each hunk's first change.
  const hunkStarts = [];
  for (let c = 0; c < co.length; c++) {
    if (c === 0 || co[c] - (co[c - 1] + cd[c - 1]) > 6) hunkStarts.push(c);
  }
  const parts = [`makefun-diff/1 old=${n} new=${m} hunks=${hunkStarts.length} deleted=${deleted} inserted=${inserted}\n`];
  const pushLine = (op, line) => {
    parts.push(op, line);
    if (line.charCodeAt(line.length - 1) !== 10) parts.push('\n%\n');
  };
  for (let h = 0; h < hunkStarts.length; h++) {
    const first = hunkStarts[h];
    const last = (h + 1 < hunkStarts.length ? hunkStarts[h + 1] : co.length) - 1;
    const oldStart = Math.max(0, co[first] - 3);
    const newStart = cp[first] - (co[first] - oldStart);
    const after = Math.min(3, n - (co[last] + cd[last]));
    const oldEnd = co[last] + cd[last] + after;
    const newEnd = cp[last] + ci[last] + after;
    parts.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let c = first; c <= last; c++) {
      for (; at < co[c]; at++) pushLine('=', aLines[at]);
      for (let i = 0; i < cd[c]; i++) pushLine('-', aLines[co[c] + i]);
      for (let i = 0; i < ci[c]; i++) pushLine('+', bLines[cp[c] + i]);
      at = co[c] + cd[c];
    }
    for (; at < oldEnd; at++) pushLine('=', aLines[at]);
  }
  return parts.join('');
}

/** makefun-diff 1.0.0's answer for one case's input { old, new }, computed faster. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const map = new Map();
  const A = tokenizeIntern(input.old, map);
  const B = tokenizeIntern(input.new, map);
  const aIds = A.ids;
  const bIds = B.ids;
  const n = aIds.length;
  const m = bIds.length;
  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && aIds[prefix] === bIds[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && aIds[n - 1 - suffix] === bIds[m - 1 - suffix]) suffix++;
  const kinds = [];
  const counts = [];
  const pushRun = (kind, count) => {
    if (count <= 0) return;
    const l = kinds.length - 1;
    if (l >= 0 && kinds[l] === kind) counts[l] += count;
    else {
      kinds.push(kind);
      counts.push(count);
    }
  };
  pushRun(KEEP, prefix);
  myers(
    aIds.subarray(prefix, n - suffix),
    n - prefix - suffix,
    bIds.subarray(prefix, m - suffix),
    m - prefix - suffix,
    map.size,
    pushRun,
  );
  pushRun(KEEP, suffix);
  return buildPatch(A.lines, B.lines, kinds, counts);
}
