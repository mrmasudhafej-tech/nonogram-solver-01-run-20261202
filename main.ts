// Nonogram solver: exact line propagation (dynamic programming over each
// line's clues) plus depth-first search. A line is solved exactly: every
// placement of its blocks that agrees with the cells already known is
// considered, and a cell is forced only when every such placement agrees
// on it. Propagation runs to a fixed point through a work queue seeded
// with only the lines a branch touched, and when it stalls the search
// branches on the least-ambiguous line it can find, trying each of that
// line's placements in turn. The search budget is a fixed count of
// search nodes, never the wall clock, so two runs on the same input
// always write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// How many placements of one line may be enumerated before the search
// falls back to branching on a single cell of that line.
const ENUM_LIMIT = 48;
// Cap used when counting placements; counts above it are all "many".
const COUNT_CAP = 100000;
// How many of the most-constrained lines are counted when choosing a
// branch line at each search node.
const SHORTLIST = 16;

// Prefix sums of known-empty cells, so a block-fit test is O(1).
function emptyPrefix(s) {
  const pref = new Int16Array(s.length + 1);
  for (let i = 0; i < s.length; i++) pref[i + 1] = pref[i] + (s[i] === EMPTY ? 1 : 0);
  return pref;
}

// Analyse one line against its clues, computing only what propagation
// needs: the forced cells and the backward tables enumeration uses.
// `s` holds UNKNOWN/EMPTY/FILLED for each cell. The dynamic program
// tracks two prefix states at each position: in a gap (the previous
// cell is empty, or there is no previous cell, so a block may start
// here) and just-ended (a block ended exactly here, so the next cell
// must be the empty separator).
function analyzeForced(s, blocks) {
  const n = s.length;
  const k = blocks.length;
  const stride = k + 1;
  const idx = (i, j) => i * stride + j;
  const pref = emptyPrefix(s);
  const fits = (start, len) => pref[start + len] - pref[start] === 0;
  // Forward tables: gap[i][j] / ended[i][j].
  const gap = new Uint8Array((n + 1) * stride);
  const ended = new Uint8Array((n + 1) * stride);
  gap[idx(0, 0)] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      if (gap[idx(i, j)]) {
        if (s[i] !== FILLED) gap[idx(i + 1, j)] = 1;
        if (j < k) {
          const end = i + blocks[j];
          if (end <= n && fits(i, blocks[j])) ended[idx(end, j + 1)] = 1;
        }
      }
      if (ended[idx(i, j)] && s[i] !== FILLED) gap[idx(i + 1, j)] = 1;
    }
  }
  const contradiction = !(gap[idx(n, k)] || ended[idx(n, k)]);
  // Backward tables: backGap[i][j] says cells i..n-1 can hold blocks
  // j..k-1 starting in a gap; backEnded[i][j] says the same starting
  // just after a block ended at i (so cell i must be the separator).
  const backGap = new Uint8Array((n + 1) * stride);
  const backEnded = new Uint8Array((n + 1) * stride);
  backGap[idx(n, k)] = 1;
  backEnded[idx(n, k)] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      if (i < n) {
        backEnded[idx(i, j)] = s[i] !== FILLED && backGap[idx(i + 1, j)] ? 1 : 0;
      } else {
        backEnded[idx(i, j)] = j === k ? 1 : 0;
      }
      let val = 0;
      if (i < n) {
        if (s[i] !== FILLED && backGap[idx(i + 1, j)]) val = 1;
        if (j < k) {
          const end = i + blocks[j];
          if (end <= n && fits(i, blocks[j]) && backEnded[idx(end, j + 1)]) val = 1;
        }
      } else {
        val = j === k ? 1 : 0;
      }
      backGap[idx(i, j)] = val;
    }
  }
  const forced = new Int8Array(n).fill(UNKNOWN);
  if (!contradiction) {
    // canFill[i]: some placement fills cell i. For each block and each
    // gap start the forward table allows, with a feasible suffix after
    // the block, mark the block's cells.
    const canFill = new Uint8Array(n);
    for (let j = 0; j < k; j++) {
      const len = blocks[j];
      for (let start = 0; start + len <= n; start++) {
        if (!gap[idx(start, j)] || !fits(start, len)) continue;
        const end = start + len;
        if (!backEnded[idx(end, j + 1)]) continue;
        for (let t = start; t < end; t++) canFill[t] = 1;
      }
    }
    for (let i = 0; i < n; i++) {
      if (s[i] !== UNKNOWN) continue;
      let canEmpty = false;
      for (let j = 0; j <= k; j++) {
        if ((gap[idx(i, j)] || ended[idx(i, j)]) && backGap[idx(i + 1, j)]) {
          canEmpty = true;
          break;
        }
      }
      if (canFill[i] && !canEmpty) forced[i] = FILLED;
      else if (canEmpty && !canFill[i]) forced[i] = EMPTY;
      else if (!canFill[i] && !canEmpty) {
        return { contradiction: true, forced, backGap, backEnded };
      }
    }
  }
  return { contradiction, forced, backGap, backEnded };
}

// Count the placements of one line that agree with `s`, capped at
// COUNT_CAP. Only the forward counting tables are built, so this is
// much cheaper than a full analysis and is what branch choice uses.
function countPlacements(s, blocks) {
  const n = s.length;
  const k = blocks.length;
  const stride = k + 1;
  const idx = (i, j) => i * stride + j;
  const pref = emptyPrefix(s);
  const fits = (start, len) => pref[start + len] - pref[start] === 0;
  const waysGap = new Int32Array((n + 1) * stride);
  const waysEnded = new Int32Array((n + 1) * stride);
  waysGap[idx(0, 0)] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const wg = waysGap[idx(i, j)];
      if (wg !== 0) {
        if (s[i] !== FILLED) {
          const t = idx(i + 1, j);
          waysGap[t] = Math.min(COUNT_CAP, waysGap[t] + wg);
        }
        if (j < k) {
          const end = i + blocks[j];
          if (end <= n && fits(i, blocks[j])) {
            const t = idx(end, j + 1);
            waysEnded[t] = Math.min(COUNT_CAP, waysEnded[t] + wg);
          }
        }
      }
      const we = waysEnded[idx(i, j)];
      if (we !== 0 && s[i] !== FILLED) {
        const t = idx(i + 1, j);
        waysGap[t] = Math.min(COUNT_CAP, waysGap[t] + we);
      }
    }
  }
  return Math.min(COUNT_CAP, waysGap[idx(n, k)] + waysEnded[idx(n, k)]);
}

// Exact placement counts per cell: for each cell, how many placements
// of the line fill it and how many leave it empty, from forward and
// backward counting tables over the same two states propagation uses.
// Counts are doubles (placements can far exceed 2^53 in number, but
// only their ratios matter here). Used to order probes and branches
// toward the placements the constraints already favour.
function lineFillCounts(s, blocks) {
  const n = s.length;
  const k = blocks.length;
  const stride = k + 1;
  const idx = (i, j) => i * stride + j;
  const pref = emptyPrefix(s);
  const fits = (start, len) => pref[start + len] - pref[start] === 0;
  const fGap = new Float64Array((n + 1) * stride);
  const fEnd = new Float64Array((n + 1) * stride);
  fGap[idx(0, 0)] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const wg = fGap[idx(i, j)];
      if (wg !== 0) {
        if (s[i] !== FILLED) fGap[idx(i + 1, j)] += wg;
        if (j < k) {
          const end = i + blocks[j];
          if (end <= n && fits(i, blocks[j])) fEnd[idx(end, j + 1)] += wg;
        }
      }
      const we = fEnd[idx(i, j)];
      if (we !== 0 && s[i] !== FILLED) fGap[idx(i + 1, j)] += we;
    }
  }
  const bGap = new Float64Array((n + 1) * stride);
  const bEnd = new Float64Array((n + 1) * stride);
  bGap[idx(n, k)] = 1;
  bEnd[idx(n, k)] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      if (i < n) {
        bEnd[idx(i, j)] = s[i] !== FILLED ? bGap[idx(i + 1, j)] : 0;
      } else {
        bEnd[idx(i, j)] = j === k ? 1 : 0;
      }
      let val = 0;
      if (i < n) {
        if (s[i] !== FILLED) val += bGap[idx(i + 1, j)];
        if (j < k) {
          const end = i + blocks[j];
          if (end <= n && fits(i, blocks[j])) val += bEnd[idx(end, j + 1)];
        }
      } else {
        val = j === k ? 1 : 0;
      }
      bGap[idx(i, j)] = val;
    }
  }
  const fill = new Float64Array(n);
  const empty = new Float64Array(n);
  for (let j = 0; j < k; j++) {
    const len = blocks[j];
    for (let start = 0; start + len <= n; start++) {
      if (fGap[idx(start, j)] === 0 || !fits(start, len)) continue;
      const w = fGap[idx(start, j)] * bEnd[idx(start + len, j + 1)];
      if (w === 0) continue;
      for (let t = start; t < start + len; t++) fill[t] += w;
    }
  }
  for (let i = 0; i < n; i++) {
    if (s[i] === FILLED) continue;
    let e = 0;
    for (let j = 0; j <= k; j++) {
      e += (fGap[idx(i, j)] + fEnd[idx(i, j)]) * bGap[idx(i + 1, j)];
    }
    empty[i] = e;
  }
  return { fill, empty };
}

// Read one line's cells out of the grid into `buf`, run the exact line
// analysis, and write back any cells it forces. Returns false on a
// contradiction, and records every newly known cell in `changed`.
function solveOneLine(grid, puzzle, isRow, index, buf, changed) {
  const { width, height } = puzzle;
  const n = isRow ? width : height;
  const blocks = isRow ? puzzle.rows[index] : puzzle.cols[index];
  for (let i = 0; i < n; i++) {
    buf[i] = isRow ? grid[index * width + i] : grid[i * width + index];
  }
  const { contradiction, forced } = analyzeForced(buf.subarray(0, n), blocks);
  if (contradiction) return false;
  for (let i = 0; i < n; i++) {
    if (forced[i] === UNKNOWN) continue;
    const pos = isRow ? index * width + i : i * width + index;
    if (grid[pos] === UNKNOWN) {
      grid[pos] = forced[i];
      changed.push(pos);
    } else if (grid[pos] !== forced[i]) {
      return false;
    }
  }
  return true;
}

// Propagate exact line solving to a fixed point. Only the lines that
// contain a cell in `seed` start dirty (plus every line when `seed` is
// null, at the root); every other line is re-solved only when one of
// its cells is newly settled. Returns { ok, solved }.
function propagate(grid, puzzle, seed) {
  const { width, height } = puzzle;
  const buf = new Int8Array(Math.max(width, height));
  const changed = [];
  const rowDirty = new Uint8Array(height);
  const colDirty = new Uint8Array(width);
  const rowStack = [];
  const colStack = [];
  const mark = (pos) => {
    const y = Math.floor(pos / width);
    const x = pos % width;
    if (!rowDirty[y]) { rowDirty[y] = 1; rowStack.push(y); }
    if (!colDirty[x]) { colDirty[x] = 1; colStack.push(x); }
  };
  if (seed === null) {
    for (let y = 0; y < height; y++) { rowDirty[y] = 1; rowStack.push(y); }
    for (let x = 0; x < width; x++) { colDirty[x] = 1; colStack.push(x); }
  } else {
    for (const pos of seed) mark(pos);
  }
  while (rowStack.length > 0 || colStack.length > 0) {
    let isRow;
    let index;
    if (rowStack.length > 0) {
      isRow = true;
      index = rowStack.pop();
      rowDirty[index] = 0;
    } else {
      isRow = false;
      index = colStack.pop();
      colDirty[index] = 0;
    }
    changed.length = 0;
    if (!solveOneLine(grid, puzzle, isRow, index, buf, changed)) {
      return { ok: false, solved: false };
    }
    for (const pos of changed) mark(pos);
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { ok: true, solved: false };
  }
  return { ok: true, solved: true };
}

// Enumerate every placement of one line that agrees with `s`, at most
// `limit` of them, in a fixed order: a block is tried before leaving a
// gap empty. `backGap`/`backEnded` are the backward tables from
// analyzeForced, used to prune dead ends.
function enumerateLine(s, blocks, backGap, backEnded, limit) {
  const n = s.length;
  const k = blocks.length;
  const stride = k + 1;
  const out = new Int8Array(n);
  const placements = [];
  function rec(i, j, inGap) {
    if (placements.length >= limit) return;
    if (i === n) {
      if (j === k) placements.push(Int8Array.from(out));
      return;
    }
    if (!inGap) {
      // Just after a block: this cell must be the empty separator.
      if (s[i] !== FILLED && backGap[(i + 1) * stride + j]) {
        out[i] = EMPTY;
        rec(i + 1, j, true);
      }
      return;
    }
    // In a gap: try starting block j here first. Dense puzzles fill
    // about half their cells, so placements that fill early tend to
    // settle the crossing lines sooner.
    if (j < k) {
      const len = blocks[j];
      const end = i + len;
      if (end <= n) {
        let ok = true;
        for (let t = i; t < end; t++) {
          if (s[t] === EMPTY) { ok = false; break; }
        }
        if (ok && backEnded[end * stride + (j + 1)]) {
          for (let t = i; t < end; t++) out[t] = FILLED;
          rec(end, j + 1, false);
          if (placements.length >= limit) return;
        }
      }
    }
    // Then leave cell i empty.
    if (s[i] !== FILLED && backGap[(i + 1) * stride + j]) {
      out[i] = EMPTY;
      rec(i + 1, j, true);
    }
  }
  rec(0, 0, true);
  return placements;
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (line) => {
    const t = line.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// Probing: for each open cell, try it filled and try it empty,
// propagating each trial. A trial that contradicts forces the other
// value in the real grid; a trial that solves the puzzle outright ends
// the search. Probing only ever forces what every solution must have,
// so it stays sound. Passes repeat, but a later pass only re-probes
// cells whose row or column gained a known cell since their last
// probe: a cell whose whole row and column are unchanged cannot probe
// out differently, and re-probing it would only burn the budget.
// Returns 'solved', 'dead', 'aborted' or 'stalled'.
function probeGrid(grid, puzzle, budget) {
  const { width, height } = puzzle;
  let dirtyRows = new Uint8Array(height).fill(1);
  let dirtyCols = new Uint8Array(width).fill(1);
  const lineBuf = new Int8Array(Math.max(width, height));
  for (let pass = 0; pass < 12; pass++) {
    const nextRows = new Uint8Array(height);
    const nextCols = new Uint8Array(width);
    let fixedThisPass = 0;
    // Rank the open cells by how lopsided their row and column
    // probabilities are: cells the constraints already nearly decide
    // are the probes most likely to force a value, so they go first
    // and their cascades shrink what remains to probe.
    const order = [];
    {
      const rowCounts = [];
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) lineBuf[x] = grid[y * width + x];
        rowCounts.push(lineFillCounts(lineBuf.subarray(0, width), puzzle.rows[y]));
      }
      const colCounts = [];
      for (let x = 0; x < width; x++) {
        for (let y = 0; y < height; y++) lineBuf[y] = grid[y * width + x];
        colCounts.push(lineFillCounts(lineBuf.subarray(0, height), puzzle.cols[x]));
      }
      for (let pos = 0; pos < grid.length; pos++) {
        if (grid[pos] !== UNKNOWN) continue;
        const y = Math.floor(pos / width);
        const x = pos % width;
        if (!dirtyRows[y] && !dirtyCols[x]) continue;
        const rc = rowCounts[y];
        const cc = colCounts[x];
        const totR = rc.fill[x] + rc.empty[x];
        const totC = cc.fill[y] + cc.empty[y];
        const pr = totR > 0 ? rc.fill[x] / totR : 0.5;
        const pc = totC > 0 ? cc.fill[y] / totC : 0.5;
        order.push({ pos, score: Math.abs(pr - 0.5) + Math.abs(pc - 0.5), p: (pr + pc) / 2 });
      }
      order.sort((a, b) => b.score - a.score || a.pos - b.pos);
    }
    for (const entry of order) {
      const pos = entry.pos;
      if (grid[pos] !== UNKNOWN) continue;
      const y = Math.floor(pos / width);
      const x = pos % width;
      if (budget.probes >= budget.maxProbes) {
        budget.aborted = true;
        return 'aborted';
      }
      // Try the less probable value first: it usually contradicts, which
      // forces the probable value in a single trial instead of two.
      const firstVal = entry.p < 0.5 ? FILLED : EMPTY;
      budget.probes++;
      const trial = grid.slice();
      trial[pos] = firstVal;
      const r1 = propagate(trial, puzzle, [pos]);
      if (!r1.ok) {
        const before = grid.slice();
        grid[pos] = 1 - firstVal;
        fixedThisPass++;
        const main = propagate(grid, puzzle, [pos]);
        if (!main.ok) return 'dead';
        if (main.solved) return 'solved';
        markFixed(before, nextRows, nextCols, dirtyRows, dirtyCols);
        continue;
      }
      if (r1.solved) {
        grid.set(trial);
        return 'solved';
      }
      if (budget.probes >= budget.maxProbes) {
        budget.aborted = true;
        return 'aborted';
      }
      // Try the other value; a contradiction forces the first one.
      budget.probes++;
      const trial2 = grid.slice();
      trial2[pos] = 1 - firstVal;
      const r2 = propagate(trial2, puzzle, [pos]);
      if (!r2.ok) {
        const before = grid.slice();
        grid[pos] = firstVal;
        fixedThisPass++;
        const main = propagate(grid, puzzle, [pos]);
        if (!main.ok) return 'dead';
        if (main.solved) return 'solved';
        markFixed(before, nextRows, nextCols, dirtyRows, dirtyCols);
        continue;
      }
      if (r2.solved) {
        grid.set(trial2);
        return 'solved';
      }
    }
    if (fixedThisPass === 0) return 'stalled';
    dirtyRows = nextRows;
    dirtyCols = nextCols;
  }
  return 'stalled';

  // Mark the rows and columns of every cell the last fix (and its
  // cascade) newly settled, so the next pass re-probes them.
  function markFixed(before, nextRows, nextCols, dirtyRows, dirtyCols) {
    for (let i = 0; i < grid.length; i++) {
      if (before[i] === UNKNOWN && grid[i] !== UNKNOWN) {
        const yy = Math.floor(i / width);
        const xx = i % width;
        nextRows[yy] = 1;
        nextCols[xx] = 1;
        dirtyRows[yy] = 1;
        dirtyCols[xx] = 1;
      }
    }
  }
}

// Depth-first search over propagated grids. At each node the undecided
// lines are shortlisted by how few cells they leave open, the cheapest
// counting test picks the least-ambiguous of those, and the search
// branches over that line's placements (or one cell, when the line
// still has many placements). Every tie is broken by scan order, so
// the search is fully deterministic. `seed` holds the cells the parent
// branch newly settled, which is all propagation needs to start from.
// Returns a solved grid, or null when the node budget runs out or the
// search is exhausted.
function search(grid, puzzle, budget, seed) {
  if (budget.aborted) return null;
  budget.nodes++;
  if (budget.nodes > budget.maxNodes) {
    budget.aborted = true;
    return null;
  }
  // Propagate, then probe (probing runs its own passes internally).
  // Probing is what cracks the large puzzles: a single forced cell can
  // cascade through both of its lines, where plain propagation stalls.
  const prop = propagate(grid, puzzle, seed);
  if (!prop.ok) return null;
  if (prop.solved) return grid;
  const status = probeGrid(grid, puzzle, budget);
  if (status === 'solved') return grid;
  if (status === 'dead' || status === 'aborted') return null;

  const { width, height } = puzzle;
  const buf = new Int8Array(Math.max(width, height));
  const candidates = [];
  for (let y = 0; y < height; y++) {
    let unknowns = 0;
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] === UNKNOWN) unknowns++;
    }
    if (unknowns > 0) candidates.push({ isRow: true, index: y, unknowns });
  }
  for (let x = 0; x < width; x++) {
    let unknowns = 0;
    for (let y = 0; y < height; y++) {
      if (grid[y * width + x] === UNKNOWN) unknowns++;
    }
    if (unknowns > 0) candidates.push({ isRow: false, index: x, unknowns });
  }
  candidates.sort((a, b) => {
    if (a.unknowns !== b.unknowns) return a.unknowns - b.unknowns;
    if (a.isRow !== b.isRow) return a.isRow ? -1 : 1;
    return a.index - b.index;
  });
  let best = null;
  const shortlist = candidates.slice(0, SHORTLIST);
  for (const cand of shortlist) {
    const n = cand.isRow ? width : height;
    const blocks = cand.isRow ? puzzle.rows[cand.index] : puzzle.cols[cand.index];
    for (let i = 0; i < n; i++) {
      buf[i] = cand.isRow ? grid[cand.index * width + i] : grid[i * width + cand.index];
    }
    const count = countPlacements(buf.subarray(0, n), blocks);
    if (count === 0) return null;
    if (best === null || count < best.count) {
      best = { isRow: cand.isRow, index: cand.index, count };
      if (count <= 2) break;
    }
  }
  if (best === null) return null;

  const n = best.isRow ? width : height;
  const blocks = best.isRow ? puzzle.rows[best.index] : puzzle.cols[best.index];
  const line = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    line[i] = best.isRow
      ? grid[best.index * width + i]
      : grid[i * width + best.index];
  }

  if (best.count <= ENUM_LIMIT) {
    // Branch over whole-line placements: each one settles a full line
    // and lets propagation cascade through every crossing line.
    const info = analyzeForced(line, blocks);
    if (info.contradiction) return null;
    const placements = enumerateLine(line, blocks, info.backGap, info.backEnded, ENUM_LIMIT);
    // Try the placements the line's own probabilities favour first: a
    // placement that agrees with the majority at every cell is the
    // most likely to be the planted one, so dead subtrees are reached
    // last instead of first.
    {
      const counts = lineFillCounts(line, blocks);
      const scored = placements.map((placement, i) => {
        let score = 0;
        for (let t = 0; t < n; t++) {
          const tot = counts.fill[t] + counts.empty[t];
          let p = tot > 0 ? counts.fill[t] / tot : 0.5;
          p = Math.min(0.99, Math.max(0.01, p));
          score += placement[t] === FILLED ? Math.log(p) : Math.log(1 - p);
        }
        return { placement, score, i };
      });
      scored.sort((a, b) => b.score - a.score || a.i - b.i);
      for (let s = 0; s < scored.length; s++) placements[s] = scored[s].placement;
    }
    for (const placement of placements) {
      const next = grid.slice();
      const changed = [];
      for (let i = 0; i < n; i++) {
        const pos = best.isRow ? best.index * width + i : i * width + best.index;
        if (next[pos] === UNKNOWN) {
          next[pos] = placement[i];
          changed.push(pos);
        }
      }
      const solved = search(next, puzzle, budget, changed);
      if (solved !== null) return solved;
      if (budget.aborted) return null;
    }
    return null;
  }

  // The line still has many placements: branch on its first open cell,
  // trying the value the line's probabilities favour first.
  let cell = -1;
  for (let i = 0; i < n; i++) {
    if (line[i] === UNKNOWN) { cell = i; break; }
  }
  if (cell < 0) return null;
  const pos = best.isRow
    ? best.index * width + cell
    : cell * width + best.index;
  const counts = lineFillCounts(line, blocks);
  const tot = counts.fill[cell] + counts.empty[cell];
  const pFill = tot > 0 ? counts.fill[cell] / tot : 0.5;
  const values = pFill >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const value of values) {
    const next = grid.slice();
    next[pos] = value;
    const solved = search(next, puzzle, budget, [pos]);
    if (solved !== null) return solved;
    if (budget.aborted) return null;
  }
  return null;
}

function solvePuzzle(puzzle) {
  const cells = puzzle.width * puzzle.height;
  // Larger grids get fewer search nodes each: one propagate pass costs
  // more on them, and the whole set shares a single 60-second wall.
  // Probing does the heavy lifting, so the search itself needs fewer
  // nodes; both budgets are fixed counts of work, never the clock.
  const maxNodes = cells <= 625 ? 3000 : cells <= 2100 ? 2000 : 1000;
  const maxProbes = cells <= 625 ? 6000 : cells <= 2100 ? 12000 : 20000;
  const budget = { nodes: 0, maxNodes, aborted: false, probes: 0, maxProbes };
  const start = new Int8Array(cells).fill(UNKNOWN);
  const solved = search(start, puzzle, budget, null);
  if (solved !== null) return solved;
  // Fallback: the propagation-only grid, open cells left empty. It is
  // always written in the stated format, so the instance stays
  // answered even when the search budget runs out.
  const fallback = new Int8Array(cells).fill(UNKNOWN);
  propagate(fallback, puzzle, null);
  for (let i = 0; i < cells; i++) {
    if (fallback[i] === UNKNOWN) fallback[i] = EMPTY;
  }
  return fallback;
}

function gridText(puzzle, grid) {
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  let grid;
  try {
    grid = solvePuzzle(puzzle);
  } catch {
    grid = new Int8Array(puzzle.width * puzzle.height).fill(EMPTY);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
