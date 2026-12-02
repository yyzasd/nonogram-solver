// Nonogram solver for make.fun's nonogram-solver-01.
//
// Strategy: exact line solving (dynamic programming over each row/column),
// then probing (try every unknown cell both ways, keep what both trials
// agree on and rule out what contradicts), then depth-first search that
// branches on a whole line's placements (falling back to a single cell when
// a line has too many placements). Fully deterministic: no clock, no
// randomness; every budget is counted in work units, so two runs write the
// same bytes.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then one line of
//         block lengths per row, then one per column; "0" is an empty clue)
// Output: /output/<id>/solution.txt (one line per row, '#' filled, '.' empty)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (counted, never timed, so the run is deterministic).
const PROBE_BUDGET = 150000; // line solves inside probe(), per puzzle
const DFS_NODE_BUDGET = 2000; // search nodes, per puzzle
const PLACEMENT_CAP = 128; // branch on a line only when it has few placements

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };
type Status = 'solved' | 'stuck' | 'contradiction';

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/**
 * One line solved exactly: `line` (cells) against `clue`. Every placement
 * of the blocks consistent with the line is weighed; the cells every
 * placement agrees on are written into `out`. Answers false when no
 * placement fits (a contradiction).
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
  // fwd[j * (L + 1) + i]: blocks 0..j-1 fit in [0, i).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j * (L + 2) + i]: blocks j..k-1 fit in [i, L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  const fillMark = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/** The block lengths of a line of cells (FILLED or not). */
function lineClue(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!same(lineClue(col), cols[x]!)) return false;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place), from the dirty
 * lines given (all of them by default). Stops at `budget` with 'stuck'.
 */
function lineSolve(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: number = Infinity,
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): { status: Status; work: number } {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y]!, rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x]!, colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

/** Line solving with one cell set, on a copy: the copy and its status. */
function trial(
  puzzle: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  budget: number,
): { grid: Int8Array; status: Status; work: number } {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[((cell / W) | 0)] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown cell
 * tried filled and empty; a value that contradicts is ruled out, the cells
 * both trials agree on are set, until a full pass moves nothing.
 */
function probe(puzzle: Puzzle, grid: Int8Array, budget: number = Infinity): { status: Status; work: number } {
  let work = 0;
  const r = lineSolve(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(puzzle, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          const rr = lineSolve(puzzle, grid, budget - work);
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

/**
 * The number of placements of a line consistent with its known cells,
 * capped at cap + 1 (so a huge count is reported as cap + 1, cheaply).
 * Uses one flat scratch table, reused across calls.
 */
const countFwdHolder: { buf: Float64Array } = { buf: new Float64Array(65 * 129) };
function countPlacements(line: Int8Array, clue: number[], cap: number): number {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  if ((k + 1) * W1 > countFwdHolder.buf.length) countFwdHolder.buf = new Float64Array((k + 1) * W1);
  const fwd = countFwdHolder.buf;
  let filled = 0;
  for (let i = 0; i <= L; i++) {
    if (i > 0 && line[i - 1] === FILLED) filled++;
    fwd[i] = filled === 0 ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 0; i <= L; i++) {
      let c = 0;
      if (i > 0 && line[i - 1] !== FILLED) c += fwd[j * W1 + i - 1]!;
      const s = i - len;
      if (s >= 0) {
        let ok = true;
        for (let t = s; t < i; t++) if (line[t] === EMPTY) { ok = false; break; }
        if (ok) {
          if (j === 1) c += fwd[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) c += fwd[(j - 1) * W1 + s - 1]!;
        }
      }
      fwd[j * W1 + i] = Math.min(c, cap + 1);
    }
  }
  return fwd[k * W1 + L]!;
}

/** Every placement of a line consistent with its known cells (up to limit). */
function enumPlacements(line: Int8Array, clue: number[], limit: number): Int8Array[] {
  const L = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L);
  function rec(j: number, pos: number): void {
    if (out.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j]!;
    for (let s = pos; s + len <= L; s++) {
      if (out.length >= limit) return;
      let ok = true;
      for (let t = pos; t < s; t++) if (line[t] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let t = s; t < s + len; t++) if (line[t] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      const after = s + len;
      if (j < k - 1) {
        if (after >= L) break;
        if (line[after] === FILLED) continue;
      }
      for (let t = s; t < s + len; t++) cur[t] = 1;
      rec(j + 1, j === k - 1 ? after : after + 1);
      for (let t = s; t < s + len; t++) cur[t] = 0;
      if (line[s] === FILLED) break;
    }
  }
  rec(0, 0);
  return out;
}

/**
 * Depth-first search over a partially solved grid. At each node the grid is
 * line-solved to a fixed point (only the dirty lines are re-solved, so a
 * node stays cheap); then the most constrained line is branched on: every
 * placement is tried in turn when there are few of them, otherwise a single
 * cell of that line is tried both ways. Nodes are counted, never timed.
 *
 * `dirtyRows`/`dirtyCols` name the lines that may have changed since the
 * parent's fixed point (null = all of them, for the root call).
 */
function dfs(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: { nodes: number },
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): Int8Array | null {
  const { width: W, height: H } = puzzle;
  if (++budget.nodes > DFS_NODE_BUDGET) return null;
  const r = lineSolve(puzzle, grid, Infinity, dirtyRows, dirtyCols);
  if (r.status === 'contradiction') return null;
  if (r.status === 'solved') return grid;
  // Candidate lines, fewest unknown cells first (cheap scan, no DP yet).
  // Only the first few are ever counted: the most constrained line is the
  // one to branch on, and a line with a huge placement count is no use.
  const cands: { isRow: boolean; idx: number; unk: number }[] = [];
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ isRow: true, idx: y, unk });
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ isRow: false, idx: x, unk });
  }
  cands.sort((a, b) => a.unk - b.unk);
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  let best: { isRow: boolean; idx: number; count: number } | null = null;
  for (let ci = 0; ci < cands.length && ci < 6; ci++) {
    const c = cands[ci]!;
    let buf: Int8Array;
    let clue: number[];
    if (c.isRow) {
      buf = rowBuf;
      for (let x = 0; x < W; x++) buf[x] = grid[c.idx * W + x]!;
      clue = puzzle.rows[c.idx]!;
    } else {
      buf = colBuf;
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + c.idx]!;
      clue = puzzle.cols[c.idx]!;
    }
    const n = countPlacements(buf, clue, PLACEMENT_CAP);
    if (n === 0) return null; // no placement fits: contradiction
    if (n <= PLACEMENT_CAP) {
      best = { isRow: c.isRow, idx: c.idx, count: n };
      break;
    }
  }
  const first = cands[0]!;
  if (!best) {
    // No line with a countable few placements: branch on one cell of the
    // most constrained line.
    let cell = -1;
    if (first.isRow) {
      for (let x = 0; x < W; x++) if (grid[first.idx * W + x] === UNKNOWN) { cell = first.idx * W + x; break; }
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + first.idx] === UNKNOWN) { cell = y * W + first.idx; break; }
    }
    if (cell < 0) return null;
    const cy = (cell / W) | 0;
    const cx = cell % W;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[cy] = 1;
      dc[cx] = 1;
      const s = dfs(puzzle, g, budget, dr, dc);
      if (s) return s;
      if (budget.nodes > DFS_NODE_BUDGET) return null;
    }
    return null;
  }
  // Branch on every placement of the chosen line.
  let lineBuf: Int8Array;
  let clue: number[];
  if (best.isRow) {
    lineBuf = new Int8Array(W);
    for (let x = 0; x < W; x++) lineBuf[x] = grid[best.idx * W + x]!;
    clue = puzzle.rows[best.idx]!;
  } else {
    lineBuf = new Int8Array(H);
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + best.idx]!;
    clue = puzzle.cols[best.idx]!;
  }
  const placements = enumPlacements(lineBuf, clue, PLACEMENT_CAP);
  for (const pl of placements) {
    const g = grid.slice();
    let dr: Uint8Array;
    let dc: Uint8Array;
    if (best.isRow) {
      for (let x = 0; x < W; x++) g[best.idx * W + x] = pl[x]! ? FILLED : EMPTY;
      dr = new Uint8Array(H);
      dc = new Uint8Array(W).fill(1);
      dr[best.idx] = 1;
    } else {
      for (let y = 0; y < H; y++) g[y * W + best.idx] = pl[y]! ? FILLED : EMPTY;
      dr = new Uint8Array(H).fill(1);
      dc = new Uint8Array(W);
      dc[best.idx] = 1;
    }
    const s = dfs(puzzle, g, budget, dr, dc);
    if (s) return s;
    if (budget.nodes > DFS_NODE_BUDGET) return null;
  }
  return null;
}

/** Solve one puzzle: probe first, then search. Always returns a grid. */
function solvePuzzle(puzzle: Puzzle): { grid: Int8Array; solved: boolean } {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const pr = probe(puzzle, grid, PROBE_BUDGET);
  if (pr.status === 'solved') return { grid, solved: true };
  if (pr.status === 'contradiction') return { grid, solved: false };
  // With this many cells still unknown, probing settled almost nothing
  // and the search below cannot finish the puzzle inside its node budget;
  // answer the partial grid instead of burning the shared wall-clock
  // budget on it. Puzzles probing nearly settled (few unknowns left) do
  // reach the search, which finishes them in a handful of nodes.
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  if (unknown > 300) return { grid, solved: false };
  const budget = { nodes: 0 };
  const sol = dfs(puzzle, grid, budget);
  if (sol) return { grid: sol, solved: true };
  // Unfinished: answer with the partial grid, unknowns written empty.
  // It is a valid format (0 points) and keeps the instance answered.
  return { grid, solved: false };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
