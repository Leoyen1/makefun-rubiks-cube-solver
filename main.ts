// A fresh two-phase (Kociemba) Rubik's cube solver, written for
// make.fun rubiks-cube-solver-01-run-20261206.
// Node 22, erasable TypeScript only, Node built-ins only.
// Deterministic: every search is bounded by a fixed node budget, never the clock.
//
// Method: the cube is tracked in six coordinates. Phase 1 drives corner
// orientation (twist), edge orientation (flip) and the middle-slice edge
// positions (slice) to solved; phase 2 then solves corner permutation (cp),
// the U/D edge permutation (ep) and the middle-slice permutation (slice2)
// with the ten moves that keep phase 1 solved. All move tables and pruning
// tables are generated at runtime at startup (the repository is capped at
// 1 MiB, so no tables are shipped), then reused for all ten cubes. Phase 1
// enumerates several solutions and phase 2 is tried on each, keeping the
// shortest total.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

// ---------- Cube model ----------
// Corners: URF UFL ULB UBR DFR DLF DBL DRB (0..7).
// Edges: UR UF UL UB DR DF DL DB FR FL BL BR (0..11).
// A move is face*3 + power; faces U R F D L B; power 0 a clockwise quarter
// turn, 1 a half turn, 2 a counter-clockwise quarter turn.
// The six face turns are the cube's move definitions (the same ones the kit's
// generator and checker use).
const BASIC_CP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const BASIC_CO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASIC_EP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const BASIC_EO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];
const FACES = 'URFDLB';
// Facelet indices of each corner / edge (Kociemba facelet order U R F D L B).
const CORNER_FACELET: number[][] = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET: number[][] = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR: string[] = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR: string[] = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// A cube state is 40 bytes: cp[0..7], co[8..15], ep[16..27], eo[28..39].
const TMP = new Int8Array(40);

function applyQuarter(st: Int8Array, f: number): void {
  const bcp = BASIC_CP[f];
  const bco = BASIC_CO[f];
  const bep = BASIC_EP[f];
  const beo = BASIC_EO[f];
  for (let i = 0; i < 8; i++) {
    TMP[i] = st[bcp[i]];
    TMP[8 + i] = (st[8 + bcp[i]] + bco[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    TMP[16 + i] = st[16 + bep[i]];
    TMP[28 + i] = (st[28 + bep[i]] + beo[i]) % 2;
  }
  st.set(TMP);
}

function applyMove(st: Int8Array, m: number): void {
  const f = (m / 3) | 0;
  const n = (m % 3) + 1;
  for (let k = 0; k < n; k++) applyQuarter(st, f);
}

function fromFacelets(s: string): Int8Array | null {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const st = new Int8Array(40);
  for (let i = 0; i < 8; i++) st[i] = i;
  for (let i = 0; i < 12; i++) st[16 + i] = i;
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const first = s[CORNER_FACELET[i][ori]];
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    let j = -1;
    for (let k = 0; k < 8; k++) {
      if (CORNER_COLOR[k][0] === first && CORNER_COLOR[k][1] === col1 && CORNER_COLOR[k][2] === col2) { j = k; break; }
    }
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    st[i] = j;
    st[8 + i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = -1;
    let o = 0;
    for (let k = 0; k < 12; k++) {
      if (EDGE_COLOR[k][0] === a && EDGE_COLOR[k][1] === b) { j = k; o = 0; break; }
    }
    if (j < 0) {
      for (let k = 0; k < 12; k++) {
        if (EDGE_COLOR[k][0] === b && EDGE_COLOR[k][1] === a) { j = k; o = 1; break; }
      }
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    st[16 + i] = j;
    st[28 + i] = o;
  }
  return st;
}

// ---------- Coordinates ----------
// twist: corner orientation, 3^7 = 2187. flip: edge orientation, 2^11 = 2048.
// slice: the positions of the four middle-slice edges (pieces 8..11),
//   C(12,4) = 495; the solved cube has them at positions {8,9,10,11}, index 494.
// cp: corner permutation, 8! = 40320. ep: permutation of the eight U/D edges, 40320.
// slice2: permutation of the four middle-slice edges among their positions, 4! = 24.
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const CNK: number[][] = [];
for (let n = 0; n <= 12; n++) {
  CNK.push(new Array(13).fill(0));
  CNK[n][0] = 1;
  if (n > 0) {
    CNK[n][n] = 1;
    for (let k = 1; k < n; k++) CNK[n][k] = CNK[n - 1][k - 1] + CNK[n - 1][k];
  }
}
const SLICE_SOLVED = CNK[8][1] + CNK[9][2] + CNK[10][3] + CNK[11][4]; // 494

function twistOf(st: Int8Array): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + st[8 + i];
  return t;
}
function flipOf(st: Int8Array): number {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + st[28 + i];
  return f;
}
function sliceOf(st: Int8Array): number {
  const a: number[] = [];
  for (let p = 0; p < 12; p++) if (st[16 + p] >= 8) a.push(p);
  return CNK[a[0]][1] + CNK[a[1]][2] + CNK[a[2]][3] + CNK[a[3]][4];
}
function permIndex(p: number[], n: number): number {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    idx = idx * (n - i) + c;
  }
  return idx;
}
function cpOf(st: Int8Array): number {
  const p: number[] = [];
  for (let i = 0; i < 8; i++) p.push(st[i]);
  return permIndex(p, 8);
}
function epOf(st: Int8Array): number {
  const p: number[] = [];
  for (let i = 0; i < 8; i++) p.push(st[16 + i]);
  return permIndex(p, 8);
}
function slice2Of(st: Int8Array): number {
  const p: number[] = [];
  for (let i = 0; i < 4; i++) p.push(st[24 + i] - 8);
  return permIndex(p, 4);
}
function permFromIndex(idx: number, n: number, out: number[]): void {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const c = Math.floor(idx / f);
    idx -= c * f;
    out[i] = avail.splice(c, 1)[0];
  }
}
function combFromIndex(idx: number, out: number[]): void {
  let rem = idx;
  for (let k = 3; k >= 0; k--) {
    let a = k;
    while (CNK[a + 1][k + 1] <= rem) a++;
    out[k] = a;
    rem -= CNK[a][k + 1];
  }
}

// ---------- Move tables (generated at runtime) ----------
const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;
const N_CP = 40320;
const N_EP = 40320;
const N_SLICE2 = 24;
// Phase-2 moves: U, U2, U', D, D2, D', R2, L2, F2, B2. They keep every edge
// oriented and the middle-slice edges in the middle slice.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const P2_SET = new Set<number>(P2_MOVES);
const ALL_MOVES: number[] = [];
for (let m = 0; m < 18; m++) ALL_MOVES.push(m);

let twistMove = new Uint16Array(0);
let flipMove = new Uint16Array(0);
let sliceMove = new Uint16Array(0);
let cpMove = new Uint16Array(0);
let epMove = new Uint16Array(0);
let slice2Move = new Uint16Array(0);
let twistPrun = new Int8Array(0);
let flipPrun = new Int8Array(0);
let slicePrun = new Int8Array(0);
let cpPrun = new Int8Array(0);
let epPrun = new Int8Array(0);
let slice2Prun = new Int8Array(0);
// Combined phase-1 pruning table: the depth of the (corner orientation,
// edge orientation) pair. It is far tighter than the single coordinates and
// keeps phase-1 search trees small.
let twistFlipPrun = new Int8Array(0);
let cpSlice2Prun = new Int8Array(0);
let epSlice2Prun = new Int8Array(0);

// Position map of a move: applying it sends the cubie at position pos[i] to
// position i. Composing a face's quarter-turn map (power+1) times gives the map.
function composePosMap(base: number[], n: number, times: number): number[] {
  let pos: number[] = [];
  for (let i = 0; i < n; i++) pos.push(i);
  for (let k = 0; k < times; k++) {
    const np: number[] = new Array(n);
    for (let i = 0; i < n; i++) np[i] = pos[base[i]];
    pos = np;
  }
  return pos;
}
const CP_POS: number[][] = [];
const EP_POS8: number[][] = new Array(18);
const S2_POS: number[][] = new Array(18);
for (let m = 0; m < 18; m++) {
  const f = (m / 3) | 0;
  const times = (m % 3) + 1;
  CP_POS.push(composePosMap(BASIC_CP[f], 8, times));
  if (P2_SET.has(m)) {
    const full = composePosMap(BASIC_EP[f], 12, times);
    EP_POS8[m] = full.slice(0, 8);
    S2_POS[m] = [full[8] - 8, full[9] - 8, full[10] - 8, full[11] - 8];
  }
}

function setIdentity(st: Int8Array): void {
  for (let i = 0; i < 8; i++) { st[i] = i; st[8 + i] = 0; }
  for (let i = 0; i < 12; i++) { st[16 + i] = i; st[28 + i] = 0; }
}
function setTwist(st: Int8Array, t: number): void {
  setIdentity(st);
  let s = 0;
  for (let i = 6; i >= 0; i--) {
    const d = t % 3;
    t = (t / 3) | 0;
    st[8 + i] = d;
    s += d;
  }
  st[15] = (3 - (s % 3)) % 3;
}
function setFlip(st: Int8Array, f: number): void {
  setIdentity(st);
  let s = 0;
  for (let i = 10; i >= 0; i--) {
    const b = f & 1;
    st[28 + i] = b;
    s += b;
    f >>= 1;
  }
  st[39] = s % 2; // eo[11]: the twelfth edge's orientation is fixed by parity
}
function setSlice(st: Int8Array, v: number): void {
  setIdentity(st);
  const a = [0, 0, 0, 0];
  combFromIndex(v, a);
  const posSet = new Set<number>(a);
  const restPos: number[] = [];
  for (let p = 0; p < 12; p++) if (!posSet.has(p)) restPos.push(p);
  for (let i = 0; i < 4; i++) st[16 + a[i]] = 8 + i;
  for (let i = 0; i < 8; i++) st[16 + restPos[i]] = i;
}

function buildMoveTables(): void {
  twistMove = new Uint16Array(N_TWIST * 18);
  flipMove = new Uint16Array(N_FLIP * 18);
  sliceMove = new Uint16Array(N_SLICE * 18);
  cpMove = new Uint16Array(N_CP * 18);
  epMove = new Uint16Array(N_EP * 18);
  slice2Move = new Uint16Array(N_SLICE2 * 18);
  const st = new Int8Array(40);
  const wk = new Int8Array(40);
  for (let t = 0; t < N_TWIST; t++) {
    setTwist(st, t);
    for (let m = 0; m < 18; m++) {
      wk.set(st);
      applyMove(wk, m);
      twistMove[t * 18 + m] = twistOf(wk);
    }
  }
  for (let f = 0; f < N_FLIP; f++) {
    setFlip(st, f);
    for (let m = 0; m < 18; m++) {
      wk.set(st);
      applyMove(wk, m);
      flipMove[f * 18 + m] = flipOf(wk);
    }
  }
  for (let s = 0; s < N_SLICE; s++) {
    setSlice(st, s);
    for (let m = 0; m < 18; m++) {
      wk.set(st);
      applyMove(wk, m);
      sliceMove[s * 18 + m] = sliceOf(wk);
    }
  }
  // Corner permutation: the new arrangement depends only on the old one.
  for (let p = 0; p < N_CP; p++) {
    const perm = [0, 0, 0, 0, 0, 0, 0, 0];
    permFromIndex(p, 8, perm);
    for (let m = 0; m < 18; m++) {
      const pos = CP_POS[m];
      const np = [0, 0, 0, 0, 0, 0, 0, 0];
      for (let i = 0; i < 8; i++) np[i] = perm[pos[i]];
      cpMove[p * 18 + m] = permIndex(np, 8);
    }
  }
  // U/D edge permutation and middle-slice permutation: only phase-2 moves
  // keep the two edge groups apart, so only those are tabulated.
  for (let e = 0; e < N_EP; e++) {
    const perm = [0, 0, 0, 0, 0, 0, 0, 0];
    permFromIndex(e, 8, perm);
    for (const m of P2_MOVES) {
      const pos = EP_POS8[m];
      const np = [0, 0, 0, 0, 0, 0, 0, 0];
      for (let i = 0; i < 8; i++) np[i] = perm[pos[i]];
      epMove[e * 18 + m] = permIndex(np, 8);
    }
  }
  for (let q = 0; q < N_SLICE2; q++) {
    const perm = [0, 0, 0, 0];
    permFromIndex(q, 4, perm);
    for (const m of P2_MOVES) {
      const pos = S2_POS[m];
      const np = [perm[pos[0]], perm[pos[1]], perm[pos[2]], perm[pos[3]]];
      slice2Move[q * 18 + m] = permIndex(np, 4);
    }
  }
}

// ---------- Pruning tables (breadth-first search from the goal) ----------
function buildPrune(moveTab: Uint16Array, size: number, goal: number, moves: number[]): Int8Array {
  const prun = new Int8Array(size).fill(-1);
  prun[goal] = 0;
  const queue: number[] = [goal];
  let head = 0;
  let depth = 0;
  while (head < queue.length) {
    depth++;
    const levelEnd = queue.length;
    while (head < levelEnd) {
      const cur = queue[head++];
      for (const m of moves) {
        const nxt = moveTab[cur * 18 + m];
        if (prun[nxt] < 0) {
          prun[nxt] = depth;
          queue.push(nxt);
        }
      }
    }
  }
  return prun;
}

function buildTables(): void {
  buildMoveTables();
  twistPrun = buildPrune(twistMove, N_TWIST, 0, ALL_MOVES);
  flipPrun = buildPrune(flipMove, N_FLIP, 0, ALL_MOVES);
  slicePrun = buildPrune(sliceMove, N_SLICE, SLICE_SOLVED, ALL_MOVES);
  cpPrun = buildPrune(cpMove, N_CP, 0, P2_MOVES);
  epPrun = buildPrune(epMove, N_EP, 0, P2_MOVES);
  slice2Prun = buildPrune(slice2Move, N_SLICE2, 0, P2_MOVES);
  twistFlipPrun = buildPrune2(twistMove, N_TWIST, flipMove, N_FLIP, 0, 0, ALL_MOVES);
  cpSlice2Prun = buildPrune2(cpMove, N_CP, slice2Move, N_SLICE2, 0, 0, P2_MOVES);
  epSlice2Prun = buildPrune2(epMove, N_EP, slice2Move, N_SLICE2, 0, 0, P2_MOVES);
}

// Breadth-first search over a pair of coordinates: the combined index is
// a * sizeB + b, and each move advances both coordinates through their tables.
function buildPrune2(moveTabA: Uint16Array, sizeA: number, moveTabB: Uint16Array, sizeB: number, goalA: number, goalB: number, moves: number[]): Int8Array {
  const size = sizeA * sizeB;
  const prun = new Int8Array(size).fill(-1);
  const goal = goalA * sizeB + goalB;
  prun[goal] = 0;
  const queue: number[] = [goal];
  let head = 0;
  let depth = 0;
  while (head < queue.length) {
    depth++;
    const levelEnd = queue.length;
    while (head < levelEnd) {
      const cur = queue[head++];
      const a = (cur / sizeB) | 0;
      const b = cur - a * sizeB;
      for (const m of moves) {
        const nxt = moveTabA[a * 18 + m] * sizeB + moveTabB[b * 18 + m];
        if (prun[nxt] < 0) {
          prun[nxt] = depth;
          queue.push(nxt);
        }
      }
    }
  }
  return prun;
}

// ---------- Search ----------
// Budgets are counted in nodes, never in wall-clock time, so two executions
// of the same input write identical bytes.
const TARGET_LEN = 18; // stop improving a cube once a solution this short is found
const NODE_BUDGET = 20000000; // per cube, for the main search
const MAX_P1 = 100; // phase-1 solutions collected per depth
const MAX_CANDS = 300; // phase-1 candidates kept per cube
const ENUM_NODE_CAP = 3000000; // nodes spent enumerating phase-1 solutions per depth
const P2_NODE_CAP = 1000000; // nodes spent on one candidate's phase-2 search

let nodesUsed = 0;
let nodeLimit = 0;
let budgetOut = false;
let stopEnum = false;
let p1Cap = 0; // absolute nodesUsed value at which phase-1 enumeration stops (0 = none)
let p2Cap = 0; // absolute nodesUsed value at which the current phase-2 attempt stops (0 = none)
let p2CapHit = false;
let maxP1 = MAX_P1;

const p1Path: number[] = new Array(24).fill(-1);
let p1Solutions: number[][] = [];
const p2Path: number[] = new Array(24).fill(-1);
let p2Found: number[] | null = null;

// Iterative-deepening depth-first search of phase 1. Collects up to maxP1
// solutions of exactly maxDepth moves.
function dfsP1(tw: number, fl: number, sl: number, depth: number, maxDepth: number, prevFace: number): void {
  if (stopEnum || budgetOut) return;
  nodesUsed++;
  if (nodesUsed >= nodeLimit) { budgetOut = true; return; }
  if (p1Cap > 0 && nodesUsed >= p1Cap) { stopEnum = true; return; }
  const h = h1(tw, fl, sl);
  if (depth + h > maxDepth) return;
  if (depth === maxDepth) {
    if (tw === 0 && fl === 0 && sl === SLICE_SOLVED) {
      p1Solutions.push(p1Path.slice(0, depth));
      if (p1Solutions.length >= maxP1) stopEnum = true;
    }
    return;
  }
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === prevFace) continue; // two same-face moves in a row always merge
    p1Path[depth] = m;
    dfsP1(twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m], depth + 1, maxDepth, f);
    if (stopEnum || budgetOut) return;
  }
}

// Phase-1 lower bound: the deeper of the combined orientation depth and the slice depth.
function h1(tw: number, fl: number, sl: number): number {
  const a = twistFlipPrun[tw * 2048 + fl];
  const b = slicePrun[sl];
  return a > b ? a : b;
}

// Phase-2 lower bound: the deeper of the two combined pruning tables. It
// dominates the single-coordinate bounds.
function h2(cp: number, ep: number, s2: number): number {
  const a = cpSlice2Prun[cp * 24 + s2];
  const b = epSlice2Prun[ep * 24 + s2];
  return a > b ? a : b;
}

// Iterative-deepening depth-first search of phase 2. Returns true with
// p2Found set when a solution of exactly maxDepth moves exists.
function dfsP2(cp: number, ep: number, s2: number, depth: number, maxDepth: number, prevFace: number): boolean {
  if (budgetOut) return false;
  nodesUsed++;
  if (nodesUsed >= nodeLimit) { budgetOut = true; return false; }
  if (p2Cap > 0 && nodesUsed >= p2Cap) { p2CapHit = true; return false; }
  const h = h2(cp, ep, s2);
  if (depth + h > maxDepth) return false;
  if (depth === maxDepth) {
    if (cp === 0 && ep === 0 && s2 === 0) {
      p2Found = p2Path.slice(0, depth);
      return true;
    }
    return false;
  }
  for (const m of P2_MOVES) {
    const f = (m / 3) | 0;
    if (f === prevFace) continue;
    p2Path[depth] = m;
    if (dfsP2(cpMove[cp * 18 + m], epMove[ep * 18 + m], slice2Move[s2 * 18 + m], depth + 1, maxDepth, f)) return true;
    if (budgetOut) return false;
  }
  return false;
}

// Fallback: first phase-1 solution, then first phase-2 solution, increasing
// depths. Used only if the main search found nothing (it should not happen).
function solveFirst(st: Int8Array, tw0: number, fl0: number, sl0: number, lb1: number): number[] {
  nodesUsed = 0;
  nodeLimit = 4000000;
  budgetOut = false;
  maxP1 = 1;
  p1Cap = 0;
  p2Cap = 0;
  p2CapHit = false;
  const wk = new Int8Array(40);
  for (let d1 = lb1; d1 <= 16 && !budgetOut; d1++) {
    p1Solutions = [];
    stopEnum = false;
    maxP1 = 1;
    p1Cap = 0;
    dfsP1(tw0, fl0, sl0, 0, d1, -1);
    if (p1Solutions.length === 0) continue;
    const p1 = p1Solutions[0];
    wk.set(st);
    for (const m of p1) applyMove(wk, m);
    const cp = cpOf(wk);
    const ep = epOf(wk);
    const s2 = slice2Of(wk);
    const h = h2(cp, ep, s2);
    for (let d2 = h; d2 <= 18; d2++) {
      p2Found = null;
      if (dfsP2(cp, ep, s2, 0, d2, -1)) return [...p1, ...p2Found];
      if (budgetOut) break;
    }
  }
  throw new Error('no solution found');
}

function solveCube(st: Int8Array): number[] {
  const tw0 = twistOf(st);
  const fl0 = flipOf(st);
  const sl0 = sliceOf(st);
  const lb1 = h1(tw0, fl0, sl0);
  nodesUsed = 0;
  nodeLimit = NODE_BUDGET;
  budgetOut = false;
  // Phase A: enumerate phase-1 solutions once, at increasing depths, and
  // cache them with their phase-2 coordinates. Enumerating is done a single
  // time; the caps below only change how deep phase 2 is tried.
  const wk = new Int8Array(40);
  const allCands: { p1: number[]; d1: number; cp: number; ep: number; s2: number; h2: number }[] = [];
  let firstD1 = -1;
  for (let d1 = lb1; d1 <= 14 && !budgetOut; d1++) {
    if (firstD1 >= 0 && d1 > firstD1 + 4) break;
    if (allCands.length >= MAX_CANDS) break;
    p1Solutions = [];
    stopEnum = false;
    maxP1 = MAX_P1;
    p1Cap = nodesUsed + ENUM_NODE_CAP;
    dfsP1(tw0, fl0, sl0, 0, d1, -1);
    p1Cap = 0;
    if (p1Solutions.length === 0) continue; // no phase-1 solution this deep; deepen
    if (firstD1 < 0) firstD1 = d1;
    for (const p1 of p1Solutions) {
      wk.set(st);
      for (const m of p1) applyMove(wk, m);
      const cp = cpOf(wk);
      const ep = epOf(wk);
      const s2 = slice2Of(wk);
      allCands.push({ p1, d1, cp, ep, s2, h2: h2(cp, ep, s2) });
    }
  }
  // Phase B: try phase 2 on the candidates, lowest total lower bound first.
  // Aim first for a total that beats the baseline comfortably; relax the cap
  // only if no solution within it is found. A per-candidate node cap stops a
  // poor candidate from burning the budget on a deep phase-2 search.
  allCands.sort((a, b) => (a.d1 + a.h2) - (b.d1 + b.h2));
  let bestLen = 100;
  let bestMoves: number[] | null = null;
  for (const capTotal of [21, 24, 30]) {
    if (bestMoves !== null || budgetOut) break;
    for (const c of allCands) {
      if (budgetOut || bestLen <= TARGET_LEN) break;
      const maxD2 = Math.min(bestLen - c.d1 - 1, capTotal - c.d1);
      if (c.h2 > maxD2) continue;
      const p2Start = nodesUsed;
      p2CapHit = false;
      p2Cap = p2Start + P2_NODE_CAP;
      for (let d2 = c.h2; d2 <= maxD2; d2++) {
        p2Found = null;
        if (dfsP2(c.cp, c.ep, c.s2, 0, d2, -1)) {
          bestLen = c.d1 + d2;
          bestMoves = [...c.p1, ...p2Found];
          break;
        }
        if (budgetOut || p2CapHit) break;
      }
      p2Cap = 0;
    }
  }
  if (bestMoves !== null) return bestMoves;
  // Last resort: first phase-1 solution and its phase 2, uncapped depth.
  return solveFirst(st, tw0, fl0, sl0, lb1);
}

// ---------- Entry point ----------
function moveName(m: number): string {
  return FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
}

function main(): void {
  buildTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const st = fromFacelets(facelets);
    if (st === null) throw new Error(`${id}/cube.txt names no cube`);
    const moves = solveCube(st);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  }
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) main();

// Exports for local testing only; the grader runs this file as a program.
export {
  applyMove, fromFacelets, twistOf, flipOf, sliceOf, cpOf, epOf, slice2Of,
  buildTables, SLICE_SOLVED, solveCube,
  twistMove, flipMove, sliceMove, cpMove, epMove, slice2Move,
  twistPrun, flipPrun, slicePrun, cpPrun, epPrun, slice2Prun,
  cpSlice2Prun, epSlice2Prun, twistFlipPrun,
};
export function getNodesUsed(): number { return nodesUsed; }
export function getBudgetOut(): boolean { return budgetOut; }
