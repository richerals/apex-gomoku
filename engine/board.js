(function (root) {
'use strict';

const Patterns = typeof require === 'function'
  ? require('./patterns')
  : root.GomokuPatterns;

const {
  PAT,
  COMBO,
  PAT_TYPE,
  PAT_SCORE,
  PAT_WIN_MASK,
  PAT_DEF_MASK,
  PAT_WIN_OFF1,
  PAT_WIN_OFF2,
  PAT_STRENGTH,
} = Patterns;

const EMPTY = 0;
const BLACK = 1;
const WHITE = 2;
const WALL = 3;
const PAD = 5; // Sentinel border thickness on every side

// Deterministic PRNG for Zobrist hashing (mulberry32)
function createPRNG(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  };
}

// Compute combined combo flags and cell score from the 4 direction patterns
function computeCellScoreAndCombo(p0, p1, p2, p3, s0, s1, s2, s3) {
  let cFive = 0, cOpen4 = 0, cFour = 0, cOpen3 = 0, cSleep3 = 0, cOpen2 = 0, cSleep2 = 0;
  const arr = [p0, p1, p2, p3];
  for (let i = 0; i < 4; i++) {
    const p = arr[i];
    if (p === PAT.FIVE) cFive++;
    else if (p === PAT.OPEN_FOUR) cOpen4++;
    else if (p === PAT.FOUR) cFour++;
    else if (p === PAT.OPEN_THREE) cOpen3++;
    else if (p === PAT.SLEEP_THREE) cSleep3++;
    else if (p === PAT.OPEN_TWO) cOpen2++;
    else if (p === PAT.SLEEP_TWO) cSleep2++;
  }

  let combo = 0;
  let score = s0 + s1 + s2 + s3;

  if (cFive > 0) {
    combo |= COMBO.FIVE;
    score = 1000000;
    return { score, combo, posScore: 0 };
  }
  if (cOpen4 > 0) {
    combo |= COMBO.OPEN_FOUR;
    score += 20000;
  }
  if (cFour >= 2) {
    combo |= COMBO.DOUBLE_FOUR | COMBO.FOUR;
    score += 19000;
  } else if (cFour === 1 && cOpen3 >= 1) {
    combo |= COMBO.FOUR_THREE | COMBO.FOUR | COMBO.OPEN_THREE;
    score += 17000;
  } else if (cFour === 1) {
    combo |= COMBO.FOUR;
    if (cSleep3 >= 1) score += 450;
    if (cOpen2 >= 1) score += 160 * cOpen2;
  }

  if (cOpen3 >= 2) {
    combo |= COMBO.DOUBLE_THREE | COMBO.OPEN_THREE;
    score += 6500;
  } else if (cOpen3 === 1) {
    combo |= COMBO.OPEN_THREE;
    if (cSleep3 >= 1) score += 520;
    if (cOpen2 >= 1) score += 180 * cOpen2;
  }

  if (cSleep3 > 0) {
    combo |= COMBO.SLEEP_THREE;
    if (cSleep3 >= 2) score += 260;
    if (cOpen2 >= 1) score += 90 * cOpen2;
  }
  if (cOpen2 > 0) {
    combo |= COMBO.OPEN_TWO;
    if (cOpen2 >= 2) score += 110 * (cOpen2 - 1);
  }

  // Smooth positional score for incremental scoreSum (caps kill-combo spikes
  // so fiveCnt / open4Cnt / dbl4Cnt / four3Cnt control tactical eval cleanly!)
  const posScore = score > 2400 ? 2400 : score;
  return { score, combo, posScore };
}

class GomokuBoard {
  constructor(size = 15, rule = 'freestyle') {
    this.size = size;
    this.rule = rule; // 'freestyle' or 'exact5'
    this.exact5 = rule === 'exact5';
    this.stride = size + PAD * 2;
    this.totalCells = this.stride * this.stride;

    // Padded flat board
    this.grid = new Int8Array(this.totalCells);
    this.grid.fill(WALL);

    // List of valid board coordinates
    this.cells = new Int16Array(size * size);
    this.centerBonus = new Int16Array(this.totalCells);
    const half = (size - 1) / 2;
    let idx = 0;
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        const pos = (r + PAD) * this.stride + (c + PAD);
        this.grid[pos] = EMPTY;
        this.cells[idx++] = pos;
        const dr = Math.abs(r - half);
        const dc = Math.abs(c - half);
        const maxD = dr > dc ? dr : dc;
        this.centerBonus[pos] = Math.round((half - maxD) * 4 + (half * 1.42 - Math.hypot(dr, dc)) * 2);
      }
    }

    // 4 direction strides: horizontal, vertical, main diag, anti diag
    this.dirs = new Int16Array([
      1,
      this.stride,
      this.stride + 1,
      this.stride - 1,
    ]);

    // Precomputed relative offset tables for each direction (-4..+4)
    this.dirOffsets = [
      new Int16Array(9),
      new Int16Array(9),
      new Int16Array(9),
      new Int16Array(9),
    ];
    for (let d = 0; d < 4; d++) {
      for (let k = -4; k <= 4; k++) {
        this.dirOffsets[d][k + 4] = k * this.dirs[d];
      }
    }

    // Chebyshev distance-2 neighbor offsets (24 cells)
    const nearList = [];
    for (let dr = -2; dr <= 2; dr++) {
      for (let dc = -2; dc <= 2; dc++) {
        if (dr === 0 && dc === 0) continue;
        nearList.push(dr * this.stride + dc);
      }
    }
    this.nearOffsets = new Int16Array(nearList);

    // Relative cell state mapping tables
    this.relB = new Uint8Array([0, 1, 2, 2]); // EMPTY->0, BLACK->1, WHITE->2, WALL->2
    this.relW = new Uint8Array([0, 2, 1, 2]); // EMPTY->0, BLACK->2, WHITE->1, WALL->2

    // Zobrist hash tables (64-bit split into two 32-bit unsigned ints)
    const rng = createPRNG(0x9E3779B9);
    this.zob1 = [null, new Uint32Array(this.totalCells), new Uint32Array(this.totalCells)];
    this.zob2 = [null, new Uint32Array(this.totalCells), new Uint32Array(this.totalCells)];
    for (let s = 1; s <= 2; s++) {
      for (let i = 0; i < this.totalCells; i++) {
        this.zob1[s][i] = rng();
        this.zob2[s][i] = rng();
      }
    }
    this.zobTurn1 = rng();
    this.zobTurn2 = rng();
    this.h1 = 0;
    this.h2 = 0;

    // Incremental pattern & score arrays
    this.patB = new Uint8Array(this.totalCells * 4);
    this.patW = new Uint8Array(this.totalCells * 4);
    this.codeB = new Uint16Array(this.totalCells * 4);
    this.codeW = new Uint16Array(this.totalCells * 4);
    this.pScoreB = new Int32Array(this.totalCells * 4);
    this.pScoreW = new Int32Array(this.totalCells * 4);
    this.scoreB = new Int32Array(this.totalCells);
    this.scoreW = new Int32Array(this.totalCells);
    this.posScoreB = new Int32Array(this.totalCells);
    this.posScoreW = new Int32Array(this.totalCells);
    this.comboB = new Uint16Array(this.totalCells);
    this.comboW = new Uint16Array(this.totalCells);
    this.near = new Int16Array(this.totalCells);

    // Global incremental counters indexed by side (1 = BLACK, 2 = WHITE)
    this.scoreSum = new Int32Array(3);
    this.fiveCnt = new Int16Array(3);
    this.open4Cnt = new Int16Array(3);
    this.dbl4Cnt = new Int16Array(3);
    this.four3Cnt = new Int16Array(3);
    this.dbl3Cnt = new Int16Array(3);
    this.fourCnt = new Int16Array(3);
    this.open3Cnt = new Int16Array(3);
    this.sleep3Cnt = new Int16Array(3);
    this.open2Cnt = new Int16Array(3);

    // Move history
    this.history = new Int16Array(size * size + 16);
    this.moveCount = 0;
    this.turn = BLACK;
    this.winner = 0; // 0 none, 1 black, 2 white, 3 draw
    this.winLine = null;

    // Initialize pattern tables for the empty board (once)
    this._recomputeAllPatterns();
  }

  reset() {
    for (let i = 0; i < this.cells.length; i++) {
      this.grid[this.cells[i]] = EMPTY;
    }
    this.patB.fill(0);
    this.patW.fill(0);
    this.codeB.fill(0);
    this.codeW.fill(0);
    this.pScoreB.fill(0);
    this.pScoreW.fill(0);
    this.scoreB.fill(0);
    this.scoreW.fill(0);
    this.posScoreB.fill(0);
    this.posScoreW.fill(0);
    this.comboB.fill(0);
    this.comboW.fill(0);
    this.near.fill(0);
    this.scoreSum.fill(0);
    this.fiveCnt.fill(0);
    this.open4Cnt.fill(0);
    this.dbl4Cnt.fill(0);
    this.four3Cnt.fill(0);
    this.dbl3Cnt.fill(0);
    this.fourCnt.fill(0);
    this.open3Cnt.fill(0);
    this.sleep3Cnt.fill(0);
    this.open2Cnt.fill(0);
    this.h1 = 0;
    this.h2 = 0;
    this.moveCount = 0;
    this.turn = BLACK;
    this.winner = 0;
    this.winLine = null;
    this._recomputeAllPatterns();
  }

  rcToPos(r, c) {
    return (r + PAD) * this.stride + (c + PAD);
  }

  posToRC(pos) {
    const r = ((pos / this.stride) | 0) - PAD;
    const c = (pos % this.stride) - PAD;
    return [r, c];
  }

  isValidRC(r, c) {
    return r >= 0 && r < this.size && c >= 0 && c < this.size;
  }

  posToCoord(pos) {
    const r = ((pos / this.stride) | 0) - PAD;
    const c = (pos % this.stride) - PAD;
    const colChar = String.fromCharCode(65 + c);
    return `${colChar}${this.size - r}`;
  }

  coordToPos(coord) {
    if (!coord || coord.length < 2) return -1;
    const c = coord.toUpperCase().charCodeAt(0) - 65;
    const rowNum = parseInt(coord.slice(1), 10);
    const r = this.size - rowNum;
    if (!this.isValidRC(r, c)) return -1;
    return this.rcToPos(r, c);
  }

  lastMove() {
    return this.moveCount > 0 ? this.history[this.moveCount - 1] : -1;
  }

  // Exact run length through pos (assuming `side` is at pos) in direction d
  _lineLength(pos, d, side) {
    const ds = this.dirs[d];
    const g = this.grid;
    let len = 1;
    let p = pos - ds;
    while (g[p] === side) { len++; p -= ds; }
    p = pos + ds;
    while (g[p] === side) { len++; p += ds; }
    return len;
  }

  // Exact-5 safe win check assuming side is placed at pos
  _isExactWinAt(pos, side) {
    const g = this.grid;
    const prev = g[pos];
    g[pos] = side;
    let win = false;
    for (let d = 0; d < 4; d++) {
      const len = this._lineLength(pos, d, side);
      if (this.exact5 ? len === 5 : len >= 5) {
        win = true;
        break;
      }
    }
    g[pos] = prev;
    return win;
  }

  _recomputeAllPatterns() {
    this.scoreSum.fill(0);
    this.fiveCnt.fill(0);
    this.open4Cnt.fill(0);
    this.dbl4Cnt.fill(0);
    this.four3Cnt.fill(0);
    this.dbl3Cnt.fill(0);
    this.fourCnt.fill(0);
    this.open3Cnt.fill(0);
    this.sleep3Cnt.fill(0);
    this.open2Cnt.fill(0);

    for (let i = 0; i < this.cells.length; i++) {
      const pos = this.cells[i];
      if (this.grid[pos] !== EMPTY) continue;
      for (let d = 0; d < 4; d++) {
        this._computeDirRaw(pos, d);
      }
      this._refreshCellAggregate(pos, 1);
    }
  }

  _addStats(side, score, combo) {
    this.scoreSum[side] += score;
    if (combo & COMBO.FIVE) this.fiveCnt[side]++;
    if (combo & COMBO.OPEN_FOUR) this.open4Cnt[side]++;
    if (combo & COMBO.DOUBLE_FOUR) this.dbl4Cnt[side]++;
    if (combo & COMBO.FOUR_THREE) this.four3Cnt[side]++;
    if (combo & COMBO.DOUBLE_THREE) this.dbl3Cnt[side]++;
    if (combo & COMBO.FOUR) this.fourCnt[side]++;
    if (combo & COMBO.OPEN_THREE) this.open3Cnt[side]++;
    if (combo & COMBO.SLEEP_THREE) this.sleep3Cnt[side]++;
    if (combo & COMBO.OPEN_TWO) this.open2Cnt[side]++;
  }

  _subStats(side, score, combo) {
    this.scoreSum[side] -= score;
    if (combo & COMBO.FIVE) this.fiveCnt[side]--;
    if (combo & COMBO.OPEN_FOUR) this.open4Cnt[side]--;
    if (combo & COMBO.DOUBLE_FOUR) this.dbl4Cnt[side]--;
    if (combo & COMBO.FOUR_THREE) this.four3Cnt[side]--;
    if (combo & COMBO.DOUBLE_THREE) this.dbl3Cnt[side]--;
    if (combo & COMBO.FOUR) this.fourCnt[side]--;
    if (combo & COMBO.OPEN_THREE) this.open3Cnt[side]--;
    if (combo & COMBO.SLEEP_THREE) this.sleep3Cnt[side]--;
    if (combo & COMBO.OPEN_TWO) this.open2Cnt[side]--;
  }

  _computeDirRaw(pos, d) {
    const ds = this.dirs[d];
    const g = this.grid;
    const relB = this.relB;
    const relW = this.relW;

    const c0 = g[pos - 4 * ds];
    const c1 = g[pos - 3 * ds];
    const c2 = g[pos - 2 * ds];
    const c3 = g[pos - ds];
    const c4 = g[pos + ds];
    const c5 = g[pos + 2 * ds];
    const c6 = g[pos + 3 * ds];
    const c7 = g[pos + 4 * ds];

    const idx = pos * 4 + d;

    const codeB =
      relB[c0] +
      relB[c1] * 3 +
      relB[c2] * 9 +
      relB[c3] * 27 +
      relB[c4] * 81 +
      relB[c5] * 243 +
      relB[c6] * 729 +
      relB[c7] * 2187;

    let typeB = PAT_TYPE[codeB];
    let scoreB = PAT_SCORE[codeB];
    if (this.exact5 && typeB >= PAT.FOUR) {
      const adj = this._adjustExact5(pos, ds, BLACK, codeB, typeB, scoreB);
      typeB = adj.type;
      scoreB = adj.score;
    }
    this.codeB[idx] = codeB;
    this.patB[idx] = typeB;
    this.pScoreB[idx] = scoreB;

    const codeW =
      relW[c0] +
      relW[c1] * 3 +
      relW[c2] * 9 +
      relW[c3] * 27 +
      relW[c4] * 81 +
      relW[c5] * 243 +
      relW[c6] * 729 +
      relW[c7] * 2187;

    let typeW = PAT_TYPE[codeW];
    let scoreW = PAT_SCORE[codeW];
    if (this.exact5 && typeW >= PAT.FOUR) {
      const adj = this._adjustExact5(pos, ds, WHITE, codeW, typeW, scoreW);
      typeW = adj.type;
      scoreW = adj.score;
    }
    this.codeW[idx] = codeW;
    this.patW[idx] = typeW;
    this.pScoreW[idx] = scoreW;
  }

  _adjustExact5(pos, ds, side, code, type, score) {
    const g = this.grid;
    if (type === PAT.FIVE) {
      // Check exact contiguous run length if side placed at pos
      let len = 1;
      let p = pos - ds;
      while (g[p] === side) { len++; p -= ds; }
      p = pos + ds;
      while (g[p] === side) { len++; p += ds; }
      if (len !== 5) return { type: PAT.NONE, score: 0 };
      return { type, score };
    }
    // For FOUR / OPEN_FOUR, verify each winning offset actually gives exactly 5 (not 6+)
    const wm = PAT_WIN_MASK[code];
    let validWins = 0;
    const prev = g[pos];
    g[pos] = side;
    for (let i = 0; i < 9; i++) {
      if (!(wm & (1 << i))) continue;
      const wp = pos + (i - 4) * ds;
      if (g[wp] !== EMPTY) continue;
      g[wp] = side;
      let len = 1;
      let p = wp - ds;
      while (g[p] === side) { len++; p -= ds; }
      p = wp + ds;
      while (g[p] === side) { len++; p += ds; }
      g[wp] = EMPTY;
      if (len === 5) validWins++;
    }
    g[pos] = prev;
    if (validWins >= 2) return { type: PAT.OPEN_FOUR, score: 14000 };
    if (validWins === 1) return { type: PAT.FOUR, score: 950 };
    return { type: PAT.NONE, score: 20 };
  }

  _refreshCellAggregate(pos, mode) {
    // mode: 0 = subtract old then recompute+add, 1 = just compute+add (init)
    if (mode === 0) {
      this._subStats(BLACK, this.posScoreB[pos], this.comboB[pos]);
      this._subStats(WHITE, this.posScoreW[pos], this.comboW[pos]);
    }
    const base = pos * 4;
    const rB = computeCellScoreAndCombo(
      this.patB[base], this.patB[base + 1], this.patB[base + 2], this.patB[base + 3],
      this.pScoreB[base], this.pScoreB[base + 1], this.pScoreB[base + 2], this.pScoreB[base + 3]
    );
    this.scoreB[pos] = rB.score;
    this.posScoreB[pos] = rB.posScore;
    this.comboB[pos] = rB.combo;
    this._addStats(BLACK, rB.posScore, rB.combo);

    const rW = computeCellScoreAndCombo(
      this.patW[base], this.patW[base + 1], this.patW[base + 2], this.patW[base + 3],
      this.pScoreW[base], this.pScoreW[base + 1], this.pScoreW[base + 2], this.pScoreW[base + 3]
    );
    this.scoreW[pos] = rW.score;
    this.posScoreW[pos] = rW.posScore;
    this.comboW[pos] = rW.combo;
    this._addStats(WHITE, rW.posScore, rW.combo);
  }

  makeMove(pos) {
    const side = this.turn;
    // Remove pos from empty-cell statistics
    this._subStats(BLACK, this.posScoreB[pos], this.comboB[pos]);
    this._subStats(WHITE, this.posScoreW[pos], this.comboW[pos]);
    this.scoreB[pos] = 0;
    this.scoreW[pos] = 0;
    this.posScoreB[pos] = 0;
    this.posScoreW[pos] = 0;
    this.comboB[pos] = 0;
    this.comboW[pos] = 0;

    // Place stone & update Zobrist hash
    this.grid[pos] = side;
    this.h1 = (this.h1 ^ this.zob1[side][pos] ^ this.zobTurn1) >>> 0;
    this.h2 = (this.h2 ^ this.zob2[side][pos] ^ this.zobTurn2) >>> 0;
    this.history[this.moveCount++] = pos;
    this.turn = 3 - side;

    // Update nearby empty count
    const nearOff = this.nearOffsets;
    for (let i = 0; i < nearOff.length; i++) {
      this.near[pos + nearOff[i]]++;
    }

    // Incrementally update all empty cells along the 4 directions within distance 4
    const g = this.grid;
    for (let d = 0; d < 4; d++) {
      const ds = this.dirs[d];
      for (let k = -4; k <= 4; k++) {
        if (k === 0) continue;
        const q = pos + k * ds;
        if (g[q] === EMPTY) {
          this._computeDirRaw(q, d);
          this._refreshCellAggregate(q, 0);
        }
      }
    }
  }

  undoMove() {
    const pos = this.history[--this.moveCount];
    const side = this.grid[pos];
    this.turn = side;
    this.grid[pos] = EMPTY;
    this.h1 = (this.h1 ^ this.zob1[side][pos] ^ this.zobTurn1) >>> 0;
    this.h2 = (this.h2 ^ this.zob2[side][pos] ^ this.zobTurn2) >>> 0;

    const nearOff = this.nearOffsets;
    for (let i = 0; i < nearOff.length; i++) {
      this.near[pos + nearOff[i]]--;
    }

    // Recompute pos itself (all 4 dirs)
    for (let d = 0; d < 4; d++) {
      this._computeDirRaw(pos, d);
    }
    this._refreshCellAggregate(pos, 1);

    // Recompute affected empty neighbors within distance 4
    const g = this.grid;
    for (let d = 0; d < 4; d++) {
      const ds = this.dirs[d];
      for (let k = -4; k <= 4; k++) {
        if (k === 0) continue;
        const q = pos + k * ds;
        if (g[q] === EMPTY) {
          this._computeDirRaw(q, d);
          this._refreshCellAggregate(q, 0);
        }
      }
    }
    return pos;
  }

  // Check if the stone just placed at `pos` wins for `side`, optionally returning the 5 winning cells
  isWin(pos, side) {
    const g = this.grid;
    const exact = this.exact5;
    for (let d = 0; d < 4; d++) {
      const ds = this.dirs[d];
      let len = 1;
      let p = pos - ds;
      while (g[p] === side) { len++; p -= ds; }
      p = pos + ds;
      while (g[p] === side) { len++; p += ds; }
      if (exact ? len === 5 : len >= 5) return true;
    }
    return false;
  }

  findWinLine(pos, side) {
    const g = this.grid;
    const exact = this.exact5;
    for (let d = 0; d < 4; d++) {
      const ds = this.dirs[d];
      let start = pos;
      let count = 1;
      let p = pos - ds;
      while (g[p] === side) { start = p; count++; p -= ds; }
      p = pos + ds;
      while (g[p] === side) { count++; p += ds; }
      if (exact ? count === 5 : count >= 5) {
        const line = [];
        for (let i = 0; i < count; i++) {
          line.push(start + i * ds);
        }
        return line;
      }
    }
    return null;
  }

  getCombo(pos, side) {
    return side === BLACK ? this.comboB[pos] : this.comboW[pos];
  }

  getScore(pos, side) {
    return side === BLACK ? this.scoreB[pos] : this.scoreW[pos];
  }

  getPatArray(side) {
    return side === BLACK ? this.patB : this.patW;
  }

  getCodeArray(side) {
    return side === BLACK ? this.codeB : this.codeW;
  }

  // Return first winning empty cell for `side` (an empty cell with COMBO.FIVE)
  findImmediateWin(side) {
    if (this.fiveCnt[side] === 0) return -1;
    const combos = side === BLACK ? this.comboB : this.comboW;
    const cells = this.cells;
    for (let i = 0; i < cells.length; i++) {
      const pos = cells[i];
      if (this.grid[pos] === EMPTY && (combos[pos] & COMBO.FIVE)) {
        return pos;
      }
    }
    return -1;
  }

  // Return all empty cells that make FIVE immediately for `side`
  getImmediateWins(side, out) {
    out.length = 0;
    if (this.fiveCnt[side] === 0) return out;
    const combos = side === BLACK ? this.comboB : this.comboW;
    const cells = this.cells;
    for (let i = 0; i < cells.length; i++) {
      const pos = cells[i];
      if (this.grid[pos] === EMPTY && (combos[pos] & COMBO.FIVE)) {
        out.push(pos);
      }
    }
    return out;
  }

  // For an empty cell `pos` that creates `FOUR`, `OPEN_FOUR`, or `OPEN_THREE` for `side`,
  // collect all empty defense cells that block the threats created in the 4 directions.
  // Call this BEFORE makeMove(pos) (or using cached code/pat).
  collectDefenseCellsForMove(pos, side, minPat, outSet) {
    const pats = side === BLACK ? this.patB : this.patW;
    const codes = side === BLACK ? this.codeB : this.codeW;
    const base = pos * 4;
    const g = this.grid;
    for (let d = 0; d < 4; d++) {
      const p = pats[base + d];
      if (p >= minPat && p < PAT.FIVE) {
        const mask = PAT_DEF_MASK[codes[base + d]];
        const ds = this.dirs[d];
        for (let i = 0; i < 9; i++) {
          if (i === 4) continue;
          if (mask & (1 << i)) {
            const dp = pos + (i - 4) * ds;
            if (g[dp] === EMPTY) outSet.add(dp);
          }
        }
      }
    }
  }

  // Collect exact defense cells AFTER `side` just placed a stone at `pos`
  // that made a `FOUR`, `OPEN_FOUR`, or `OPEN_THREE` in direction `d`.
  collectDefensesAfterMove(pos, side, minPat, outArray) {
    outArray.length = 0;
    const g = this.grid;
    const rel = side === BLACK ? this.relB : this.relW;
    const seen = new Set();
    for (let d = 0; d < 4; d++) {
      const ds = this.dirs[d];
      const code =
        rel[g[pos - 4 * ds]] +
        rel[g[pos - 3 * ds]] * 3 +
        rel[g[pos - 2 * ds]] * 9 +
        rel[g[pos - ds]] * 27 +
        rel[g[pos + ds]] * 81 +
        rel[g[pos + 2 * ds]] * 243 +
        rel[g[pos + 3 * ds]] * 729 +
        rel[g[pos + 4 * ds]] * 2187;
      const t = PAT_TYPE[code];
      if (t >= minPat && t < PAT.FIVE) {
        const mask = PAT_DEF_MASK[code];
        for (let i = 0; i < 9; i++) {
          if (i === 4) continue;
          if (mask & (1 << i)) {
            const dp = pos + (i - 4) * ds;
            if (g[dp] === EMPTY && !seen.has(dp)) {
              seen.add(dp);
              outArray.push(dp);
            }
          }
        }
      }
    }
    return outArray;
  }

  // Collect immediate winning cells caused by a stone JUST placed at `pos` for `side`
  // (used heavily inside VCF solver — super fast, zero allocation when passing array!)
  getThreatWinsFromLastMove(pos, side, outArray) {
    outArray.length = 0;
    const g = this.grid;
    const rel = side === BLACK ? this.relB : this.relW;
    for (let d = 0; d < 4; d++) {
      const ds = this.dirs[d];
      const code =
        rel[g[pos - 4 * ds]] +
        rel[g[pos - 3 * ds]] * 3 +
        rel[g[pos - 2 * ds]] * 9 +
        rel[g[pos - ds]] * 27 +
        rel[g[pos + ds]] * 81 +
        rel[g[pos + 2 * ds]] * 243 +
        rel[g[pos + 3 * ds]] * 729 +
        rel[g[pos + 4 * ds]] * 2187;
      const t = PAT_TYPE[code];
      if (t === PAT.FOUR || t === PAT.OPEN_FOUR) {
        const o1 = PAT_WIN_OFF1[code];
        if (o1 !== 99) {
          const wp = pos + o1 * ds;
          if (g[wp] === EMPTY && (!this.exact5 || this._isExactWinAt(wp, side))) {
            if (outArray.indexOf(wp) === -1) outArray.push(wp);
          }
        }
        const o2 = PAT_WIN_OFF2[code];
        if (o2 !== 99) {
          const wp = pos + o2 * ds;
          if (g[wp] === EMPTY && (!this.exact5 || this._isExactWinAt(wp, side))) {
            if (outArray.indexOf(wp) === -1) outArray.push(wp);
          }
        }
      }
    }
    return outArray;
  }

  // Fast turn-aware static board evaluation from `sideToMove`'s perspective.
  evaluate(sideToMove) {
    const me = sideToMove;
    const opp = 3 - me;

    // Immediate tactical counts (exact!)
    if (this.fiveCnt[me] > 0) return 900000;
    if (this.fiveCnt[opp] >= 2) return -890000;

    let myThreat = 0;
    let oppThreat = 0;

    // Turn-aware combo threat values
    if (this.fiveCnt[opp] === 0) {
      if (this.open4Cnt[me] > 0 || this.dbl4Cnt[me] > 0) {
        return 850000;
      }
      if (this.four3Cnt[me] > 0 && this.fourCnt[opp] === 0 && this.open4Cnt[opp] === 0) {
        return 840000;
      }
      if (this.dbl3Cnt[me] > 0 && this.fourCnt[opp] === 0 && this.open4Cnt[opp] === 0) {
        myThreat += 18000;
      }
    }

    // Strongly respect opponent combo threats (prevents walking into attack webs!)
    if (this.open4Cnt[opp] > 0) oppThreat += 18000;
    if (this.dbl4Cnt[opp] > 0) oppThreat += 16000;
    if (this.four3Cnt[opp] > 0) oppThreat += 13000;
    if (this.dbl3Cnt[opp] > 0) oppThreat += 10500;

    // Balanced initiative / active threat weights (tempo matters, without ignoring defense!)
    myThreat += this.open3Cnt[me] * 360 + this.fourCnt[me] * 280 + this.sleep3Cnt[me] * 55 + this.open2Cnt[me] * 45;
    oppThreat += this.open3Cnt[opp] * 300 + this.fourCnt[opp] * 230 + this.sleep3Cnt[opp] * 52 + this.open2Cnt[opp] * 44;

    // Symmetric positional sum across all empty cells
    const posDiff = this.scoreSum[me] - this.scoreSum[opp];
    const raw = (posDiff * 0.36) + (myThreat - oppThreat);

    return Math.round(raw);
  }

  // Generate ASCII board for debugging/CLI
  toASCII() {
    const letters = 'ABCDEFGHIJKLMNOPQRS';
    let out = '   ';
    for (let c = 0; c < this.size; c++) out += letters[c] + ' ';
    out += '\n';
    const last = this.lastMove();
    for (let r = 0; r < this.size; r++) {
      const rowLabel = String(this.size - r).padStart(2, ' ');
      out += rowLabel + ' ';
      for (let c = 0; c < this.size; c++) {
        const pos = this.rcToPos(r, c);
        const v = this.grid[pos];
        let ch = '.';
        if (v === BLACK) ch = pos === last ? 'X' : 'x';
        else if (v === WHITE) ch = pos === last ? 'O' : 'o';
        out += ch + ' ';
      }
      out += rowLabel + '\n';
    }
    out += '   ';
    for (let c = 0; c < this.size; c++) out += letters[c] + ' ';
    return out;
  }

  clone() {
    const b = new GomokuBoard(this.size, this.rule);
    for (let i = 0; i < this.moveCount; i++) {
      b.makeMove(this.history[i]);
    }
    return b;
  }
}

GomokuBoard.EMPTY = EMPTY;
GomokuBoard.BLACK = BLACK;
GomokuBoard.WHITE = WHITE;
GomokuBoard.WALL = WALL;
GomokuBoard.PAD = PAD;

if (typeof module !== 'undefined' && module.exports) {
  module.exports = GomokuBoard;
} else {
  root.GomokuBoard = GomokuBoard;
}
})(typeof self !== 'undefined' ? self : this);
