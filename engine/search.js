(function (root) {
'use strict';

const Patterns = typeof require === 'function'
  ? require('./patterns')
  : root.GomokuPatterns;

const GomokuBoard = typeof require === 'function'
  ? require('./board')
  : root.GomokuBoard;

const { PAT, COMBO } = Patterns;
const { EMPTY, BLACK, WHITE } = GomokuBoard;

const INF = 10000000;
const WIN_SCORE = 950000;
const MATE_THRESHOLD = 800000;

const TT_EXACT = 1;
const TT_LOWER = 2;
const TT_UPPER = 3;

const TT_BITS = 19; // 524,288 entries (~10 MB)
const TT_SIZE = 1 << TT_BITS;
const TT_MASK = TT_SIZE - 1;

const VCF_TT_BITS = 18; // 262,144 entries
const VCF_TT_SIZE = 1 << VCF_TT_BITS;
const VCF_TT_MASK = VCF_TT_SIZE - 1;

function scoreToTT(score, ply) {
  if (score > MATE_THRESHOLD) return score + ply;
  if (score < -MATE_THRESHOLD) return score - ply;
  return score;
}

function scoreFromTT(score, ply) {
  if (score > MATE_THRESHOLD) return score - ply;
  if (score < -MATE_THRESHOLD) return score + ply;
  return score;
}

class SearchEngine {
  constructor(options = {}) {
    // Main Transposition Table (TypedArrays = zero GC!)
    this.ttKey1 = new Uint32Array(TT_SIZE);
    this.ttKey2 = new Uint32Array(TT_SIZE);
    this.ttVal = new Int32Array(TT_SIZE);
    this.ttMove = new Int16Array(TT_SIZE);
    this.ttDepth = new Int8Array(TT_SIZE);
    this.ttFlag = new Uint8Array(TT_SIZE);
    this.ttGen = new Uint8Array(TT_SIZE);
    this.generation = 1;

    // Separate VCF/VCT failure hash table: stores (key1, key2, meta=(depth<<2 | side))
    this.vcfKey1 = new Uint32Array(VCF_TT_SIZE);
    this.vcfKey2 = new Uint32Array(VCF_TT_SIZE);
    this.vcfMeta = new Int16Array(VCF_TT_SIZE); // >=0 means failed at that remaining depth for side
    this.vcfGen = new Uint16Array(VCF_TT_SIZE);
    this.vcfCurGen = 1;

    // Killers & history (max ply 64)
    this.maxPly = 64;
    this.killers1 = new Int16Array(this.maxPly);
    this.killers2 = new Int16Array(this.maxPly);
    this.history = [null, new Int32Array(625), new Int32Array(625)];
    this.counterMove = new Int16Array(625);

    // Search state
    this.nodes = 0;
    this.vcfNodes = 0;
    this.vctNodes = 0;
    this.stopTime = 0;
    this.aborted = false;
    this.nodeBudget = 0;
    this.onProgress = options.onProgress || null;

    // Pre-allocated move buffers & defense stamp array (zero heap churn!)
    this.moveBufs = [];
    this.scoreBufs = [];
    for (let i = 0; i < this.maxPly + 4; i++) {
      this.moveBufs.push(new Int16Array(256));
      this.scoreBufs.push(new Int32Array(256));
    }
    this.defStamp = new Uint32Array(625);
    this.defCurStamp = 1;
    this.tmpWins = [];
    this.tmpDefs = [];
  }

  clear() {
    this.ttFlag.fill(0);
    this.vcfGen.fill(0);
    this.vcfCurGen = 1;
    this.generation = 1;
    this.history[1].fill(0);
    this.history[2].fill(0);
    this.killers1.fill(-1);
    this.killers2.fill(-1);
    this.counterMove.fill(-1);
  }

  _nextGen() {
    this.generation = (this.generation + 1) & 0xFF;
    if (this.generation === 0) {
      this.generation = 1;
      this.ttFlag.fill(0);
    }
  }

  _nextVcfGen() {
    this.vcfCurGen++;
    if (this.vcfCurGen >= 65000) {
      this.vcfCurGen = 1;
      this.vcfGen.fill(0);
    }
  }

  _ageHistory() {
    const h1 = this.history[1];
    const h2 = this.history[2];
    for (let i = 0; i < h1.length; i++) {
      h1[i] >>= 1;
      h2[i] >>= 1;
    }
    this.killers1.fill(-1);
    this.killers2.fill(-1);
  }

  _checkTime() {
    if (this.aborted) return true;
    if (Date.now() >= this.stopTime) {
      this.aborted = true;
      return true;
    }
    return false;
  }

  _storeTT(h1, h2, depth, score, flag, bestMove, ply) {
    const idx = h1 & TT_MASK;
    const oldFlag = this.ttFlag[idx];
    // Replace if empty, different generation, deeper, or exact bound
    if (
      oldFlag === 0 ||
      this.ttGen[idx] !== this.generation ||
      depth >= this.ttDepth[idx] ||
      (flag === TT_EXACT && oldFlag !== TT_EXACT)
    ) {
      this.ttKey1[idx] = h1;
      this.ttKey2[idx] = h2;
      this.ttVal[idx] = scoreToTT(score, ply);
      this.ttMove[idx] = bestMove;
      this.ttDepth[idx] = depth;
      this.ttFlag[idx] = flag;
      this.ttGen[idx] = this.generation;
    }
  }

  // =========================================================================
  // EXACT VCF SOLVER (Victory by Continuous Four)
  // =========================================================================

  /**
   * Public wrapper: iterative-deepening VCF search finding the SHORTEST forced win.
   * Returns { win: true, move, line, nodes } or null.
   */
  findVCF(board, attacker, maxDepth = 18, nodeLimit = 60000, timeLimitMs = 1500) {
    const start = Date.now();
    const deadline = start + timeLimitMs;
    this.vcfNodes = 0;
    this._nextVcfGen();

    // Quick sanity: must be attacker's turn when calling _vcfRec, handle turn mismatch safely
    const origTurn = board.turn;
    if (origTurn !== attacker) return null;

    // Immediate 5 check
    const winNow = board.findImmediateWin(attacker);
    if (winNow !== -1) {
      return { win: true, move: winNow, line: [winNow], nodes: 1 };
    }

    // Iterative deepening by odd plies (1, 3, 5, ...) guarantees shortest VCF!
    for (let d = 3; d <= maxDepth; d += 2) {
      if (this.vcfNodes >= nodeLimit || Date.now() >= deadline) break;
      const line = [];
      const found = this._vcfSearch(board, attacker, d, line, nodeLimit, deadline);
      if (found) {
        return {
          win: true,
          move: line[0],
          line,
          nodes: this.vcfNodes,
        };
      }
    }
    return null;
  }

  _vcfSearch(board, attacker, depthLeft, outLine, nodeLimit, deadline) {
    this.vcfNodes++;
    if (this.vcfNodes > nodeLimit) return false;
    if ((this.vcfNodes & 511) === 0 && Date.now() >= deadline) return false;

    const defender = 3 - attacker;

    // 1. Immediate win for attacker
    if (board.fiveCnt[attacker] > 0) {
      const w = board.findImmediateWin(attacker);
      outLine.push(w);
      return true;
    }

    // 2. If defender has >= 2 immediate wins, attacker cannot survive
    if (board.fiveCnt[defender] >= 2) return false;

    // 3. If defender has 1 immediate win, attacker is FORCED to block it
    if (board.fiveCnt[defender] === 1) {
      const block = board.findImmediateWin(defender);
      const combo = board.getCombo(block, attacker);
      // Only continues VCF if the forced block ALSO makes a FOUR / OPEN_FOUR
      if (!(combo & (COMBO.FOUR | COMBO.OPEN_FOUR | COMBO.DOUBLE_FOUR | COMBO.FOUR_THREE))) {
        return false;
      }
      if (depthLeft <= 1) return false;

      board.makeMove(block);
      const wins = [];
      board.getThreatWinsFromLastMove(block, attacker, wins);
      if (wins.length >= 2) {
        // Check defender can't win immediately (already impossible since fiveCnt[defender] was 1 and we blocked it)
        outLine.push(block);
        board.undoMove();
        return true;
      }
      if (wins.length === 1) {
        const reply = wins[0];
        board.makeMove(reply);
        const sub = [];
        const ok = this._vcfSearch(board, attacker, depthLeft - 2, sub, nodeLimit, deadline);
        board.undoMove();
        board.undoMove();
        if (ok) {
          outLine.push(block, reply, ...sub);
          return true;
        }
        return false;
      }
      board.undoMove();
      return false;
    }

    // 4. Fail cache lookup (only when no forced defense)
    const idx = board.h1 & VCF_TT_MASK;
    const metaKey = (depthLeft << 2) | attacker;
    if (
      this.vcfGen[idx] === this.vcfCurGen &&
      this.vcfKey1[idx] === board.h1 &&
      this.vcfKey2[idx] === board.h2 &&
      this.vcfMeta[idx] >= metaKey &&
      (this.vcfMeta[idx] & 3) === attacker
    ) {
      return false;
    }

    // 5. Instant OPEN_FOUR / DOUBLE_FOUR win (no opponent five threat)
    if (board.open4Cnt[attacker] > 0 || board.dbl4Cnt[attacker] > 0) {
      const cells = board.cells;
      const combos = attacker === BLACK ? board.comboB : board.comboW;
      for (let i = 0; i < cells.length; i++) {
        const pos = cells[i];
        if (board.grid[pos] === EMPTY && (combos[pos] & (COMBO.OPEN_FOUR | COMBO.DOUBLE_FOUR))) {
          outLine.push(pos);
          return true;
        }
      }
    }

    if (depthLeft <= 1) return false;
    if (board.fourCnt[attacker] === 0) return false;

    // 6. Gather all FOUR moves for attacker (ordered: FOUR_THREE first, then high combo/score)
    const cells = board.cells;
    const combos = attacker === BLACK ? board.comboB : board.comboW;
    const scores = attacker === BLACK ? board.scoreB : board.scoreW;
    const oppScores = defender === BLACK ? board.scoreB : board.scoreW;
    const cands = [];

    for (let i = 0; i < cells.length; i++) {
      const pos = cells[i];
      if (board.grid[pos] !== EMPTY) continue;
      const c = combos[pos];
      if (c & COMBO.FOUR) {
        let s = scores[pos] + (oppScores[pos] >> 2);
        if (c & COMBO.FOUR_THREE) s += 50000;
        else if (c & COMBO.OPEN_THREE) s += 8000;
        cands.push(pos, s);
      }
    }

    // Simple insertion sort for small candidate list (usually 1..12 fours)
    const n = cands.length >> 1;
    const mArr = new Array(n);
    const sArr = new Array(n);
    for (let i = 0; i < n; i++) {
      mArr[i] = cands[i * 2];
      sArr[i] = cands[i * 2 + 1];
    }
    for (let i = 1; i < n; i++) {
      const mv = mArr[i];
      const sc = sArr[i];
      let j = i - 1;
      while (j >= 0 && sArr[j] < sc) {
        mArr[j + 1] = mArr[j];
        sArr[j + 1] = sArr[j];
        j--;
      }
      mArr[j + 1] = mv;
      sArr[j + 1] = sc;
    }

    const wins = [];
    for (let i = 0; i < n; i++) {
      const mv = mArr[i];
      board.makeMove(mv);
      board.getThreatWinsFromLastMove(mv, attacker, wins);
      if (wins.length >= 2) {
        outLine.push(mv);
        board.undoMove();
        return true;
      }
      if (wins.length === 1) {
        const reply = wins[0];
        board.makeMove(reply);
        const sub = [];
        const ok = this._vcfSearch(board, attacker, depthLeft - 2, sub, nodeLimit, deadline);
        board.undoMove();
        board.undoMove();
        if (ok) {
          outLine.push(mv, reply, ...sub);
          return true;
        }
        if (this.vcfNodes > nodeLimit || Date.now() >= deadline) return false;
      } else {
        board.undoMove();
      }
    }

    // Cache failure only if we completed without hitting budget/time
    if (this.vcfNodes <= nodeLimit && Date.now() < deadline) {
      this.vcfKey1[idx] = board.h1;
      this.vcfKey2[idx] = board.h2;
      this.vcfMeta[idx] = metaKey;
      this.vcfGen[idx] = this.vcfCurGen;
    }
    return false;
  }

  // Fast internal VCF probe used inside PVS / VCT
  _hasQuickVCF(board, attacker, maxDepth, nodeLimit) {
    const savedNodes = this.vcfNodes;
    const deadline = this.stopTime || (Date.now() + 100);
    this.vcfNodes = 0;
    const line = [];
    const ok = this._vcfSearch(board, attacker, maxDepth, line, nodeLimit, deadline);
    this.vcfNodes = savedNodes;
    return ok ? line : null;
  }

  // =========================================================================
  // SOUND VCT SOLVER (Victory by Continuous Three & Four)
  // =========================================================================

  /**
   * Finds a forced win combining OPEN_THREE, DOUBLE_THREE, FOUR, FOUR_THREE,
   * OPEN_FOUR, and VCF. Explicitly checks defender counter-FOURs and blocks
   * so it NEVER hallucinates a fake win!
   */
  findVCT(board, attacker, maxDepth = 9, nodeLimit = 55000, timeLimitMs = 1500) {
    const start = Date.now();
    const deadline = start + timeLimitMs;
    this.vctNodes = 0;
    if (board.turn !== attacker) return null;

    // Try shortest depth first (3, 5, 7, 9...)
    for (let d = 3; d <= maxDepth; d += 2) {
      if (this.vctNodes >= nodeLimit || Date.now() >= deadline) break;
      const line = [];
      const res = this._vctAttack(board, attacker, d, line, nodeLimit, deadline);
      if (res) {
        return { win: true, move: line[0], line, nodes: this.vctNodes };
      }
    }
    return null;
  }

  _vctAttack(board, attacker, depthLeft, outLine, nodeLimit, deadline) {
    this.vctNodes++;
    if (this.vctNodes > nodeLimit) return false;
    if ((this.vctNodes & 255) === 0 && Date.now() >= deadline) return false;

    const defender = 3 - attacker;

    // Immediate win
    if (board.fiveCnt[attacker] > 0) {
      outLine.push(board.findImmediateWin(attacker));
      return true;
    }
    if (board.fiveCnt[defender] >= 2) return false;

    // Forced defense against defender's single FIVE threat
    if (board.fiveCnt[defender] === 1) {
      const block = board.findImmediateWin(defender);
      const c = board.getCombo(block, attacker);
      if (!(c & (COMBO.FOUR | COMBO.OPEN_FOUR | COMBO.DOUBLE_FOUR | COMBO.FOUR_THREE | COMBO.DOUBLE_THREE | COMBO.OPEN_THREE))) {
        return false;
      }
      if (depthLeft <= 1) return false;
      board.makeMove(block);
      const ok = this._vctDefend(board, attacker, block, depthLeft - 1, outLine, nodeLimit, deadline);
      board.undoMove();
      if (ok) {
        outLine.unshift(block);
        return true;
      }
      return false;
    }

    // Immediate kill combos (no opp five threat)
    // Note: OPEN_FOUR and DOUBLE_FOUR are unconditionally winning.
    // FOUR_THREE is guaranteed unless opponent's forced block creates a counter-FOUR;
    // when opp has counter-fours, let search verify it (ordered #1).
    if (board.open4Cnt[attacker] > 0 || board.dbl4Cnt[attacker] > 0 || (board.four3Cnt[attacker] > 0 && board.fourCnt[defender] === 0)) {
      const cells = board.cells;
      const combos = attacker === BLACK ? board.comboB : board.comboW;
      for (let i = 0; i < cells.length; i++) {
        const pos = cells[i];
        if (board.grid[pos] === EMPTY && (combos[pos] & (COMBO.OPEN_FOUR | COMBO.DOUBLE_FOUR | COMBO.FOUR_THREE))) {
          outLine.push(pos);
          return true;
        }
      }
    }

    // Check pure VCF first!
    if (board.fourCnt[attacker] > 0) {
      const vcf = this._hasQuickVCF(board, attacker, Math.max(5, depthLeft + 6), 350);
      if (vcf) {
        outLine.push(...vcf);
        return true;
      }
    }

    if (depthLeft <= 2) return false;

    // Generate VCT attack candidates: DOUBLE_THREE, FOUR, OPEN_THREE (sorted by forcing strength)
    const cells = board.cells;
    const combos = attacker === BLACK ? board.comboB : board.comboW;
    const scores = attacker === BLACK ? board.scoreB : board.scoreW;
    const cands = [];
    for (let i = 0; i < cells.length; i++) {
      const pos = cells[i];
      if (board.grid[pos] !== EMPTY) continue;
      const c = combos[pos];
      if (c & (COMBO.DOUBLE_THREE | COMBO.FOUR | COMBO.OPEN_THREE)) {
        let prio = scores[pos];
        if (c & COMBO.DOUBLE_THREE) prio += 30000;
        else if (c & COMBO.FOUR) prio += 14000;
        else if (c & COMBO.OPEN_THREE) prio += 10000;
        cands.push({ pos, prio, combo: c });
      }
    }
    if (cands.length === 0) return false;
    cands.sort((a, b) => b.prio - a.prio);

    const limit = Math.min(cands.length, 10);
    for (let i = 0; i < limit; i++) {
      const mv = cands[i].pos;
      const c = cands[i].combo;
      // Don't bother playing an OPEN_THREE if we already know we are at depth 3 and defender can just block
      if (depthLeft <= 3 && !(c & (COMBO.DOUBLE_THREE | COMBO.FOUR))) continue;

      board.makeMove(mv);
      const subLine = [];
      const win = this._vctDefend(board, attacker, mv, depthLeft - 1, subLine, nodeLimit, deadline);
      board.undoMove();
      if (win) {
        outLine.push(mv, ...subLine);
        return true;
      }
      if (this.vctNodes > nodeLimit || Date.now() >= deadline) return false;
    }
    return false;
  }

  // Returns TRUE iff attacker wins against EVERY legal defense of `defender`!
  _vctDefend(board, attacker, lastAttackMove, depthLeft, outLine, nodeLimit, deadline) {
    this.vctNodes++;
    if (this.vctNodes > nodeLimit || Date.now() >= deadline) return false;

    const defender = 3 - attacker;

    // If defender already has an immediate win -> attack failed!
    if (board.fiveCnt[defender] > 0) return false;

    // If attacker made a FOUR (one winning square), defender has only ONE legal block!
    const attWins = [];
    board.getThreatWinsFromLastMove(lastAttackMove, attacker, attWins);
    if (attWins.length >= 2) {
      return true;
    }
    if (attWins.length === 1) {
      const onlyDef = attWins[0];
      board.makeMove(onlyDef);
      const sub = [];
      const ok = this._vctAttack(board, attacker, depthLeft - 1, sub, nodeLimit, deadline);
      board.undoMove();
      if (ok) {
        outLine.push(onlyDef, ...sub);
        return true;
      }
      return false;
    }

    // Attacker made an OPEN_THREE or DOUBLE_THREE (not a FOUR).
    // If defender has an immediate OPEN_FOUR / DOUBLE_FOUR / FOUR_THREE -> attack FAILS!
    if (board.open4Cnt[defender] > 0 || board.dbl4Cnt[defender] > 0 || board.four3Cnt[defender] > 0) {
      return false;
    }

    // Collect exact defense cells against attacker's open-three(s) created by `lastAttackMove`
    const defSet = new Set();
    const blockList = [];
    board.collectDefensesAfterMove(lastAttackMove, attacker, PAT.OPEN_THREE, blockList);
    for (let i = 0; i < blockList.length; i++) defSet.add(blockList[i]);

    // ALSO add any pre-existing attacker kill-combo / open-3 defenses if this was a double threat?
    // Checking open-3s from the last move plus all defender counter-FOURs covers it soundly:
    const cells = board.cells;
    const defCombos = defender === BLACK ? board.comboB : board.comboW;
    const counterFours = [];
    for (let i = 0; i < cells.length; i++) {
      const pos = cells[i];
      if (board.grid[pos] !== EMPTY) continue;
      if (defCombos[pos] & COMBO.FOUR) {
        defSet.add(pos);
        counterFours.push(pos);
      }
    }

    // If defender can block ALL threats via a single move? No — check EVERY defense move!
    // If there are NO defense moves at all, attacker has an unstoppable double threat -> win!
    if (defSet.size === 0) return true;

    // For a sound proof, ALSO check if defender has a winning counter-VCF!
    if (counterFours.length > 0 && depthLeft >= 2) {
      const oppVCF = this._hasQuickVCF(board, defender, 10, 200);
      if (oppVCF) return false;
    }

    let sampleLine = null;
    for (const defMove of defSet) {
      board.makeMove(defMove);
      const sub = [];
      const ok = this._vctAttack(board, attacker, depthLeft - 1, sub, nodeLimit, deadline);
      board.undoMove();
      if (!ok) return false; // Defender found a defense!
      if (!sampleLine) sampleLine = [defMove, ...sub];
    }

    if (sampleLine) outLine.push(...sampleLine);
    return true;
  }

  // =========================================================================
  // CANDIDATE MOVE GENERATION & ORDERING
  // =========================================================================

  _generateMoves(board, ply, ttMove, isRoot, maxMoves) {
    const me = board.turn;
    const opp = 3 - me;
    const moves = this.moveBufs[ply];
    const scores = this.scoreBufs[ply];
    const cells = board.cells;
    const grid = board.grid;
    const near = board.near;
    const myCombo = me === BLACK ? board.comboB : board.comboW;
    const oppCombo = opp === BLACK ? board.comboB : board.comboW;
    const myScore = me === BLACK ? board.scoreB : board.scoreW;
    const oppScore = opp === BLACK ? board.scoreB : board.scoreW;
    const center = board.centerBonus;
    const hist = this.history[me];
    const k1 = ply < this.maxPly ? this.killers1[ply] : -1;
    const k2 = ply < this.maxPly ? this.killers2[ply] : -1;
    const last = board.lastMove();
    const cm = last >= 0 ? this.counterMove[last] : -1;

    // 1. Immediate win for `me`
    if (board.fiveCnt[me] > 0) {
      const w = board.findImmediateWin(me);
      moves[0] = w;
      scores[0] = 10000000;
      return 1;
    }

    // 2. Forced block against opponent's FIVE threat
    if (board.fiveCnt[opp] > 0) {
      const b = board.findImmediateWin(opp);
      moves[0] = b;
      scores[0] = 9500000;
      return 1;
    }

    // 3. First move on empty board -> center
    if (board.moveCount === 0) {
      const half = (board.size - 1) >> 1;
      moves[0] = board.rcToPos(half, half);
      scores[0] = 1000;
      return 1;
    }

    // 4. Urgent tactical defense filtering:
    // If opponent has OPEN_FOUR / DOUBLE_FOUR / FOUR_THREE (and we don't have kill combo),
    // restrict candidates to our FOURs + exact blocks of opponent's winning combo cells!
    const myHasKill = board.open4Cnt[me] > 0 || board.dbl4Cnt[me] > 0 || (board.four3Cnt[me] > 0 && board.fourCnt[opp] === 0 && board.open4Cnt[opp] === 0);
    const oppHasKill = board.open4Cnt[opp] > 0 || board.dbl4Cnt[opp] > 0 || board.four3Cnt[opp] > 0;

    if (myHasKill) {
      // Only consider our instant kill combos (guaranteed forced win!)
      let count = 0;
      for (let i = 0; i < cells.length; i++) {
        const pos = cells[i];
        if (grid[pos] !== EMPTY) continue;
        const mc = myCombo[pos];
        if (mc & (COMBO.OPEN_FOUR | COMBO.DOUBLE_FOUR | COMBO.FOUR_THREE)) {
          moves[count] = pos;
          scores[count] = (mc & COMBO.OPEN_FOUR ? 900000 : mc & COMBO.DOUBLE_FOUR ? 880000 : 860000) + myScore[pos];
          count++;
        }
      }
      if (count > 0) {
        this._sortMoves(moves, scores, count);
        return count;
      }
    }

    let hasUrgentFilter = false;
    let stamp = 0;
    const defStamp = this.defStamp;
    if (oppHasKill || (board.open3Cnt[opp] > 0 && board.fourCnt[me] === 0 && board.dbl3Cnt[me] === 0)) {
      hasUrgentFilter = true;
      stamp = ++this.defCurStamp;
      if (stamp >= 0xFFFFFFF0) {
        this.defStamp.fill(0);
        this.defCurStamp = 1;
        stamp = 1;
      }
      const targetFlag = oppHasKill
        ? (COMBO.OPEN_FOUR | COMBO.DOUBLE_FOUR | COMBO.FOUR_THREE)
        : COMBO.OPEN_THREE;
      const oPats = opp === BLACK ? board.patB : board.patW;
      const oCodes = opp === BLACK ? board.codeB : board.codeW;
      const defMaskArr = Patterns.PAT_DEF_MASK;
      const dirs = board.dirs;
      for (let i = 0; i < cells.length; i++) {
        const pos = cells[i];
        if (grid[pos] !== EMPTY) continue;
        if (oppCombo[pos] & targetFlag) {
          defStamp[pos] = stamp;
          const base = pos * 4;
          for (let d = 0; d < 4; d++) {
            const p = oPats[base + d];
            if (p >= PAT.OPEN_THREE && p < PAT.FIVE) {
              const mask = defMaskArr[oCodes[base + d]];
              const ds = dirs[d];
              for (let k = 0; k < 9; k++) {
                if (k !== 4 && (mask & (1 << k))) {
                  const dp = pos + (k - 4) * ds;
                  if (grid[dp] === EMPTY) defStamp[dp] = stamp;
                }
              }
            }
          }
        }
      }
    }

    // 5. Score and collect candidates
    let count = 0;
    let urgentCount = 0;
    for (let i = 0; i < cells.length; i++) {
      const pos = cells[i];
      if (grid[pos] !== EMPTY) continue;
      if (near[pos] === 0) continue;

      const mc = myCombo[pos];
      const oc = oppCombo[pos];

      const isForcing = (mc & (COMBO.FOUR | COMBO.DOUBLE_THREE | COMBO.OPEN_THREE)) !== 0;
      const isUrgentBlock = hasUrgentFilter && defStamp[pos] === stamp;

      // When opponent has a KILL combo (open4 / 4+4 / 4+3), strictly filter to defense cells + counter-FOURs
      if (oppHasKill && !isUrgentBlock && !(mc & COMBO.FOUR)) continue;

      // When opponent has an OPEN_THREE (and we have no 4 or 3+3), filter to blocks + forcing moves
      if (hasUrgentFilter && !oppHasKill && !isUrgentBlock && !isForcing && pos !== ttMove) continue;

      let s = (myScore[pos] * 1.05 + oppScore[pos] * 1.08 + center[pos]) | 0;

      // Strong tactical ordering boosts
      if (pos === ttMove) s += 5000000;
      else if (oppHasKill && isUrgentBlock) s += 1500000;
      else if (mc & COMBO.DOUBLE_THREE) s += 650000;
      else if (oc & (COMBO.OPEN_FOUR | COMBO.DOUBLE_FOUR | COMBO.FOUR_THREE)) s += 520000;
      else if (oc & COMBO.DOUBLE_THREE) s += 420000;
      else if (isUrgentBlock) s += 180000;
      else if (mc & COMBO.FOUR) s += 120000;
      else if (mc & COMBO.OPEN_THREE) s += 85000;
      else if (oc & COMBO.OPEN_THREE) s += 70000;
      else if (oc & COMBO.FOUR) s += 40000;

      // Killer / countermove / history ordering for quiet moves
      if (pos === k1) s += 18000;
      else if (pos === k2) s += 12000;
      else if (pos === cm) s += 8000;
      s += (hist[pos] >> 3);

      moves[count] = pos;
      scores[count] = s;
      count++;
      if (isUrgentBlock || (mc & (COMBO.FOUR | COMBO.DOUBLE_THREE)) || (oc & COMBO.WIN_COMBO)) {
        urgentCount++;
      }
    }

    if (count === 0) {
      // Fallback: pick any empty near cell (safety net if urgent filter was overly tight)
      for (let i = 0; i < cells.length; i++) {
        const pos = cells[i];
        if (grid[pos] === EMPTY && near[pos] > 0) {
          moves[count] = pos;
          scores[count] = myScore[pos] + oppScore[pos] + center[pos];
          count++;
        }
      }
    }

    this._sortMoves(moves, scores, count);

    const effectiveMax = Math.max(maxMoves, urgentCount + 2);
    return count > effectiveMax ? effectiveMax : count;
  }

  _sortMoves(moves, scores, count) {
    // Insertion sort (blazingly fast for Gomoku's small candidate lists)
    for (let i = 1; i < count; i++) {
      const m = moves[i];
      const s = scores[i];
      let j = i - 1;
      while (j >= 0 && scores[j] < s) {
        moves[j + 1] = moves[j];
        scores[j + 1] = scores[j];
        j--;
      }
      moves[j + 1] = m;
      scores[j + 1] = s;
    }
  }

  // =========================================================================
  // PRINCIPAL VARIATION SEARCH (PVS / NegaScout)
  // =========================================================================

  _pvs(board, depth, alpha, beta, ply, isPV) {
    this.nodes++;
    if ((this.nodes & 1023) === 0 && this._checkTime()) return 0;
    if (ply >= this.maxPly - 1) return board.evaluate(board.turn);

    const me = board.turn;
    const opp = 3 - me;

    // Exact immediate terminal checks (before TT!)
    if (board.fiveCnt[me] > 0) {
      return WIN_SCORE - ply;
    }
    if (board.fiveCnt[opp] >= 2) {
      return -(WIN_SCORE - (ply + 1));
    }

    const origAlpha = alpha;
    const isForcedDefense = board.fiveCnt[opp] === 1;

    // Check immediate unstoppable kill combos (no opp five threat)
    // OPEN_FOUR / DOUBLE_FOUR are guaranteed; FOUR_THREE is guaranteed unless opp has counter-FOUR potential.
    if (!isForcedDefense) {
      if (board.open4Cnt[me] > 0 || board.dbl4Cnt[me] > 0) {
        return WIN_SCORE - (ply + 2);
      }
      if (board.four3Cnt[me] > 0 && board.fourCnt[opp] === 0 && board.open4Cnt[opp] === 0) {
        return WIN_SCORE - (ply + 2);
      }
    }

    // TT Lookup
    let ttMove = -1;
    const ttIdx = board.h1 & TT_MASK;
    if (this.ttFlag[ttIdx] !== 0 && this.ttKey1[ttIdx] === board.h1 && this.ttKey2[ttIdx] === board.h2) {
      ttMove = this.ttMove[ttIdx];
      if (!isPV && this.ttDepth[ttIdx] >= depth) {
        const ttVal = scoreFromTT(this.ttVal[ttIdx], ply);
        const flag = this.ttFlag[ttIdx];
        if (flag === TT_EXACT) return ttVal;
        if (flag === TT_LOWER && ttVal >= beta) return ttVal;
        if (flag === TT_UPPER && ttVal <= alpha) return ttVal;
      }
    }

    // Single forced reply extension: resolve forced 4-blocks even at depth <= 0!
    let ext = 0;
    if (isForcedDefense && ply < 32) {
      ext = 1;
    }

    // Leaf evaluation (+ quick VCF probe in sharp tactical positions!)
    if (depth + ext <= 0) {
      if (!isForcedDefense && board.fourCnt[me] >= 1) {
        const sharp = board.fourCnt[me] >= 2 || (board.open3Cnt[me] + board.sleep3Cnt[me]) >= 2;
        if (sharp) {
          const vcf = this._hasQuickVCF(board, me, 8, 90);
          if (vcf) return WIN_SCORE - (ply + vcf.length);
        }
      }
      return board.evaluate(me);
    }

    // Dynamic beam width (tighter at deep non-PV nodes for huge depth gain!)
    let beam = isPV ? 14 : (depth >= 4 ? 10 : depth >= 2 ? 9 : 7);
    if (ply === 0) beam = 20;

    const count = this._generateMoves(board, ply, ttMove, ply === 0, beam);
    if (count === 0) return 0; // Draw

    const moves = this.moveBufs[ply];
    const myCombo = me === BLACK ? board.comboB : board.comboW;
    const prevMove = board.lastMove();

    let bestScore = -INF;
    let bestMove = moves[0];

    for (let i = 0; i < count; i++) {
      const mv = moves[i];
      const isQuiet = (myCombo[mv] & (COMBO.FOUR | COMBO.OPEN_THREE | COMBO.DOUBLE_THREE)) === 0;

      board.makeMove(mv);

      let score;
      if (i === 0) {
        score = -this._pvs(board, depth - 1 + ext, -beta, -alpha, ply + 1, isPV);
      } else {
        // Late Move Reductions (LMR) for quiet non-forcing moves
        let reduce = 0;
        if (!isPV && !isForcedDefense && depth >= 3 && isQuiet && i >= 4) {
          reduce = 1;
          if (depth >= 5 && i >= 9) reduce = 2;
        }
        // Null-window probe
        score = -this._pvs(board, depth - 1 + ext - reduce, -alpha - 1, -alpha, ply + 1, false);
        // Re-search if reduced move surprised us
        if (reduce > 0 && score > alpha && !this.aborted) {
          score = -this._pvs(board, depth - 1 + ext, -alpha - 1, -alpha, ply + 1, false);
        }
        // Full-window re-search if move improves alpha inside PV
        if (score > alpha && score < beta && !this.aborted) {
          score = -this._pvs(board, depth - 1 + ext, -beta, -alpha, ply + 1, isPV);
        }
      }

      board.undoMove();

      if (this.aborted) return 0;

      if (score > bestScore) {
        bestScore = score;
        bestMove = mv;
        if (score > alpha) {
          alpha = score;
          if (alpha >= beta) {
            // Update killer, countermove, and history heuristics on quiet cutoffs
            if (isQuiet && ply < this.maxPly) {
              if (this.killers1[ply] !== mv) {
                this.killers2[ply] = this.killers1[ply];
                this.killers1[ply] = mv;
              }
              if (prevMove >= 0) this.counterMove[prevMove] = mv;
              this.history[me][mv] += depth * depth;
            }
            break;
          }
        }
      }
    }

    const flag = bestScore <= origAlpha ? TT_UPPER : bestScore >= beta ? TT_LOWER : TT_EXACT;
    this._storeTT(board.h1, board.h2, depth, bestScore, flag, bestMove, ply);
    return bestScore;
  }

  _extractPV(board, firstMove, maxLen = 14) {
    const pv = [];
    const undoCount = { n: 0 };
    const seen = new Set();

    let mv = firstMove;
    while (mv >= 0 && pv.length < maxLen) {
      if (board.grid[mv] !== EMPTY) break;
      const key = `${board.h1}_${board.h2}`;
      if (seen.has(key)) break;
      seen.add(key);

      pv.push(mv);
      const side = board.turn;
      board.makeMove(mv);
      undoCount.n++;
      if (board.isWin(mv, side)) break;

      const idx = board.h1 & TT_MASK;
      if (this.ttFlag[idx] !== 0 && this.ttKey1[idx] === board.h1 && this.ttKey2[idx] === board.h2) {
        mv = this.ttMove[idx];
      } else {
        break;
      }
    }

    for (let i = 0; i < undoCount.n; i++) board.undoMove();
    return pv;
  }

  // =========================================================================
  // MAIN ENTRY POINT: search()
  // =========================================================================

  /**
   * Find the strongest move from the current board position.
   * Options:
   *   timeLimitMs: wall-clock thinking budget (default 2500)
   *   maxDepth: max iterative deepening depth (default 14)
   *   useVCF: enable root VCF solver (default true)
   *   useVCT: enable root VCT solver (default true)
   *   vcfTimeMs: cap for root VCF
   *   vctTimeMs: cap for root VCT
   */
  search(board, options = {}) {
    const startTime = Date.now();
    const timeLimitMs = options.timeLimitMs ?? 2500;
    const maxDepth = options.maxDepth ?? 14;
    const useVCF = options.useVCF ?? true;
    const useVCT = options.useVCT ?? true;

    this.nodes = 0;
    this.vcfNodes = 0;
    this.vctNodes = 0;
    this.aborted = false;
    this.stopTime = startTime + timeLimitMs;
    this._nextGen();
    this._ageHistory();

    const me = board.turn;
    const opp = 3 - me;

    const makeResult = (bestMove, score, depth, winType, pv, candidates = []) => {
      const elapsedMs = Math.max(1, Date.now() - startTime);
      const totalNodes = this.nodes + this.vcfNodes + this.vctNodes;
      return {
        move: bestMove,
        coord: board.posToCoord(bestMove),
        score,
        depth,
        winType,
        mateIn: score > MATE_THRESHOLD ? Math.max(1, WIN_SCORE - score) : (score < -MATE_THRESHOLD ? -Math.max(1, WIN_SCORE + score) : null),
        nodes: totalNodes,
        nps: Math.round((totalNodes * 1000) / elapsedMs),
        elapsedMs,
        pv,
        pvCoords: pv.map((p) => board.posToCoord(p)),
        candidates,
      };
    };

    // 1. Empty board -> Tengen (center)
    if (board.moveCount === 0) {
      const half = (board.size - 1) >> 1;
      const center = board.rcToPos(half, half);
      return makeResult(center, 0, 0, 'OPENING', [center], [{ move: center, coord: board.posToCoord(center), score: 0 }]);
    }

    // 2. Immediate 5-in-a-row win
    const winNow = board.findImmediateWin(me);
    if (winNow !== -1) {
      return makeResult(winNow, WIN_SCORE, 1, 'FIVE', [winNow], [{ move: winNow, coord: board.posToCoord(winNow), score: WIN_SCORE }]);
    }

    // 3. Forced block against opponent's immediate 5 threat
    if (board.fiveCnt[opp] === 1) {
      const block = board.findImmediateWin(opp);
      return makeResult(block, board.evaluate(me), 1, 'BLOCK_FIVE', [block], [{ move: block, coord: board.posToCoord(block), score: 0 }]);
    }

    // 4. Immediate OPEN_FOUR / DOUBLE_FOUR / safe FOUR_THREE win!
    if (board.fiveCnt[opp] === 0 && (board.open4Cnt[me] > 0 || board.dbl4Cnt[me] > 0 || (board.four3Cnt[me] > 0 && board.fourCnt[opp] === 0 && board.open4Cnt[opp] === 0))) {
      const cells = board.cells;
      const myCombo = me === BLACK ? board.comboB : board.comboW;
      let bestKill = -1;
      let bestPrio = -1;
      for (let i = 0; i < cells.length; i++) {
        const pos = cells[i];
        if (board.grid[pos] !== EMPTY) continue;
        const c = myCombo[pos];
        if (c & (COMBO.OPEN_FOUR | COMBO.DOUBLE_FOUR | COMBO.FOUR_THREE)) {
          const prio = (c & COMBO.OPEN_FOUR) ? 3 : (c & COMBO.DOUBLE_FOUR) ? 2 : 1;
          if (prio > bestPrio) {
            bestPrio = prio;
            bestKill = pos;
          }
        }
      }
      if (bestKill !== -1) {
        return makeResult(bestKill, WIN_SCORE - 2, 2, 'KILL_COMBO', [bestKill], [{ move: bestKill, coord: board.posToCoord(bestKill), score: WIN_SCORE - 2 }]);
      }
    }

    // 5. Root VCF solver (finds forced mate via continuous fours!)
    if (useVCF && board.fiveCnt[opp] === 0 && board.fourCnt[me] > 0 && board.moveCount >= 8) {
      const vcfBudget = Math.min(options.vcfTimeMs ?? Math.floor(timeLimitMs * 0.14), 450);
      const vcf = this.findVCF(board, me, 22, 65000, Math.max(40, vcfBudget));
      if (vcf) {
        const sc = WIN_SCORE - vcf.line.length;
        return makeResult(vcf.move, sc, vcf.line.length, 'VCF', vcf.line, [
          { move: vcf.move, coord: board.posToCoord(vcf.move), score: sc },
        ]);
      }
    }

    // 6. Root VCT solver (finds unstoppable forced mate via continuous threes & fours!)
    // Only invoke when we actually have attacking shapes so PVS keeps most of the clock.
    if (
      useVCT &&
      board.fiveCnt[opp] === 0 &&
      board.moveCount >= 10 &&
      (board.dbl3Cnt[me] > 0 || board.open3Cnt[me] >= 2 || (board.fourCnt[me] > 0 && board.open3Cnt[me] > 0))
    ) {
      const remaining = this.stopTime - Date.now();
      if (remaining > 180) {
        const vctBudget = Math.min(options.vctTimeMs ?? Math.floor(remaining * 0.16), 550);
        const vct = this.findVCT(board, me, 9, 40000, Math.max(50, vctBudget));
        if (vct) {
          const sc = WIN_SCORE - vct.line.length;
          return makeResult(vct.move, sc, vct.line.length, 'VCT', vct.line, [
            { move: vct.move, coord: board.posToCoord(vct.move), score: sc },
          ]);
        }
      }
    }

    // 7. Root candidate generation
    const rootCount = this._generateMoves(board, 0, -1, true, 24);
    const rootMoves = Array.from(this.moveBufs[0].slice(0, rootCount));
    if (rootMoves.length === 1) {
      const only = rootMoves[0];
      return makeResult(only, board.evaluate(me), 1, 'FORCED', [only], [{ move: only, coord: board.posToCoord(only), score: 0 }]);
    }

    // 8. Check if opponent threatens a VCF! If so, filter/prioritize moves that defend against it!
    let oppVcfDefenseMoves = null;
    if (useVCF && board.fourCnt[opp] > 0 && Date.now() + 120 < this.stopTime) {
      // Quick probe: simulate a dummy turn flip? Instead inspect all candidate moves!
      // For each root move, after playing it, check if opponent has a short VCF.
      // Only run when position is sharp (opp has >= 2 fours or 1 four + 2 threes)
      const oppSharp = board.fourCnt[opp] >= 2 || (board.fourCnt[opp] >= 1 && (board.open3Cnt[opp] + board.sleep3Cnt[opp]) >= 2);
      if (oppSharp) {
        const safe = [];
        const vcfCheckLimit = Math.min(rootMoves.length, 16);
        for (let i = 0; i < vcfCheckLimit; i++) {
          if (Date.now() + 80 >= this.stopTime) break;
          const mv = rootMoves[i];
          board.makeMove(mv);
          const oppWin = board.fiveCnt[opp] > 0 || board.open4Cnt[opp] > 0 || board.dbl4Cnt[opp] > 0 || board.four3Cnt[opp] > 0;
          const oppHasVCF = !oppWin && this._hasQuickVCF(board, opp, 12, 500) !== null;
          board.undoMove();
          if (!oppWin && !oppHasVCF) {
            safe.push(mv);
          }
        }
        // Only restrict to safe moves if at least one safe defense exists!
        if (safe.length > 0 && safe.length < rootMoves.length) {
          oppVcfDefenseMoves = safe;
        }
      }
    }

    const activeRoot = oppVcfDefenseMoves || rootMoves;

    // 9. Iterative Deepening PVS with Aspiration Windows
    let bestMove = activeRoot[0];
    let bestScore = -INF;
    let completedDepth = 0;
    let stableCount = 0;
    let lastCandidates = activeRoot.slice(0, 6).map((m) => ({ move: m, coord: board.posToCoord(m), score: 0 }));

    for (let depth = 1; depth <= maxDepth; depth++) {
      if (this._checkTime()) break;

      const scoredList = [];
      let alpha = -INF;
      let beta = INF;
      let aspWindow = 180;
      const useAsp = depth >= 4 && Math.abs(bestScore) < MATE_THRESHOLD;

      if (useAsp) {
        alpha = bestScore - aspWindow;
        beta = bestScore + aspWindow;
      }

      // Order activeRoot: previous best move FIRST!
      const ordered = activeRoot.slice();
      const bIdx = ordered.indexOf(bestMove);
      if (bIdx > 0) {
        ordered.splice(bIdx, 1);
        ordered.unshift(bestMove);
      }

      let curBestMove = ordered[0];
      let curBestScore = -INF;

      // Full root search (with aspiration retry loop)
      let done = false;
      while (!done) {
        scoredList.length = 0;
        let localAlpha = alpha;
        curBestScore = -INF;
        curBestMove = ordered[0];

        for (let i = 0; i < ordered.length; i++) {
          const mv = ordered[i];
          board.makeMove(mv);
          let sc;
          if (i === 0) {
            sc = -this._pvs(board, depth - 1, -beta, -localAlpha, 1, true);
          } else {
            sc = -this._pvs(board, depth - 1, -localAlpha - 1, -localAlpha, 1, false);
            if (sc > localAlpha && sc < beta && !this.aborted) {
              sc = -this._pvs(board, depth - 1, -beta, -localAlpha, 1, true);
            }
          }
          board.undoMove();

          if (this.aborted) break;

          scoredList.push({ move: mv, coord: board.posToCoord(mv), score: sc });
          if (sc > curBestScore) {
            curBestScore = sc;
            curBestMove = mv;
            if (sc > localAlpha) localAlpha = sc;
          }
        }

        if (this.aborted) break;

        if (useAsp && (curBestScore <= alpha || curBestScore >= beta)) {
          aspWindow *= 3;
          if (aspWindow > 50000) {
            alpha = -INF;
            beta = INF;
          } else {
            alpha = curBestScore <= alpha ? curBestScore - aspWindow : alpha;
            beta = curBestScore >= beta ? curBestScore + aspWindow : beta;
          }
        } else {
          done = true;
        }
      }

      if (!this.aborted && scoredList.length > 0) {
        if (curBestMove === bestMove && completedDepth > 0) stableCount++;
        else stableCount = 0;

        bestMove = curBestMove;
        bestScore = curBestScore;
        completedDepth = depth;
        scoredList.sort((a, b) => b.score - a.score);
        lastCandidates = scoredList.slice(0, 8);

        // Save root PV entry in TT
        this._storeTT(board.h1, board.h2, depth, bestScore, TT_EXACT, bestMove, 0);

        // Update activeRoot ordering for next iteration
        activeRoot.length = 0;
        for (let i = 0; i < scoredList.length; i++) activeRoot.push(scoredList[i].move);

        if (this.onProgress) {
          const pv = this._extractPV(board, bestMove, 14);
          this.onProgress(makeResult(bestMove, bestScore, completedDepth, 'SEARCH', pv, lastCandidates));
        }

        // Stop early if forced win/loss found!
        if (Math.abs(bestScore) > MATE_THRESHOLD) {
          break;
        }
        const elapsed = Date.now() - startTime;
        // If best move is stable and decisively ahead of #2, stop early!
        if (depth >= 5 && stableCount >= 2 && scoredList.length >= 2) {
          const margin = scoredList[0].score - scoredList[1].score;
          if (margin >= 2500 && elapsed > timeLimitMs * 0.25) {
            break;
          }
        }
        // Soft time stop: avoid starting a much deeper iteration that will just abort
        if (depth >= 4 && elapsed > timeLimitMs * 0.45) {
          break;
        }
      }
    }

    const pv = this._extractPV(board, bestMove, 14);
    const winType = Math.abs(bestScore) > MATE_THRESHOLD ? 'MATE' : 'SEARCH';
    return makeResult(bestMove, bestScore, completedDepth, winType, pv, lastCandidates);
  }
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = SearchEngine;
} else {
  root.GomokuSearch = SearchEngine;
}
})(typeof self !== 'undefined' ? self : this);
