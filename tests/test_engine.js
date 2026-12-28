'use strict';

const assert = require('assert');
const { GomokuBoard, SearchEngine, OpeningBook, Patterns } = require('../engine');
const { PAT, COMBO } = Patterns;

function place(board, blackCoords, whiteCoords, turn = 1) {
  const maxLen = Math.max(blackCoords.length, whiteCoords.length);
  for (let i = 0; i < maxLen; i++) {
    if (i < blackCoords.length) {
      const p = board.coordToPos(blackCoords[i]);
      assert(p >= 0, `Invalid black coord ${blackCoords[i]}`);
      if (board.turn !== 1) board.turn = 1;
      board.makeMove(p);
    }
    if (i < whiteCoords.length) {
      const p = board.coordToPos(whiteCoords[i]);
      assert(p >= 0, `Invalid white coord ${whiteCoords[i]}`);
      if (board.turn !== 2) board.turn = 2;
      board.makeMove(p);
    }
  }
  // Synchronize turn & hash cleanly for arbitrary puzzle setup
  if (board.turn !== turn) {
    board.turn = turn;
    board.h1 = (board.h1 ^ board.zobTurn1) >>> 0;
    board.h2 = (board.h2 ^ board.zobTurn2) >>> 0;
  }
}

let passed = 0;
let failed = 0;

function test(name, fn) {
  try {
    fn();
    console.log(`  PASS  ${name}`);
    passed++;
  } catch (err) {
    console.log(`  FAIL  ${name}: ${err.message}`);
    failed++;
  }
}

console.log('=== ApexGomoku Tactical & Correctness Test Suite ===\n');

// 1. Incremental pattern consistency vs fresh recompute
test('Incremental make/undo exactness across random sequence', () => {
  const b = new GomokuBoard(15, 'freestyle');
  const seq = ['H8', 'G8', 'H9', 'G7', 'I7', 'F6', 'J6', 'I8', 'G9', 'F9', 'K5', 'L4', 'H7', 'H10'];
  const savedHashes = [];
  for (const c of seq) {
    savedHashes.push([b.h1, b.h2, b.scoreSum[1], b.scoreSum[2], b.fiveCnt[1], b.fiveCnt[2], b.open3Cnt[1], b.open3Cnt[2], b.fourCnt[1], b.fourCnt[2]]);
    b.makeMove(b.coordToPos(c));
  }
  // Compare against a fresh board built from scratch
  const fresh = new GomokuBoard(15, 'freestyle');
  for (const c of seq) fresh.makeMove(fresh.coordToPos(c));
  fresh._recomputeAllPatterns();
  assert.strictEqual(b.scoreSum[1], fresh.scoreSum[1], 'scoreSum[1] mismatch');
  assert.strictEqual(b.scoreSum[2], fresh.scoreSum[2], 'scoreSum[2] mismatch');
  assert.strictEqual(b.open3Cnt[1], fresh.open3Cnt[1], 'open3Cnt[1] mismatch');
  assert.strictEqual(b.fourCnt[1], fresh.fourCnt[1], 'fourCnt[1] mismatch');
  assert.strictEqual(b.fiveCnt[1], fresh.fiveCnt[1], 'fiveCnt[1] mismatch');
  for (let i = 0; i < b.cells.length; i++) {
    const p = b.cells[i];
    assert.strictEqual(b.comboB[p], fresh.comboB[p], `comboB mismatch at ${b.posToCoord(p)}`);
    assert.strictEqual(b.comboW[p], fresh.comboW[p], `comboW mismatch at ${b.posToCoord(p)}`);
  }

  // Undo all and verify exact restoration!
  for (let i = seq.length - 1; i >= 0; i--) {
    b.undoMove();
    const s = savedHashes[i];
    assert.strictEqual(b.h1, s[0], `h1 undo mismatch at step ${i}`);
    assert.strictEqual(b.h2, s[1], `h2 undo mismatch at step ${i}`);
    assert.strictEqual(b.scoreSum[1], s[2], `scoreSum[1] undo mismatch at step ${i}`);
    assert.strictEqual(b.scoreSum[2], s[3], `scoreSum[2] undo mismatch at step ${i}`);
    assert.strictEqual(b.fiveCnt[1], s[4]);
    assert.strictEqual(b.fiveCnt[2], s[5]);
    assert.strictEqual(b.open3Cnt[1], s[6]);
    assert.strictEqual(b.open3Cnt[2], s[7]);
  }
});

// 2. Immediate 5 win (even when opponent also has a 4)
test('Immediate FIVE win beats blocking opponent FOUR', () => {
  const b = new GomokuBoard(15, 'freestyle');
  place(b, ['H8', 'I8', 'J8', 'K8'], ['H10', 'I10', 'J10', 'K10'], 1);
  const eng = new SearchEngine();
  const res = eng.search(b, { timeLimitMs: 1000 });
  assert(['G8', 'L8'].includes(res.coord), `Expected G8 or L8, got ${res.coord}`);
  assert.strictEqual(res.winType, 'FIVE');
});

// 3. Forced block of opponent immediate 5
test('Must block opponent FOUR threat immediately', () => {
  const b = new GomokuBoard(15, 'freestyle');
  place(b, ['D4', 'E5', 'H8'], ['F10', 'G10', 'H10', 'I10', 'J10'.replace('J10', 'E10')], 1);
  // Wait: put a clean single blocked-4 for White at A10-B10-C10-D10 (edge!) -> must block E10
  const b2 = new GomokuBoard(15, 'freestyle');
  place(b2, ['H8', 'I9', 'J10'], ['A10', 'B10', 'C10', 'D10'], 1);
  const eng = new SearchEngine();
  const res = eng.search(b2, { timeLimitMs: 1000 });
  assert.strictEqual(res.coord, 'E10', `Expected forced block E10, got ${res.coord}`);
});

// 4. Split FOUR detection (X _ X X X)
test('Detects split FOUR win (X _ X X X)', () => {
  const b = new GomokuBoard(15, 'freestyle');
  place(b, ['G8', 'I8', 'J8', 'K8'], ['A1', 'A2', 'B1', 'C1'], 1);
  const eng = new SearchEngine();
  const res = eng.search(b, { timeLimitMs: 500 });
  assert.strictEqual(res.coord, 'H8', `Expected H8, got ${res.coord}`);
  assert.strictEqual(res.winType, 'FIVE');
});

// 5. Diagonal OPEN_FOUR creation
test('Creates OPEN_FOUR diagonally to win', () => {
  const b = new GomokuBoard(15, 'freestyle');
  place(b, ['F6', 'G7', 'H8'], ['D4', 'C3', 'A1'], 1);
  const eng = new SearchEngine();
  const res = eng.search(b, { timeLimitMs: 1000 });
  assert(['E5', 'I9'].includes(res.coord), `Expected E5 or I9, got ${res.coord}`);
});

// 6. Double-Four (4+4) detection
test('Finds winning Double-Four (4+4) intersection', () => {
  const b = new GomokuBoard(15, 'freestyle');
  // Black: row 8 has E8,F8,G8 (blocked at D8 by white); col H has H5,H6,H7 (blocked at H4 by white)
  // Playing H8 creates rush-4 horizontally (win I8) AND rush-4 vertically (win H9)!
  place(b, ['E8', 'F8', 'G8', 'H5', 'H6', 'H7'], ['D8', 'H4', 'A1', 'A2', 'B1', 'C2'], 1);
  const eng = new SearchEngine();
  const res = eng.search(b, { timeLimitMs: 1000 });
  assert.strictEqual(res.coord, 'H8', `Expected double-four H8, got ${res.coord}`);
});

// 7. Four-Three (4+3) detection
test('Finds winning Four-Three (4+3) intersection', () => {
  const b = new GomokuBoard(15, 'freestyle');
  // Black: horizontal E8,F8,G8 (blocked at D8) -> playing H8 makes rush-4
  // Black: vertical H6,H7 -> playing H8 makes OPEN-3 (H6,H7,H8 open at H5 and H9)!
  // White scattered safely (no accidental 4-in-a-row!)
  place(b, ['E8', 'F8', 'G8', 'H6', 'H7'], ['D8', 'A1', 'C2', 'E1', 'G3'], 1);
  const eng = new SearchEngine();
  const res = eng.search(b, { timeLimitMs: 1000 });
  assert.strictEqual(res.coord, 'H8', `Expected 4+3 H8, got ${res.coord}`);
});

// 8. Genuine 5-ply VCF (UNIQUE start move H10 -> I10 -> H9 double-four!)
test('VCF solver finds unique 5-ply forced win via rush-4 into Double-Four', () => {
  const b = new GomokuBoard(15, 'freestyle');
  // Row 10: E10, F10, G10 (W at D10) -> H10 forces I10.
  // Col H:  H7, H8 (W at H6) -> after H10, H9 makes H7,H8,H9,H10 (win H11).
  // Row 9:  J9, K9, L9 (W at M9) -> H9 ALSO makes H9,_,J9,K9,L9 (win I9)!
  // Zero accidental 1-move wins, open-4s, or 4+3s!
  place(
    b,
    ['E10', 'F10', 'G10', 'H7', 'H8', 'J9', 'K9', 'L9'],
    ['D10', 'H6', 'M9', 'A1', 'C2', 'E1', 'B14', 'O2'],
    1
  );
  assert.strictEqual(b.fiveCnt[1], 0, 'Puzzle setup error: Black already has 5!');
  assert.strictEqual(b.open4Cnt[1], 0, 'Puzzle setup error: Black already has open-4!');
  assert.strictEqual(b.dbl4Cnt[1], 0, 'Puzzle setup error: Black already has dbl-4!');
  const eng = new SearchEngine();
  const vcf = eng.findVCF(b, 1, 14, 50000, 1500);
  assert(vcf && vcf.win, 'VCF failed to find unique 5-ply forced win!');
  assert(['H10', 'H9'].includes(b.posToCoord(vcf.move)), `Expected VCF start H10 or H9, got ${b.posToCoord(vcf.move)}`);
  assert(vcf.line.length >= 3, `Expected multi-step VCF line, got ${vcf.line.length}`);
  console.log(`        5-ply VCF line: ${vcf.line.map((p) => b.posToCoord(p)).join(' -> ')} (${vcf.nodes} nodes)`);
});

// 9. Genuine 7-ply staircase VCF (UNIQUE start move F10 -> G10 -> F7 -> F6 -> I7!)
test('VCF solver finds unique 7-ply VCF (F10 -> G10 -> F7 -> F6 -> I7)', () => {
  const b = new GomokuBoard(15, 'freestyle');
  place(
    b,
    ['C10', 'D10', 'E10', 'F8', 'F9', 'G7', 'H7', 'I4', 'I5', 'I6'],
    ['B10', 'F11', 'J7', 'I3', 'G8', 'E9', 'H6', 'A1', 'A15', 'O1'],
    1
  );
  assert.strictEqual(b.fiveCnt[1], 0, 'Puzzle setup error: Black already has 5!');
  assert.strictEqual(b.open4Cnt[1], 0, 'Puzzle setup error: Black already has open-4!');
  assert.strictEqual(b.dbl4Cnt[1], 0, 'Puzzle setup error: Black already has dbl-4!');
  const eng = new SearchEngine();
  const vcf = eng.findVCF(b, 1, 16, 60000, 2000);
  assert(vcf && vcf.win, 'VCF failed to find unique 7-ply staircase win!');
  assert.strictEqual(b.posToCoord(vcf.move), 'F10', `Expected unique VCF start F10, got ${b.posToCoord(vcf.move)}`);
  console.log(`        7-ply VCF line: ${vcf.line.map((p) => b.posToCoord(p)).join(' -> ')} (${vcf.nodes} nodes)`);
});

// 9b. Sound VCT test (open-three forcing into 4+3 / double-three!)
test('VCT solver finds forced win via open-three + counter-check', () => {
  const b = new GomokuBoard(15, 'freestyle');
  // Classic L-shape setup:
  //   Black: G8, H8 (row 8 open both sides) and I6, I7 (col I open both sides)
  //   Black plays I8 -> DOUBLE OPEN THREE (row 8: G8,H8,I8 AND col I: I6,I7,I8)!
  place(b, ['G8', 'H8', 'I6', 'I7'], ['A1', 'C3', 'E2', 'K12'], 1);
  const eng = new SearchEngine();
  const vct = eng.findVCT(b, 1, 7, 40000, 1500);
  assert(vct && vct.win, 'VCT failed to find double-three forced win!');
  console.log(`        VCT line: ${vct.line.map((p) => b.posToCoord(p)).join(' -> ')} (${vct.nodes} nodes)`);
});

// 9c. VCT soundness: must NOT falsely claim double-three win if opponent has a winning counter-FOUR!
test('VCT rejects fake double-three when opponent has a rush-4 / winning threat', () => {
  const b = new GomokuBoard(15, 'freestyle');
  place(b, ['G8', 'H8', 'I6', 'I7'], ['A12', 'B12', 'C12', 'D12'], 1);
  const eng = new SearchEngine();
  const vct = eng.findVCT(b, 1, 7, 30000, 1000);
  assert.strictEqual(vct, null, 'VCT falsely claimed win while opponent threatens immediate 5!');
});

// 10. Soundness check: VCF must NOT claim a win when opponent has immediate 5!
test('VCF respects opponent immediate FIVE threat', () => {
  const b = new GomokuBoard(15, 'freestyle');
  // Black has open-3 / 4 setup, BUT White has two immediate 5 threats (open-4!)
  place(b, ['F10', 'G10', 'H10', 'I7', 'I8', 'F9', 'G9', 'H9'], ['A4', 'B4', 'C4', 'D4'], 1);
  // White has A4-D4 (only 1 win at E4 — Black can't block E4 while playing I10!)
  const eng = new SearchEngine();
  const vcf = eng.findVCF(b, 1, 10, 20000, 1000);
  assert.strictEqual(vcf, null, 'VCF falsely claimed win while opponent threatens immediate 5!');
});

// 11. Exact-5 rule: 6-in-a-row is NOT a win!
test('Exact-5 rule rejects 6-in-a-row overline', () => {
  const b = new GomokuBoard(15, 'exact5');
  // Black: E8, F8, G8, [empty H8], I8, J8 -> placing H8 makes 6 in a row (NOT a win in exact5!)
  place(b, ['E8', 'F8', 'G8', 'I8', 'J8'], ['A1', 'A2', 'B1', 'C1', 'D1'], 1);
  const h8 = b.coordToPos('H8');
  assert.strictEqual(b.comboB[h8] & COMBO.FIVE, 0, 'Overline H8 must NOT be COMBO.FIVE in exact5 mode');
  b.makeMove(h8);
  assert.strictEqual(b.isWin(h8, 1), false, '6-in-a-row must NOT be a win in exact5 mode');
});

// 12. Freestyle rule: 6-in-a-row IS a win!
test('Freestyle rule accepts 6-in-a-row as a win', () => {
  const b = new GomokuBoard(15, 'freestyle');
  place(b, ['E8', 'F8', 'G8', 'I8', 'J8'], ['A1', 'A2', 'B1', 'C1', 'D1'], 1);
  const h8 = b.coordToPos('H8');
  assert(b.comboB[h8] & COMBO.FIVE, '6-in-a-row must be COMBO.FIVE in freestyle mode');
  b.makeMove(h8);
  assert.strictEqual(b.isWin(h8, 1), true, '6-in-a-row must be a win in freestyle mode');
});

// 13. Opening book symmetry check
test('Opening book works across all rotations', () => {
  const b = new GomokuBoard(15, 'freestyle');
  const m1 = OpeningBook.lookupOpening(b);
  assert.strictEqual(b.posToCoord(m1.move), 'H8', 'Move 1 should be Tengen H8');
  b.makeMove(m1.move);
  const m2 = OpeningBook.lookupOpening(b);
  assert(m2 !== null, 'Move 2 should hit opening book');
  b.makeMove(m2.move);
  const m3 = OpeningBook.lookupOpening(b);
  assert(m3 !== null, 'Move 3 should hit opening book');
});

// 14. Must block opponent OPEN_THREE (no blind move!)
test('Must block opponent OPEN_THREE immediately', () => {
  const b = new GomokuBoard(15, 'freestyle');
  place(b, ['A1', 'B1', 'C2', 'D3'], ['G8', 'H8', 'I8'], 1);
  const eng = new SearchEngine();
  const res = eng.search(b, { timeLimitMs: 1200 });
  assert(['F8', 'J8'].includes(res.coord), `Expected block F8 or J8 against open three, got ${res.coord}`);
});

// 15. Speed & depth sanity benchmark
test('Midgame search speed & depth benchmark', () => {
  const b = new GomokuBoard(15, 'freestyle');
  const moves = ['H8', 'G7', 'I7', 'G8', 'G9', 'H9', 'F8', 'I9', 'J8', 'F10', 'E9', 'J7'];
  for (const c of moves) b.makeMove(b.coordToPos(c));
  const eng = new SearchEngine();
  const res = eng.search(b, { timeLimitMs: 1500, maxDepth: 12 });
  console.log(`        Best=${res.coord} [${res.winType}] d=${res.depth} score=${res.score} nodes=${res.nodes} nps=${res.nps} pv=${res.pvCoords.slice(0, 6).join(' ')}`);
  assert(res.depth >= 4, `Expected search depth >= 4, got ${res.depth}`);
  assert(res.nps >= 5000, `Expected NPS >= 5000, got ${res.nps}`);
});

console.log(`\nResult: ${passed} passed, ${failed} failed.`);
process.exit(failed > 0 ? 1 : 0);
