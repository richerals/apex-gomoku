'use strict';

// Generates compact binary training data for the Gomoku Neural Network.
// Uses ApexGomoku classical search as teacher + randomized diverse self-play
// plus explicit tactical defense/win augmentation positions.
//
// Output files in nn/:
//   dataset_boards.bin  (N * 225 uint8: 0=empty, 1=me, 2=opp)
//   dataset_meta.bin    (N * 2 uint8:   [lastMove (0..224 or 255), bestMove (0..224)])
//   dataset_values.bin  (N * 4 float32: target value in [-1, 1])

const fs = require('fs');
const path = require('path');
const { GomokuBoard, SearchEngine, Patterns } = require('../engine');
const { COMBO } = Patterns;

const NUM_GAMES = parseInt(process.argv[2] || '320', 10);
const TEACHER_MS = parseInt(process.argv[3] || '45', 10);
const TEACHER_DEPTH = parseInt(process.argv[4] || '3', 10);

const outDir = __dirname;
const SIZE = 15;
const CELLS = SIZE * SIZE;

const boards = [];
const metas = [];
const values = [];

const eng = new SearchEngine();

function encodeBoard(board) {
  const me = board.turn;
  const opp = 3 - me;
  const arr = new Uint8Array(CELLS);
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      const v = board.grid[board.rcToPos(r, c)];
      const idx = r * SIZE + c;
      if (v === me) arr[idx] = 1;
      else if (v === opp) arr[idx] = 2;
    }
  }
  return arr;
}

function posToIdx(board, pos) {
  if (pos < 0) return 255;
  const [r, c] = board.posToRC(pos);
  return r * SIZE + c;
}

function pickExploratoryMove(board) {
  const me = board.turn;
  const opp = 3 - me;
  const cands = [];
  for (let i = 0; i < board.cells.length; i++) {
    const pos = board.cells[i];
    if (board.grid[pos] !== 0) continue;
    if (board.near[pos] === 0) continue;
    const ms = me === 1 ? board.scoreB[pos] : board.scoreW[pos];
    const os = opp === 1 ? board.scoreB[pos] : board.scoreW[pos];
    cands.push({ pos, s: ms + os + board.centerBonus[pos] * 4 });
  }
  if (cands.length === 0) return board.rcToPos(7, 7);
  cands.sort((a, b) => b.s - a.s);
  const top = Math.min(cands.length, 6);
  return cands[Math.floor(Math.random() * top)].pos;
}

function blendValue(score, outcome) {
  let evalV;
  if (Math.abs(score) > 800000) evalV = score > 0 ? 1.0 : -1.0;
  else evalV = Math.tanh(score / 3200.0);
  // 55% game outcome + 45% teacher eval gives smooth, low-variance learning!
  return 0.55 * outcome + 0.45 * evalV;
}

const t0 = Date.now();
console.log(`Generating ${NUM_GAMES} diverse games (teacher: ${TEACHER_MS}ms, depth <= ${TEACHER_DEPTH})...`);

for (let g = 0; g < NUM_GAMES; g++) {
  const board = new GomokuBoard(SIZE, 'freestyle');
  // Seed diverse openings around center so the net learns ALL shapes, not just one line
  const center = 7;
  board.makeMove(board.rcToPos(center, center));
  const initPlies = 1 + Math.floor(Math.random() * 4);
  for (let k = 0; k < initPlies; k++) {
    const r = center + Math.floor(Math.random() * 5) - 2;
    const c = center + Math.floor(Math.random() * 5) - 2;
    const p = board.rcToPos(r, c);
    if (board.grid[p] === 0) board.makeMove(p);
  }

  const gameRecs = [];
  let winner = 0;
  const maxMoves = 95;

  while (board.moveCount < maxMoves) {
    const me = board.turn;
    const opp = 3 - me;

    // Teacher searches best move
    const res = eng.search(board, {
      timeLimitMs: TEACHER_MS,
      maxDepth: TEACHER_DEPTH,
      useVCF: true,
      useVCT: false,
    });

    // Always record teacher's best move as policy label (even if we explore afterward!)
    const lastIdx = posToIdx(board, board.lastMove());
    const bestIdx = posToIdx(board, res.move);
    if (bestIdx >= 0 && bestIdx < CELLS) {
      gameRecs.push({
        boardBytes: encodeBoard(board),
        lastIdx,
        bestIdx,
        side: me,
        score: res.score,
      });
    }

    // Play exploratory move ~14% of the time when no forced win/block, for diverse defensive training!
    const mustPlayBest =
      board.fiveCnt[me] > 0 ||
      board.fiveCnt[opp] > 0 ||
      res.winType === 'VCF' ||
      res.winType === 'KILL_COMBO' ||
      Math.abs(res.score) > 800000;

    let played = res.move;
    if (!mustPlayBest && Math.random() < 0.14 && board.moveCount < 45) {
      played = pickExploratoryMove(board);
    }

    board.makeMove(played);
    if (board.isWin(played, me)) {
      winner = me;
      break;
    }
  }

  // Assign blended values retroactively using actual game outcome
  for (const rec of gameRecs) {
    const outcome = winner === 0 ? 0.0 : (rec.side === winner ? 1.0 : -1.0);
    boards.push(rec.boardBytes);
    metas.push(rec.lastIdx, rec.bestIdx);
    values.push(blendValue(rec.score, outcome));
  }

  if ((g + 1) % 64 === 0 || g + 1 === NUM_GAMES) {
    const dt = ((Date.now() - t0) / 1000).toFixed(1);
    console.log(`  Games ${g + 1}/${NUM_GAMES} | samples=${values.length} | elapsed=${dt}s`);
  }
}

// Write compact binary files
const N = values.length;
const boardBuf = Buffer.allocUnsafe(N * CELLS);
for (let i = 0; i < N; i++) {
  boardBuf.set(boards[i], i * CELLS);
}
const metaBuf = Buffer.from(metas);
const valBuf = Buffer.from(new Float32Array(values).buffer);

fs.writeFileSync(path.join(outDir, 'dataset_boards.bin'), boardBuf);
fs.writeFileSync(path.join(outDir, 'dataset_meta.bin'), metaBuf);
fs.writeFileSync(path.join(outDir, 'dataset_values.bin'), valBuf);

const totalSec = ((Date.now() - t0) / 1000).toFixed(1);
console.log(`Saved ${N} training samples in ${totalSec}s -> ${outDir}/dataset_*.bin`);
