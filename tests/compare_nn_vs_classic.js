'use strict';

// Head-to-head comparison: Neural Network (Pure Policy & PUCT-MCTS)
// vs Classical ApexGomoku (PVS + VCF + VCT) and shallow baseline!

const path = require('path');
const { GomokuBoard, SearchEngine } = require('../engine');
const { loadModel, PureNNBot, NNMCTSBot } = require('../engine/nn_bot');

const modelPath = path.join(__dirname, '..', 'nn', 'model.json');
const model = loadModel(modelPath);
console.log(`Loaded NN model: ${model.params.toLocaleString()} params (C=${model.channels}, blocks=${model.numBlocks})\n`);

const pureNN = new PureNNBot(model);
const nnMcts = new NNMCTSBot(model, { cpuct: 1.4, topK: 10 });
const classic = new SearchEngine();
const shallow = new SearchEngine();

const OPENINGS = [
  ['H8', 'G7'],
  ['H8', 'I9'],
  ['H8', 'H9'],
  ['H8', 'G8'],
  ['H8', 'I7'],
  ['H8', 'G9'],
];

function playMatch(nameA, fnA, nameB, fnB, openings = OPENINGS) {
  let wA = 0, wB = 0, draws = 0;
  let totalMoves = 0, timeA = 0, movesA = 0, timeB = 0, movesB = 0;

  for (let g = 0; g < openings.length; g++) {
    const b = new GomokuBoard(15, 'freestyle');
    for (const c of openings[g]) b.makeMove(b.coordToPos(c));
    const aSide = (g % 2 === 0) ? 1 : 2;

    while (b.moveCount < 160) {
      const isA = b.turn === aSide;
      const t0 = Date.now();
      const res = isA ? fnA(b) : fnB(b);
      const dt = Date.now() - t0;
      if (isA) { timeA += dt; movesA++; } else { timeB += dt; movesB++; }

      const side = b.turn;
      b.makeMove(res.move);
      if (b.isWin(res.move, side)) {
        if (side === aSide) wA++; else wB++;
        totalMoves += b.moveCount;
        console.log(`  G${g + 1} (${nameA}=${aSide === 1 ? 'B' : 'W'}): ${side === aSide ? nameA : nameB} wins in ${b.moveCount} moves`);
        break;
      }
      if (b.moveCount === 160) {
        draws++;
        totalMoves += b.moveCount;
        console.log(`  G${g + 1}: Draw at 160 moves`);
      }
    }
  }

  const avgMsA = (timeA / Math.max(1, movesA)).toFixed(1);
  const avgMsB = (timeB / Math.max(1, movesB)).toFixed(1);
  console.log(`=> ${nameA} vs ${nameB}: ${wA} - ${wB} - ${draws} (avg ${avgMsA}ms vs ${avgMsB}ms/move)\n`);
  return { wA, wB, draws, avgMsA, avgMsB };
}

console.log('=== 1. Pure NN (1-ply Policy) vs Classic Shallow (depth 2, no VCF/VCT) ===');
playMatch(
  'PureNN',
  (b) => pureNN.search(b),
  'Classic-d2',
  (b) => shallow.search(b, { timeLimitMs: 250, maxDepth: 2, useVCF: false, useVCT: false })
);

console.log('=== 2. NN + MCTS (60 sims) vs Pure NN (1-ply) ===');
playMatch(
  'NN-MCTS60',
  (b) => nnMcts.search(b, 60),
  'PureNN',
  (b) => pureNN.search(b)
);

console.log('=== 3. NN + MCTS (60 sims) vs Classic Shallow (depth 2, no VCF/VCT) ===');
playMatch(
  'NN-MCTS60',
  (b) => nnMcts.search(b, 60),
  'Classic-d2',
  (b) => shallow.search(b, { timeLimitMs: 250, maxDepth: 2, useVCF: false, useVCT: false })
);

console.log('=== 4. NN + MCTS (60 sims) vs ApexGomoku Classic (0.4s, PVS+VCF+VCT) ===');
playMatch(
  'NN-MCTS60',
  (b) => nnMcts.search(b, 60),
  'ApexClassic',
  (b) => classic.search(b, { timeLimitMs: 400, maxDepth: 10, useVCF: true, useVCT: true })
);

// === 5. Tactical Puzzle Accuracy Comparison ===
console.log('=== 5. Tactical Puzzle Accuracy (Same Puzzles for All!) ===');
function setupPuzzle(black, white, turn = 1) {
  const b = new GomokuBoard(15, 'freestyle');
  const maxLen = Math.max(black.length, white.length);
  for (let i = 0; i < maxLen; i++) {
    if (i < black.length) { b.turn = 1; b.makeMove(b.coordToPos(black[i])); }
    if (i < white.length) { b.turn = 2; b.makeMove(b.coordToPos(white[i])); }
  }
  if (b.turn !== turn) {
    b.turn = turn;
    b.h1 = (b.h1 ^ b.zobTurn1) >>> 0;
    b.h2 = (b.h2 ^ b.zobTurn2) >>> 0;
  }
  return b;
}

const PUZZLES = [
  { name: 'Win in 1 (FIVE)', b: ['H8', 'I8', 'J8', 'K8'], w: ['H10', 'I10', 'J10', 'K10'], ok: ['G8', 'L8'] },
  { name: 'Block opp FOUR', b: ['H8', 'I9', 'J10'], w: ['A10', 'B10', 'C10', 'D10'], ok: ['E10'] },
  { name: 'Split FOUR win', b: ['G8', 'I8', 'J8', 'K8'], w: ['A1', 'A2', 'B1', 'C1'], ok: ['H8'] },
  { name: 'Block opp OPEN-3', b: ['A1', 'B1', 'C2', 'D3'], w: ['G8', 'H8', 'I8'], ok: ['F8', 'J8'] },
  { name: 'Double-Four (4+4)', b: ['E8', 'F8', 'G8', 'H5', 'H6', 'H7'], w: ['D8', 'H4', 'A1', 'A2', 'B1', 'C2'], ok: ['H8'] },
  { name: 'Four-Three (4+3)', b: ['E8', 'F8', 'G8', 'H6', 'H7'], w: ['D8', 'A1', 'C2', 'E1', 'G3'], ok: ['H8'] },
  { name: '5-ply VCF', b: ['E10', 'F10', 'G10', 'H7', 'H8', 'J9', 'K9', 'L9'], w: ['D10', 'H6', 'M9', 'A1', 'C2', 'E1', 'B14', 'O2'], ok: ['H10', 'H9'] },
  { name: '7-ply VCF', b: ['C10', 'D10', 'E10', 'F8', 'F9', 'G7', 'H7', 'I4', 'I5', 'I6'], w: ['B10', 'F11', 'J7', 'I3', 'G8', 'E9', 'H6', 'A1', 'A15', 'O1'], ok: ['F10'] },
];

let sNN = 0, sMCTS = 0, sClassic = 0;
for (const pz of PUZZLES) {
  const b1 = setupPuzzle(pz.b, pz.w, 1);
  const b2 = setupPuzzle(pz.b, pz.w, 1);
  const b3 = setupPuzzle(pz.b, pz.w, 1);
  const rNN = pureNN.search(b1).coord;
  const rMCTS = nnMcts.search(b2, 60).coord;
  const rCl = classic.search(b3, { timeLimitMs: 400, maxDepth: 10, useVCF: true, useVCT: true }).coord;
  const o1 = pz.ok.includes(rNN), o2 = pz.ok.includes(rMCTS), o3 = pz.ok.includes(rCl);
  if (o1) sNN++; if (o2) sMCTS++; if (o3) sClassic++;
  console.log(`  ${pz.name.padEnd(20)} | NN=${rNN.padEnd(3)} ${o1 ? 'PASS' : 'MISS'} | MCTS=${rMCTS.padEnd(3)} ${o2 ? 'PASS' : 'MISS'} | Classic=${rCl.padEnd(3)} ${o3 ? 'PASS' : 'MISS'}`);
}
console.log(`\nPuzzle Score: PureNN ${sNN}/${PUZZLES.length} | NN-MCTS60 ${sMCTS}/${PUZZLES.length} | ApexClassic ${sClassic}/${PUZZLES.length}`);
