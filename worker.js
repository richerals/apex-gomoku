'use strict';

importScripts(
  'engine/patterns.js?v=2',
  'engine/board.js?v=2',
  'engine/opening.js?v=2',
  'engine/search.js?v=2'
);

const GomokuBoard = self.GomokuBoard;
const GomokuSearch = self.GomokuSearch;
const GomokuOpening = self.GomokuOpening;
const { COMBO } = self.GomokuPatterns;

let engine = new GomokuSearch();

function computeThreats(board) {
  const threats = [];
  for (let i = 0; i < board.cells.length; i++) {
    const pos = board.cells[i];
    if (board.grid[pos] !== 0) continue;
    const cb = board.comboB[pos];
    const cw = board.comboW[pos];
    const bLvl = (cb & COMBO.FIVE) ? 4 : (cb & (COMBO.OPEN_FOUR | COMBO.DOUBLE_FOUR | COMBO.FOUR_THREE)) ? 3 : (cb & COMBO.DOUBLE_THREE) ? 2 : (cb & (COMBO.FOUR | COMBO.OPEN_THREE)) ? 1 : 0;
    const wLvl = (cw & COMBO.FIVE) ? 4 : (cw & (COMBO.OPEN_FOUR | COMBO.DOUBLE_FOUR | COMBO.FOUR_THREE)) ? 3 : (cw & COMBO.DOUBLE_THREE) ? 2 : (cw & (COMBO.FOUR | COMBO.OPEN_THREE)) ? 1 : 0;
    if (bLvl > 0 || wLvl > 0) {
      const [r, c] = board.posToRC(pos);
      threats.push({ r, c, bLvl, wLvl, cb, cw });
    }
  }
  return threats;
}

function buildBoard(size, rule, moves) {
  const board = new GomokuBoard(size, rule);
  for (let i = 0; i < moves.length; i++) {
    const [r, c] = moves[i];
    const pos = board.rcToPos(r, c);
    if (pos >= 0 && board.grid[pos] === 0) board.makeMove(pos);
  }
  return board;
}

function formatResult(board, res, reqId) {
  return {
    type: 'result',
    reqId,
    move: board.posToRC(res.move),
    coord: res.coord,
    score: res.score,
    depth: res.depth,
    winType: res.winType,
    mateIn: res.mateIn,
    nodes: res.nodes,
    nps: res.nps,
    elapsedMs: res.elapsedMs,
    pv: res.pv.map((p) => board.posToRC(p)),
    pvCoords: res.pvCoords,
    candidates: res.candidates.map((cand) => ({
      rc: board.posToRC(cand.move),
      coord: cand.coord,
      score: cand.score,
    })),
    threats: computeThreats(board),
    turn: board.turn,
  };
}

self.onmessage = function (e) {
  const msg = e.data;
  if (msg.type === 'clear') {
    engine.clear();
    return;
  }

  if (msg.type === 'threats') {
    const board = buildBoard(msg.size, msg.rule, msg.moves);
    self.postMessage({ type: 'threats', reqId: msg.reqId, threats: computeThreats(board) });
    return;
  }

  if (msg.type === 'search') {
    const { reqId, size, rule, moves, timeLimitMs, maxDepth, useBook, randomizeBook } = msg;
    const board = buildBoard(size, rule, moves);

    if (useBook) {
      const book = GomokuOpening.lookupOpening(board, { randomize: !!randomizeBook });
      if (book) {
        const res = {
          move: book.move,
          coord: board.posToCoord(book.move),
          score: 0,
          depth: 0,
          winType: `BOOK:${book.name}`,
          mateIn: null,
          nodes: 0,
          nps: 0,
          elapsedMs: 1,
          pv: [book.move],
          pvCoords: [board.posToCoord(book.move)],
          candidates: [{ move: book.move, coord: board.posToCoord(book.move), score: 0 }],
        };
        self.postMessage(formatResult(board, res, reqId));
        return;
      }
    }

    engine.onProgress = (prog) => {
      self.postMessage({
        type: 'progress',
        reqId,
        move: board.posToRC(prog.move),
        coord: prog.coord,
        score: prog.score,
        depth: prog.depth,
        winType: prog.winType,
        mateIn: prog.mateIn,
        nodes: prog.nodes,
        nps: prog.nps,
        elapsedMs: prog.elapsedMs,
        pv: prog.pv.map((p) => board.posToRC(p)),
        pvCoords: prog.pvCoords,
        candidates: prog.candidates.map((cand) => ({
          rc: board.posToRC(cand.move),
          coord: cand.coord,
          score: cand.score,
        })),
        turn: board.turn,
      });
    };

    const res = engine.search(board, {
      timeLimitMs: timeLimitMs || 2500,
      maxDepth: maxDepth || 14,
      useVCF: true,
      useVCT: true,
    });
    engine.onProgress = null;
    self.postMessage(formatResult(board, res, reqId));
  }
};
