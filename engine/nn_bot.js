'use strict';

// Pure-JavaScript inference engine for the trained NumPy GomokuResNet (nn/model.json).
// Zero external dependencies — runs identically in Node.js and the browser!
// Provides two players:
//   1. PureNNBot:  direct 1-ply policy + value network (no search, no hand-coded patterns)
//   2. NNMCTSBot:  AlphaZero-style PUCT Monte Carlo Tree Search guided purely by the NN

const fs = require('fs');
const GomokuBoard = require('./board');

const SIZE = 15;
const CELLS = SIZE * SIZE;

function loadModel(modelPath) {
  const raw = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
  const layers = {};
  for (const [name, info] of Object.entries(raw.weights)) {
    layers[name] = {
      type: info.type,
      cin: info.cin || info.din,
      cout: info.cout || info.dout,
      W: Float32Array.from(info.W),
      b: Float32Array.from(info.b),
    };
  }
  return {
    size: raw.size,
    channels: raw.channels,
    numBlocks: raw.num_blocks,
    params: raw.params,
    layers,
  };
}

class GomokuNN {
  constructor(model) {
    this.model = model;
    this.C = model.channels;
    this.B = model.numBlocks;
    // Reusable activation buffers (zero GC pressure!)
    this.input = new Float32Array(4 * CELLS);
    this.bufA = new Float32Array(this.C * CELLS);
    this.bufB = new Float32Array(this.C * CELLS);
    this.bufC = new Float32Array(this.C * CELLS);
    this.pol1 = new Float32Array(8 * CELLS);
    this.logits = new Float32Array(CELLS);
    this.val1 = new Float32Array(4 * CELLS);
    this.vf = new Float32Array(8);
    this.vh = new Float32Array(24);
  }

  _conv3x3(x, cin, layer, out, relu, residual) {
    const cout = layer.cout;
    const W = layer.W;
    const b = layer.b;
    // W layout: [cin * 9, cout], matching Python's (B*225, cin*9) @ (cin*9, cout)
    // Python im2col order: for ky in 0..2, for kx in 0..2, for c in 0..cin
    // Wait: Python cols = (B, H, W, C, 3, 3) -> reshaped to (B*225, C*9)!
    // So flat index in col is: ((c * 3) + ky) * 3 + kx!
    for (let r = 0; r < SIZE; r++) {
      for (let c = 0; c < SIZE; c++) {
        const hw = r * SIZE + c;
        const outBase = hw * cout; // temporary? Keep HWC inside JS for huge cache speed!
        for (let o = 0; o < cout; o++) {
          let sum = b[o];
          if (residual) sum += residual[outBase + o];
          for (let ci = 0; ci < cin; ci++) {
            const wCi = ci * 9;
            for (let ky = 0; ky < 3; ky++) {
              const nr = r + ky - 1;
              if (nr < 0 || nr >= SIZE) continue;
              const nrBase = nr * SIZE;
              for (let kx = 0; kx < 3; kx++) {
                const nc = c + kx - 1;
                if (nc < 0 || nc >= SIZE) continue;
                const xv = x[(nrBase + nc) * cin + ci];
                if (xv === 0) continue;
                sum += xv * W[(wCi + ky * 3 + kx) * cout + o];
              }
            }
          }
          out[outBase + o] = relu && sum < 0 ? 0 : sum;
        }
      }
    }
  }

  _conv1x1(x, cin, layer, out, relu) {
    const cout = layer.cout;
    const W = layer.W;
    const b = layer.b;
    for (let hw = 0; hw < CELLS; hw++) {
      const xb = hw * cin;
      const ob = hw * cout;
      for (let o = 0; o < cout; o++) {
        let sum = b[o];
        for (let ci = 0; ci < cin; ci++) {
          sum += x[xb + ci] * W[ci * cout + o];
        }
        out[ob + o] = relu && sum < 0 ? 0 : sum;
      }
    }
  }

  /**
   * Run NN forward pass on `board` from `board.turn`'s perspective.
   * Returns { probs: Float32Array(225), value: number in [-1, 1] }.
   */
  forward(board) {
    const me = board.turn;
    const opp = 3 - me;
    const lastPos = board.lastMove();
    const lastIdx = lastPos >= 0 ? (() => {
      const [lr, lc] = board.posToRC(lastPos);
      return lr * SIZE + lc;
    })() : -1;

    // Encode in HWC layout: [myStones, oppStones, lastMove, empty]
    const inp = this.input;
    inp.fill(0);
    for (let r = 0; r < SIZE; r++) {
      for (let c = 0; c < SIZE; c++) {
        const hw = r * SIZE + c;
        const base = hw * 4;
        const v = board.grid[board.rcToPos(r, c)];
        if (v === me) inp[base] = 1;
        else if (v === opp) inp[base + 1] = 1;
        else inp[base + 3] = 1;
        if (hw === lastIdx) inp[base + 2] = 1;
      }
    }

    const L = this.model.layers;
    const C = this.C;

    // Stem
    this._conv3x3(inp, 4, L.stem, this.bufA, true, null);
    let cur = this.bufA;
    let tmp = this.bufB;
    let nxt = this.bufC;

    // Residual blocks
    for (let i = 0; i < this.B; i++) {
      this._conv3x3(cur, C, L[`b${i}_c1`], tmp, true, null);
      this._conv3x3(tmp, C, L[`b${i}_c2`], nxt, true, cur);
      const swap = cur;
      cur = nxt;
      nxt = swap;
    }

    // Policy head
    this._conv1x1(cur, C, L.pol1, this.pol1, true);
    this._conv1x1(this.pol1, 8, L.pol2, this.logits, false);

    // Masked softmax over empty squares
    const probs = new Float32Array(CELLS);
    let maxL = -1e9;
    for (let hw = 0; hw < CELLS; hw++) {
      if (inp[hw * 4 + 3] > 0.5 && this.logits[hw] > maxL) maxL = this.logits[hw];
    }
    let sumExp = 0;
    for (let hw = 0; hw < CELLS; hw++) {
      if (inp[hw * 4 + 3] > 0.5) {
        const e = Math.exp(this.logits[hw] - maxL);
        probs[hw] = e;
        sumExp += e;
      }
    }
    const inv = sumExp > 0 ? 1 / sumExp : 0;
    for (let hw = 0; hw < CELLS; hw++) probs[hw] *= inv;

    // Value head: Conv(C->4, 1x1) -> ReLU -> [mean, max] -> FC(8->24) -> ReLU -> FC(24->1) -> tanh
    this._conv1x1(cur, C, L.val1, this.val1, true);
    const vf = this.vf;
    for (let ci = 0; ci < 4; ci++) {
      let s = 0;
      let mx = -1e9;
      for (let hw = 0; hw < CELLS; hw++) {
        const v = this.val1[hw * 4 + ci];
        s += v;
        if (v > mx) mx = v;
      }
      vf[ci] = s / CELLS;
      vf[4 + ci] = mx;
    }

    const vfc1 = L.val_fc1;
    const vh = this.vh;
    for (let o = 0; o < vfc1.cout; o++) {
      let s = vfc1.b[o];
      for (let i = 0; i < 8; i++) s += vf[i] * vfc1.W[i * vfc1.cout + o];
      vh[o] = s > 0 ? s : 0;
    }

    const vfc2 = L.val_fc2;
    let vpre = vfc2.b[0];
    for (let i = 0; i < vfc1.cout; i++) vpre += vh[i] * vfc2.W[i];
    const value = Math.tanh(vpre);

    return { probs, value };
  }
}

class PureNNBot {
  constructor(model) {
    this.nn = new GomokuNN(model);
  }

  search(board) {
    const t0 = Date.now();
    const { probs, value } = this.nn.forward(board);
    let bestIdx = -1;
    let bestP = -1;
    for (let i = 0; i < CELLS; i++) {
      const r = (i / SIZE) | 0;
      const c = i % SIZE;
      if (board.grid[board.rcToPos(r, c)] === 0 && probs[i] > bestP) {
        bestP = probs[i];
        bestIdx = i;
      }
    }
    const r = (bestIdx / SIZE) | 0;
    const c = bestIdx % SIZE;
    const move = board.rcToPos(r, c);
    return {
      move,
      coord: board.posToCoord(move),
      prob: bestP,
      value,
      elapsedMs: Math.max(1, Date.now() - t0),
      winType: 'NN_POLICY',
    };
  }
}

// AlphaZero-style PUCT MCTS node
class MCTSNode {
  constructor(parent = null, move = -1, prior = 0) {
    this.parent = parent;
    this.move = move;
    this.prior = prior;
    this.visits = 0;
    this.valueSum = 0;
    this.children = null;
    this.terminal = false;
    this.termValue = 0;
  }

  q() {
    return this.visits === 0 ? 0 : this.valueSum / this.visits;
  }
}

class NNMCTSBot {
  constructor(model, options = {}) {
    this.nn = new GomokuNN(model);
    this.cpuct = options.cpuct ?? 1.4;
    this.topK = options.topK ?? 12;
  }

  search(board, sims = 80) {
    const t0 = Date.now();
    const root = new MCTSNode();
    this._expand(root, board);

    // Quick tactical check: if only 1 move wins immediately, take it (fair game-ending rule check)
    const winNow = board.findImmediateWin(board.turn);
    if (winNow !== -1) {
      return {
        move: winNow,
        coord: board.posToCoord(winNow),
        visits: 1,
        value: 1,
        elapsedMs: Math.max(1, Date.now() - t0),
        winType: 'NN_MCTS_WIN',
      };
    }

    for (let s = 0; s < sims; s++) {
      let node = root;
      let depth = 0;

      // Selection (PUCT)
      while (node.children !== null && node.children.length > 0 && !node.terminal) {
        const sqrtN = Math.sqrt(Math.max(1, node.visits));
        let bestChild = null;
        let bestU = -1e9;
        for (let i = 0; i < node.children.length; i++) {
          const ch = node.children[i];
          // ch.valueSum is from the child's side-to-move perspective, so parent maximizes -Q(ch)
          const u = -ch.q() + this.cpuct * ch.prior * (sqrtN / (1 + ch.visits));
          if (u > bestU) {
            bestU = u;
            bestChild = ch;
          }
        }
        node = bestChild;
        const side = board.turn;
        board.makeMove(node.move);
        depth++;
        if (board.isWin(node.move, side)) {
          node.terminal = true;
          // From node's (next player's) perspective, the side who just moved won -> -1
          node.termValue = -1;
          break;
        }
        if (board.moveCount >= CELLS) {
          node.terminal = true;
          node.termValue = 0;
          break;
        }
      }

      // Expansion & evaluation
      let leafVal;
      if (node.terminal) {
        leafVal = node.termValue;
      } else {
        leafVal = this._expand(node, board);
      }

      // Backpropagation (flipping sign at each ply)
      let v = leafVal;
      while (node !== null) {
        node.visits++;
        node.valueSum += v;
        v = -v;
        node = node.parent;
      }

      // Restore board
      for (let i = 0; i < depth; i++) board.undoMove();
    }

    let bestChild = root.children[0];
    for (let i = 1; i < root.children.length; i++) {
      if (root.children[i].visits > bestChild.visits) bestChild = root.children[i];
    }

    return {
      move: bestChild.move,
      coord: board.posToCoord(bestChild.move),
      visits: bestChild.visits,
      value: -bestChild.q(),
      elapsedMs: Math.max(1, Date.now() - t0),
      winType: 'NN_MCTS',
    };
  }

  _expand(node, board) {
    const { probs, value } = this.nn.forward(board);
    // Keep top-K empty cells by prior probability (renormalized)
    const cands = [];
    for (let i = 0; i < CELLS; i++) {
      const r = (i / SIZE) | 0;
      const c = i % SIZE;
      const pos = board.rcToPos(r, c);
      if (board.grid[pos] === 0 && board.near[pos] > 0) {
        cands.push({ pos, p: probs[i] });
      }
    }
    if (cands.length === 0) {
      const center = board.rcToPos(7, 7);
      node.children = [new MCTSNode(node, center, 1.0)];
      return value;
    }
    cands.sort((a, b) => b.p - a.p);
    const k = Math.min(this.topK, cands.length);
    let sumP = 0;
    for (let i = 0; i < k; i++) sumP += cands[i].p;
    const inv = sumP > 0 ? 1 / sumP : 1 / k;
    node.children = new Array(k);
    for (let i = 0; i < k; i++) {
      node.children[i] = new MCTSNode(node, cands[i].pos, sumP > 0 ? cands[i].p * inv : inv);
    }
    return value;
  }
}

module.exports = { loadModel, GomokuNN, PureNNBot, NNMCTSBot };
