'use strict';

const readline = require('readline');
const GomokuBoard = require('./board');
const SearchEngine = require('./search');
const OpeningBook = require('./opening');
const Patterns = require('./patterns');

class GomokuBot {
  constructor(options = {}) {
    this.size = options.size ?? 15;
    this.rule = options.rule ?? 'freestyle';
    this.board = new GomokuBoard(this.size, this.rule);
    this.engine = new SearchEngine({ onProgress: options.onProgress });
    this.useBook = options.useBook ?? true;
    this.randomizeBook = options.randomizeBook ?? false;
    this.timeLimitMs = options.timeLimitMs ?? 3000;
    this.maxDepth = options.maxDepth ?? 14;
  }

  reset(size = this.size, rule = this.rule) {
    this.size = size;
    this.rule = rule;
    this.board = new GomokuBoard(size, rule);
    this.engine.clear();
  }

  playMove(r, c) {
    const pos = this.board.rcToPos(r, c);
    if (pos < 0 || this.board.grid[pos] !== GomokuBoard.EMPTY) return false;
    const side = this.board.turn;
    this.board.makeMove(pos);
    if (this.board.isWin(pos, side)) {
      this.board.winner = side;
      this.board.winLine = this.board.findWinLine(pos, side);
    } else if (this.board.moveCount >= this.size * this.size) {
      this.board.winner = 3;
    }
    return true;
  }

  think(options = {}) {
    if (this.useBook) {
      const book = OpeningBook.lookupOpening(this.board, { randomize: this.randomizeBook });
      if (book) {
        return {
          move: book.move,
          rc: this.board.posToRC(book.move),
          coord: this.board.posToCoord(book.move),
          score: 0,
          depth: 0,
          winType: `BOOK:${book.name}`,
          mateIn: null,
          nodes: 0,
          nps: 0,
          elapsedMs: 1,
          pv: [book.move],
          pvCoords: [this.board.posToCoord(book.move)],
          candidates: [{ move: book.move, coord: this.board.posToCoord(book.move), score: 0 }],
        };
      }
    }
    const res = this.engine.search(this.board, {
      timeLimitMs: options.timeLimitMs ?? this.timeLimitMs,
      maxDepth: options.maxDepth ?? this.maxDepth,
      useVCF: options.useVCF ?? true,
      useVCT: options.useVCT ?? true,
    });
    res.rc = this.board.posToRC(res.move);
    return res;
  }
}

// =========================================================================
// Piskvork / Gomocup Protocol Adapter (--piskvork)
// Lets this bot play directly against Yixin, Rapfi, Pela, etc.!
// =========================================================================
function runPiskvork() {
  const bot = new GomokuBot({ size: 15, rule: 'freestyle', timeLimitMs: 3000, randomizeBook: false });
  let timeoutTurn = 5000;
  let timeoutMatch = 0;
  let timeLeft = 0;
  let readingBoard = false;
  const boardMoves = [];

  const send = (line) => process.stdout.write(line + '\n');

  const rl = readline.createInterface({ input: process.stdin, terminal: false });
  rl.on('line', (raw) => {
    const line = raw.trim();
    if (!line) return;

    if (readingBoard) {
      if (line.toUpperCase() === 'DONE') {
        readingBoard = false;
        bot.reset(bot.size, bot.rule);
        // Replay black (1) and white (2) moves alternating strictly
        const bMoves = boardMoves.filter((m) => m.p === 1);
        const wMoves = boardMoves.filter((m) => m.p === 2);
        const maxLen = Math.max(bMoves.length, wMoves.length);
        for (let i = 0; i < maxLen; i++) {
          if (i < bMoves.length) bot.playMove(bMoves[i].y, bMoves[i].x);
          if (i < wMoves.length) bot.playMove(wMoves[i].y, wMoves[i].x);
        }
        const budget = Math.max(100, Math.min(timeoutTurn - 150, timeLeft > 0 ? Math.floor(timeLeft / 12) : timeoutTurn - 150));
        const res = bot.think({ timeLimitMs: budget });
        const [r, c] = res.rc;
        bot.playMove(r, c);
        send(`${c},${r}`);
        return;
      }
      const parts = line.split(',');
      if (parts.length === 3) {
        boardMoves.push({ x: parseInt(parts[0], 10), y: parseInt(parts[1], 10), p: parseInt(parts[2], 10) });
      }
      return;
    }

    const sp = line.indexOf(' ');
    const cmd = (sp === -1 ? line : line.slice(0, sp)).toUpperCase();
    const arg = sp === -1 ? '' : line.slice(sp + 1).trim();

    switch (cmd) {
      case 'START': {
        const size = parseInt(arg, 10);
        if (Number.isNaN(size) || size < 5 || size > 20) {
          send('ERROR unsupported size');
        } else {
          bot.reset(size, bot.rule);
          send('OK');
        }
        break;
      }
      case 'RESTART': {
        bot.reset(bot.size, bot.rule);
        send('OK');
        break;
      }
      case 'BEGIN': {
        const res = bot.think({ timeLimitMs: Math.max(100, timeoutTurn - 150) });
        const [r, c] = res.rc;
        bot.playMove(r, c);
        send(`${c},${r}`);
        break;
      }
      case 'TURN': {
        const [xs, ys] = arg.split(',');
        const x = parseInt(xs, 10);
        const y = parseInt(ys, 10);
        bot.playMove(y, x);
        const budget = Math.max(100, Math.min(timeoutTurn - 150, timeLeft > 0 ? Math.floor(timeLeft / 12) : timeoutTurn - 150));
        const res = bot.think({ timeLimitMs: budget });
        const [r, c] = res.rc;
        bot.playMove(r, c);
        send(`${c},${r}`);
        break;
      }
      case 'BOARD': {
        boardMoves.length = 0;
        readingBoard = true;
        break;
      }
      case 'INFO': {
        const isp = arg.indexOf(' ');
        if (isp !== -1) {
          const key = arg.slice(0, isp).toLowerCase();
          const val = parseInt(arg.slice(isp + 1), 10);
          if (key === 'timeout_turn' && val > 0) timeoutTurn = val;
          else if (key === 'timeout_match') timeoutMatch = val;
          else if (key === 'time_left') timeLeft = val;
          else if (key === 'rule') {
            bot.rule = (val & 1) ? 'exact5' : 'freestyle';
            bot.board.rule = bot.rule;
            bot.board.exact5 = bot.rule === 'exact5';
          }
        }
        break;
      }
      case 'ABOUT': {
        send('name="ApexGomoku", version="1.0", author="Antigravity", country="Global"');
        break;
      }
      case 'END': {
        process.exit(0);
      }
      default:
        break;
    }
  });
}

// Interactive CLI mode if invoked directly with --cli
function runCLI() {
  const bot = new GomokuBot({ size: 15, rule: 'freestyle', timeLimitMs: 2500 });
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  console.log('ApexGomoku CLI — Enter moves like "H8", "G7", or "quit", "undo", "new", "ai".');
  console.log(bot.board.toASCII());

  const prompt = () => {
    const who = bot.board.turn === 1 ? 'Black (X)' : 'White (O)';
    rl.question(`${who}> `, (ans) => {
      const s = ans.trim();
      if (!s) return prompt();
      if (s === 'quit' || s === 'exit') return rl.close();
      if (s === 'new') {
        bot.reset();
        console.log(bot.board.toASCII());
        return prompt();
      }
      if (s === 'undo') {
        if (bot.board.moveCount > 0) bot.board.undoMove();
        console.log(bot.board.toASCII());
        return prompt();
      }
      if (s === 'ai') {
        const res = bot.think();
        bot.playMove(res.rc[0], res.rc[1]);
        console.log(`AI plays ${res.coord} [${res.winType}] d=${res.depth} score=${res.score} nodes=${res.nodes} (${res.nps} nps) pv=${res.pvCoords.join(' ')}`);
        console.log(bot.board.toASCII());
        if (bot.board.winner) {
          console.log(bot.board.winner === 3 ? 'Draw!' : `${bot.board.winner === 1 ? 'Black' : 'White'} wins!`);
        }
        return prompt();
      }
      const pos = bot.board.coordToPos(s);
      if (pos < 0 || bot.board.grid[pos] !== 0) {
        console.log('Invalid move. Use format like H8.');
        return prompt();
      }
      const [r, c] = bot.board.posToRC(pos);
      bot.playMove(r, c);
      if (bot.board.winner) {
        console.log(bot.board.toASCII());
        console.log(bot.board.winner === 3 ? 'Draw!' : `${bot.board.winner === 1 ? 'Black' : 'White'} wins!`);
        return prompt();
      }
      const res = bot.think();
      bot.playMove(res.rc[0], res.rc[1]);
      console.log(`AI plays ${res.coord} [${res.winType}] d=${res.depth} score=${res.score} nodes=${res.nodes} (${res.nps} nps) pv=${res.pvCoords.join(' ')}`);
      console.log(bot.board.toASCII());
      if (bot.board.winner) {
        console.log(bot.board.winner === 3 ? 'Draw!' : `${bot.board.winner === 1 ? 'Black' : 'White'} wins!`);
      }
      prompt();
    });
  };
  prompt();
}

if (require.main === module) {
  if (process.argv.includes('--piskvork')) runPiskvork();
  else if (process.argv.includes('--cli')) runCLI();
}

module.exports = { GomokuBot, GomokuBoard, SearchEngine, OpeningBook, Patterns };
