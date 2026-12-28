(function (root) {
'use strict';

// Symmetry-aware classic Gomoku / Renju opening book (relative to board center).
// Coordinates are (dr, dc) offsets from center (7, 7) on a 15x15 board.
// Automatically applies all 8 dihedral symmetries (4 rotations × 2 reflections).

const SYMMETRIES = [
  (r, c) => [r, c],
  (r, c) => [-r, c],
  (r, c) => [r, -c],
  (r, c) => [-r, -c],
  (r, c) => [c, r],
  (r, c) => [-c, r],
  (r, c) => [c, -r],
  (r, c) => [-c, -r],
];

// Each line is a sequence of [dr, dc] moves starting from Black at center (0, 0).
// Covers strong classic direct & indirect openings (Kagetsu, Kasei, Shogetsu, Suigetsu,
// Ryusei, Kyokusei, Ungetsu, Kangetsu, D-openings, I-openings).
const BOOK_LINES = [
  // Direct (adjacent orthogonal) openings
  { name: 'Kagetsu',  moves: [[0, 0], [0, 1], [-1, 1], [-1, 0], [-2, 0]] },
  { name: 'Kagetsu',  moves: [[0, 0], [0, 1], [-1, 1], [1, 1], [0, 2]] },
  { name: 'Kagetsu',  moves: [[0, 0], [0, 1], [-1, 1], [1, -1], [-1, -1]] },
  { name: 'Suigetsu', moves: [[0, 0], [0, 1], [-1, 0], [1, 0], [-1, 1]] },
  { name: 'Suigetsu', moves: [[0, 0], [0, 1], [-1, 0], [1, 1], [1, -1]] },
  { name: 'Ryusei',   moves: [[0, 0], [0, 1], [-1, -1], [1, 1], [-1, 0]] },
  { name: 'Zangetsu', moves: [[0, 0], [0, 1], [0, -1], [1, 0], [-1, 1]] },
  { name: 'Chosei',   moves: [[0, 0], [0, 1], [1, 2], [-1, 1], [-1, 0]] },
  { name: 'Kasei',    moves: [[0, 0], [0, 1], [1, 1], [-1, 0], [-1, 1]] },

  // Indirect (diagonal adjacent) openings — very sharp & popular in freestyle!
  { name: 'Kagetsu-I', moves: [[0, 0], [-1, 1], [-1, 0], [0, -1], [1, 0]] },
  { name: 'Kagetsu-I', moves: [[0, 0], [-1, 1], [0, 1], [1, 1], [-1, 0]] },
  { name: 'Ungetsu',   moves: [[0, 0], [-1, 1], [-1, -1], [0, -1], [-1, 0]] },
  { name: 'Ungetsu',   moves: [[0, 0], [-1, 1], [-1, -1], [-1, 0], [1, 1]] },
  { name: 'Shogetsu',  moves: [[0, 0], [-1, 1], [1, 1], [0, 1], [-1, 0]] },
  { name: 'Kyokusei',  moves: [[0, 0], [-1, 1], [0, -1], [1, 0], [-1, 0]] },
  { name: 'Kangetsu',  moves: [[0, 0], [-1, 1], [0, 2], [0, 1], [-1, 0]] },
  { name: 'Suisei',    moves: [[0, 0], [-1, 1], [1, -1], [0, 1], [-1, 0]] },
  { name: 'Kousei',    moves: [[0, 0], [-1, 1], [1, 0], [0, 1], [-1, -1]] },

  // Strong White replies against off-center move 1 (handled dynamically below)
];

function samePos(a, b) {
  return a[0] === b[0] && a[1] === b[1];
}

/**
 * Look up a book move for the current board position.
 * Returns { move: pos, name } or null.
 * Only used for standard odd-sized boards >= 9 (e.g. 15x15).
 */
function lookupOpening(board, options = {}) {
  const randomize = options.randomize ?? false;
  if (board.size < 9 || (board.size % 2) === 0) return null;

  const half = (board.size - 1) >> 1;
  const mc = board.moveCount;

  // Move 1: always Tengen (center)
  if (mc === 0) {
    return { move: board.rcToPos(half, half), name: 'Tengen' };
  }

  // Move 2: respond strongly to center or off-center opening
  if (mc === 1) {
    const [r0, c0] = board.posToRC(board.history[0]);
    const dr = r0 - half;
    const dc = c0 - half;
    if (dr === 0 && dc === 0) {
      // Diagonal adjacent (indirect) is statistically the toughest defense for White in freestyle
      const replies = [[-1, 1], [1, 1], [-1, -1], [1, -1], [0, 1], [-1, 0]];
      const pick = randomize ? replies[Math.floor(Math.random() * 4)] : replies[0];
      return { move: board.rcToPos(half + pick[0], half + pick[1]), name: 'Indirect Opening' };
    }
    // Against off-center move 1, step diagonally toward center to seize central control
    const sr = dr === 0 ? 0 : (dr > 0 ? -1 : 1);
    const sc = dc === 0 ? 0 : (dc > 0 ? -1 : 1);
    const nr = r0 + sr;
    const nc = c0 + sc;
    if (board.isValidRC(nr, nc) && board.grid[board.rcToPos(nr, nc)] === 0) {
      return { move: board.rcToPos(nr, nc), name: 'Center Counter' };
    }
  }

  if (mc >= 5) return null;

  // Convert played moves into relative (dr, dc) offsets
  const played = [];
  for (let i = 0; i < mc; i++) {
    const [r, c] = board.posToRC(board.history[i]);
    played.push([r - half, c - half]);
  }

  const matches = [];
  const seen = new Set();

  for (const line of BOOK_LINES) {
    if (line.moves.length <= mc) continue;
    for (const sym of SYMMETRIES) {
      let ok = true;
      for (let i = 0; i < mc; i++) {
        const mapped = sym(line.moves[i][0], line.moves[i][1]);
        if (!samePos(mapped, played[i])) {
          ok = false;
          break;
        }
      }
      if (ok) {
        const nextOff = sym(line.moves[mc][0], line.moves[mc][1]);
        const nr = half + nextOff[0];
        const nc = half + nextOff[1];
        if (!board.isValidRC(nr, nc)) continue;
        const pos = board.rcToPos(nr, nc);
        if (board.grid[pos] !== 0) continue;
        if (!seen.has(pos)) {
          seen.add(pos);
          matches.push({ move: pos, name: line.name });
        }
      }
    }
  }

  if (matches.length === 0) return null;
  if (randomize) {
    return matches[Math.floor(Math.random() * matches.length)];
  }
  return matches[0];
}

const OpeningBook = { lookupOpening, BOOK_LINES };

if (typeof module !== 'undefined' && module.exports) {
  module.exports = OpeningBook;
} else {
  root.GomokuOpening = OpeningBook;
}
})(typeof self !== 'undefined' ? self : this);
