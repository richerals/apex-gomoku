(function (root) {
'use strict';

// Exact 9-cell line pattern classifier and precomputed lookup table.
// Window covers offsets [-4, -3, -2, -1, 0(SELF), +1, +2, +3, +4].
// Each of the 8 neighbor cells has 3 states relative to `side`:
//   0 = EMPTY, 1 = FRIENDLY, 2 = BLOCKED (opponent or board wall).
// Total states: 3^8 = 6561 (fits completely in L1 cache).

const PAT = {
  NONE: 0,
  SLEEP_TWO: 1,
  OPEN_TWO: 2,
  SLEEP_THREE: 3,
  OPEN_THREE: 4,
  FOUR: 5,
  OPEN_FOUR: 6,
  FIVE: 7,
};

const PAT_NAMES = [
  'NONE',
  'SLEEP_TWO',
  'OPEN_TWO',
  'SLEEP_THREE',
  'OPEN_THREE',
  'FOUR',
  'OPEN_FOUR',
  'FIVE',
];

// Positional line scores (per cell, per direction) for move ordering & static eval.
// Tuned for strong tactical awareness while keeping combo bonuses dominant.
const BASE_LINE_SCORE = new Int32Array([
  0,     // NONE
  10,    // SLEEP_TWO
  65,    // OPEN_TWO
  95,    // SLEEP_THREE
  720,   // OPEN_THREE
  950,   // FOUR (rush four)
  14000, // OPEN_FOUR
  1000000, // FIVE
]);

// Powers of 3 for encoding the 8 neighbor cells: [-4,-3,-2,-1, +1,+2,+3,+4]
const POW3 = new Int32Array([1, 3, 9, 27, 81, 243, 729, 2187]);

// Precomputed tables indexed by 8-cell base-3 code (0..6560)
const TABLE_SIZE = 6561;
const PAT_TYPE = new Uint8Array(TABLE_SIZE);
const PAT_SCORE = new Int32Array(TABLE_SIZE);
const PAT_WIN_MASK = new Uint16Array(TABLE_SIZE);  // 9-bit mask in window [0..8]
const PAT_DEF_MASK = new Uint16Array(TABLE_SIZE);  // 9-bit mask in window [0..8] (defense cells for OPEN_THREE / FOUR / OPEN_FOUR)
const PAT_WIN_OFF1 = new Int8Array(TABLE_SIZE);    // First winning offset in [-4..+4], 99 if none
const PAT_WIN_OFF2 = new Int8Array(TABLE_SIZE);    // Second winning offset in [-4..+4], 99 if none
const PAT_STRENGTH = new Uint8Array(TABLE_SIZE);   // Sub-quality: open4Makers / fourMakers / open3Makers / live5Windows
const PAT_THREAT_CELLS = new Uint16Array(TABLE_SIZE); // 9-bit mask of cells that create open4 (for OPEN_THREE) or 4 (for SLEEP_THREE)

// Index in 9-cell window corresponding to the 8 encoded slots
const SLOT_TO_IDX = [0, 1, 2, 3, 5, 6, 7, 8];

function hasFiveInWindow(a) {
  let run = 0;
  for (let i = 0; i < 9; i++) {
    if (a[i] === 1) {
      run++;
      if (run >= 5) return true;
    } else {
      run = 0;
    }
  }
  return false;
}

function getWinMask(a) {
  let mask = 0;
  for (let i = 0; i < 9; i++) {
    if (a[i] === 0) {
      a[i] = 1;
      if (hasFiveInWindow(a)) mask |= (1 << i);
      a[i] = 0;
    }
  }
  return mask;
}

function popcount9(x) {
  let c = 0;
  while (x) {
    x &= x - 1;
    c++;
  }
  return c;
}

function hasOpen4Maker(a) {
  for (let i = 0; i < 9; i++) {
    if (a[i] === 0) {
      a[i] = 1;
      if (popcount9(getWinMask(a)) >= 2) {
        a[i] = 0;
        return true;
      }
      a[i] = 0;
    }
  }
  return false;
}

function countOpen4Makers(a) {
  let cnt = 0;
  let mask = 0;
  for (let i = 0; i < 9; i++) {
    if (a[i] === 0) {
      a[i] = 1;
      if (popcount9(getWinMask(a)) >= 2) {
        cnt++;
        mask |= (1 << i);
      }
      a[i] = 0;
    }
  }
  return { cnt, mask };
}

function countFourMakers(a) {
  let cnt = 0;
  let mask = 0;
  for (let i = 0; i < 9; i++) {
    if (a[i] === 0) {
      a[i] = 1;
      if (popcount9(getWinMask(a)) === 1) {
        cnt++;
        mask |= (1 << i);
      }
      a[i] = 0;
    }
  }
  return { cnt, mask };
}

function countOpen3Makers(a) {
  let cnt = 0;
  for (let i = 0; i < 9; i++) {
    if (a[i] === 0) {
      a[i] = 1;
      if (popcount9(getWinMask(a)) === 0 && hasOpen4Maker(a)) {
        cnt++;
      }
      a[i] = 0;
    }
  }
  return cnt;
}

function countLive5Windows(a) {
  let cnt = 0;
  for (let start = 0; start <= 4; start++) {
    let blocked = false;
    let friendly = 0;
    for (let k = 0; k < 5; k++) {
      const v = a[start + k];
      if (v === 2) {
        blocked = true;
        break;
      }
      if (v === 1) friendly++;
    }
    if (!blocked && friendly >= 2) cnt++;
  }
  return cnt;
}

function countMaxLive5Stones(a) {
  let best = 0;
  for (let start = 0; start <= 4; start++) {
    let blocked = false;
    let friendly = 0;
    for (let k = 0; k < 5; k++) {
      const v = a[start + k];
      if (v === 2) {
        blocked = true;
        break;
      }
      if (v === 1) friendly++;
    }
    if (!blocked && friendly > best) best = friendly;
  }
  return best;
}

function buildPatternTable() {
  const a = new Int8Array(9);
  for (let code = 0; code < TABLE_SIZE; code++) {
    let tmp = code;
    for (let s = 0; s < 8; s++) {
      a[SLOT_TO_IDX[s]] = tmp % 3;
      tmp = (tmp / 3) | 0;
    }
    a[4] = 1; // Hypothetical stone placed at center

    PAT_WIN_OFF1[code] = 99;
    PAT_WIN_OFF2[code] = 99;

    if (hasFiveInWindow(a)) {
      PAT_TYPE[code] = PAT.FIVE;
      PAT_SCORE[code] = BASE_LINE_SCORE[PAT.FIVE];
      PAT_STRENGTH[code] = 1;
      continue;
    }

    const wm = getWinMask(a);
    const wc = popcount9(wm);
    PAT_WIN_MASK[code] = wm;

    if (wc >= 1) {
      let found = 0;
      for (let i = 0; i < 9; i++) {
        if (wm & (1 << i)) {
          if (found === 0) PAT_WIN_OFF1[code] = i - 4;
          else if (found === 1) PAT_WIN_OFF2[code] = i - 4;
          found++;
        }
      }
    }

    if (wc >= 2) {
      PAT_TYPE[code] = PAT.OPEN_FOUR;
      PAT_DEF_MASK[code] = wm;
      PAT_STRENGTH[code] = wc;
      PAT_SCORE[code] = BASE_LINE_SCORE[PAT.OPEN_FOUR] + (wc - 2) * 1500;
      continue;
    }

    if (wc === 1) {
      PAT_TYPE[code] = PAT.FOUR;
      PAT_DEF_MASK[code] = wm;
      PAT_STRENGTH[code] = 1;
      // Bonus if the rush-4 is tightly clustered (harder to misread, stronger pressure)
      const liveW = countLive5Windows(a);
      PAT_SCORE[code] = BASE_LINE_SCORE[PAT.FOUR] + liveW * 15;
      continue;
    }

    const o4 = countOpen4Makers(a);
    if (o4.cnt >= 1) {
      PAT_TYPE[code] = PAT.OPEN_THREE;
      PAT_STRENGTH[code] = o4.cnt;
      PAT_THREAT_CELLS[code] = o4.mask;

      // Exact defense mask: every empty cell where placing opponent stone destroys ALL open4Makers
      let dm = 0;
      for (let j = 0; j < 9; j++) {
        if (a[j] === 0) {
          a[j] = 2;
          if (!hasOpen4Maker(a)) dm |= (1 << j);
          a[j] = 0;
        }
      }
      PAT_DEF_MASK[code] = dm;

      // Continuous open-3 (__XXX__) scores slightly higher than broken (_X_XX_)
      const isFlex = o4.cnt >= 2 ? 120 : 0;
      const isCont = (a[3] === 1 && a[5] === 1) || (a[2] === 1 && a[3] === 1) || (a[5] === 1 && a[6] === 1) ? 45 : 0;
      PAT_SCORE[code] = BASE_LINE_SCORE[PAT.OPEN_THREE] + isFlex + isCont;
      continue;
    }

    const f4 = countFourMakers(a);
    if (f4.cnt >= 1) {
      PAT_TYPE[code] = PAT.SLEEP_THREE;
      PAT_STRENGTH[code] = f4.cnt;
      PAT_THREAT_CELLS[code] = f4.mask;
      PAT_DEF_MASK[code] = f4.mask;
      PAT_SCORE[code] = BASE_LINE_SCORE[PAT.SLEEP_THREE] + (f4.cnt - 1) * 45;
      continue;
    }

    const o3 = countOpen3Makers(a);
    if (o3 >= 1) {
      PAT_TYPE[code] = PAT.OPEN_TWO;
      PAT_STRENGTH[code] = o3;
      const cont2 = (a[3] === 1 || a[5] === 1) ? 18 : 0;
      PAT_SCORE[code] = BASE_LINE_SCORE[PAT.OPEN_TWO] + Math.min(o3, 4) * 20 + cont2;
      continue;
    }

    const l5 = countLive5Windows(a);
    if (l5 >= 1) {
      PAT_TYPE[code] = PAT.SLEEP_TWO;
      PAT_STRENGTH[code] = l5;
      PAT_SCORE[code] = BASE_LINE_SCORE[PAT.SLEEP_TWO] + Math.min(l5, 3) * 8;
      continue;
    }

    // Even single-stone positional potential in unblocked 5-windows (very slight)
    const maxS = countMaxLive5Stones(a);
    PAT_TYPE[code] = PAT.NONE;
    PAT_SCORE[code] = maxS > 0 ? 1 : 0;
  }
}

buildPatternTable();

// Combo flags per cell (for fast tactical move filtering & combo evaluation)
const COMBO = {
  NONE: 0,
  OPEN_TWO: 1,
  SLEEP_THREE: 2,
  OPEN_THREE: 4,
  FOUR: 8,
  DOUBLE_THREE: 16,
  FOUR_THREE: 32,
  DOUBLE_FOUR: 64,
  OPEN_FOUR: 128,
  FIVE: 256,
  WIN_COMBO: 16 | 32 | 64 | 128 | 256, // 3+3, 4+3, 4+4, open4, five
  KILL_COMBO: 32 | 64 | 128 | 256,     // Unstoppable next turn unless opp has immediate 5
};

// Export compatible with both Node (CommonJS) and Browser (global/self)
const Patterns = {
  PAT,
  PAT_NAMES,
  COMBO,
  POW3,
  TABLE_SIZE,
  PAT_TYPE,
  PAT_SCORE,
  PAT_WIN_MASK,
  PAT_DEF_MASK,
  PAT_WIN_OFF1,
  PAT_WIN_OFF2,
  PAT_STRENGTH,
  PAT_THREAT_CELLS,
  BASE_LINE_SCORE,
  popcount9,
};

if (typeof module !== 'undefined' && module.exports) {
  module.exports = Patterns;
} else {
  root.GomokuPatterns = Patterns;
}
})(typeof self !== 'undefined' ? self : this);
