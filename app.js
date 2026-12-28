'use strict';

(() => {
  const SIZE = 15;
  const LEVELS = [
    { label: 'Instant (0.25s)', time: 250, depth: 7 },
    { label: 'Fast (0.6s)', time: 600, depth: 9 },
    { label: 'Strong (1.5s)', time: 1500, depth: 11 },
    { label: 'Master (4.0s)', time: 4000, depth: 14 },
    { label: 'Grandmaster (10s)', time: 10000, depth: 16 },
  ];

  // DOM refs
  const canvas = document.getElementById('boardCanvas');
  const ctx = canvas.getContext('2d');
  const statusPill = document.getElementById('statusPill');
  const evalBarFill = document.getElementById('evalBarFill');
  const evalBarText = document.getElementById('evalBarText');
  const btnNew = document.getElementById('btnNew');
  const btnUndo = document.getElementById('btnUndo');
  const btnHint = document.getElementById('btnHint');
  const selMode = document.getElementById('selMode');
  const selRule = document.getElementById('selRule');
  const rngTime = document.getElementById('rngTime');
  const strengthLabel = document.getElementById('strengthLabel');
  const chkHeatmap = document.getElementById('chkHeatmap');
  const chkThreats = document.getElementById('chkThreats');
  const chkNumbers = document.getElementById('chkNumbers');
  const chkSound = document.getElementById('chkSound');
  const winBadge = document.getElementById('winBadge');
  const statDepth = document.getElementById('statDepth');
  const statScore = document.getElementById('statScore');
  const statNodes = document.getElementById('statNodes');
  const statNps = document.getElementById('statNps');
  const pvBox = document.getElementById('pvBox');
  const pvLine = document.getElementById('pvLine');
  const historyList = document.getElementById('historyList');
  const moveCounter = document.getElementById('moveCounter');

  // Game state
  let grid = createEmptyGrid();
  let moves = [];       // array of [r, c]
  let winner = 0;       // 0 none, 1 black, 2 white, 3 draw
  let winLine = [];
  let hoverRC = null;
  let thinking = false;
  let reqId = 0;
  let activeReqId = -1;
  let lastSearch = null;
  let threats = [];
  let showPVPreview = false;
  let aiTimer = null;

  // Web Worker
  const worker = new Worker('worker.js?v=2');
  worker.onerror = (err) => {
    thinking = false;
    activeReqId = -1;
    statusPill.className = 'status-pill';
    statusPill.textContent = 'Engine error: ' + (err.message || 'worker failed');
    console.error('ApexGomoku worker error:', err);
  };

  // Subtle Web Audio wood-stone clack
  let audioCtx = null;
  function playStoneSound(isBlack) {
    if (!chkSound.checked) return;
    try {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const now = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'triangle';
      const baseFreq = isBlack ? 210 : 255;
      osc.frequency.setValueAtTime(baseFreq + Math.random() * 18, now);
      osc.frequency.exponentialRampToValueAtTime(70, now + 0.055);
      gain.gain.setValueAtTime(0.24, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(now);
      osc.stop(now + 0.065);
    } catch (_) {
      // Ignore audio errors
    }
  }

  function createEmptyGrid() {
    return Array.from({ length: SIZE }, () => new Int8Array(SIZE));
  }

  function rcToCoord(r, c) {
    return String.fromCharCode(65 + c) + (SIZE - r);
  }

  function currentTurn() {
    return (moves.length % 2) === 0 ? 1 : 2;
  }

  function isHumanTurn() {
    if (winner !== 0) return false;
    const mode = selMode.value;
    const turn = currentTurn();
    if (mode === 'human-human') return true;
    if (mode === 'human-black') return turn === 1;
    if (mode === 'human-white') return turn === 2;
    return false;
  }

  function checkWinner(r, c, side) {
    const exact5 = selRule.value === 'exact5';
    const dirs = [[0, 1], [1, 0], [1, 1], [1, -1]];
    for (const [dr, dc] of dirs) {
      const line = [[r, c]];
      for (const s of [-1, 1]) {
        let nr = r + dr * s;
        let nc = c + dc * s;
        while (nr >= 0 && nr < SIZE && nc >= 0 && nc < SIZE && grid[nr][nc] === side) {
          if (s === -1) line.unshift([nr, nc]);
          else line.push([nr, nc]);
          nr += dr * s;
          nc += dc * s;
        }
      }
      if (exact5 ? line.length === 5 : line.length >= 5) {
        return line;
      }
    }
    return null;
  }

  function resetGame() {
    if (aiTimer) { clearTimeout(aiTimer); aiTimer = null; }
    activeReqId = -1;
    thinking = false;
    grid = createEmptyGrid();
    moves = [];
    winner = 0;
    winLine = [];
    lastSearch = null;
    threats = [];
    worker.postMessage({ type: 'clear' });
    updateTelemetry(null);
    updateEval(0, 1, null);
    updateHistoryUI();
    updateStatus();
    drawBoard();
    maybeTriggerAI();
  }

  function applyMove(r, c) {
    if (winner !== 0) return false;
    if (r < 0 || r >= SIZE || c < 0 || c >= SIZE) return false;
    if (grid[r][c] !== 0) return false;

    const side = currentTurn();
    grid[r][c] = side;
    moves.push([r, c]);
    playStoneSound(side === 1);

    const wLine = checkWinner(r, c, side);
    if (wLine) {
      winner = side;
      winLine = wLine;
    } else if (moves.length >= SIZE * SIZE) {
      winner = 3;
    }

    updateHistoryUI();
    updateStatus();
    drawBoard();
    requestThreats();
    return true;
  }

  function undoMove() {
    if (moves.length === 0) return;
    if (aiTimer) { clearTimeout(aiTimer); aiTimer = null; }
    activeReqId = -1;
    thinking = false;

    const mode = selMode.value;
    // In human-vs-AI, undo 2 plies so it's the human's turn again (unless game ended on human move)
    const steps = (mode === 'human-black' || mode === 'human-white') && moves.length >= 2 && isHumanTurn() ? 2 : 1;
    for (let i = 0; i < steps && moves.length > 0; i++) {
      const [r, c] = moves.pop();
      grid[r][c] = 0;
    }
    winner = 0;
    winLine = [];
    lastSearch = null;
    updateHistoryUI();
    updateStatus();
    requestThreats();
    drawBoard();
  }

  function jumpToMove(count) {
    if (aiTimer) { clearTimeout(aiTimer); aiTimer = null; }
    activeReqId = -1;
    thinking = false;
    const kept = moves.slice(0, count);
    grid = createEmptyGrid();
    moves = [];
    winner = 0;
    winLine = [];
    for (const [r, c] of kept) {
      const side = currentTurn();
      grid[r][c] = side;
      moves.push([r, c]);
      const wl = checkWinner(r, c, side);
      if (wl) { winner = side; winLine = wl; }
    }
    lastSearch = null;
    updateHistoryUI();
    updateStatus();
    requestThreats();
    drawBoard();
  }

  function requestThreats() {
    worker.postMessage({
      type: 'threats',
      reqId: ++reqId,
      size: SIZE,
      rule: selRule.value,
      moves,
    });
  }

  function startSearch(isHint = false) {
    if (winner !== 0) return;
    const lvl = LEVELS[parseInt(rngTime.value, 10)];
    thinking = true;
    activeReqId = ++reqId;
    updateStatus();
    worker.postMessage({
      type: 'search',
      reqId: activeReqId,
      size: SIZE,
      rule: selRule.value,
      moves,
      timeLimitMs: lvl.time,
      maxDepth: lvl.depth,
      useBook: !isHint,
      randomizeBook: selMode.value === 'ai-ai',
      isHint,
    });
    // Tag whether this request should play the move
    workerMeta.set(activeReqId, { playMove: !isHint });
  }

  const workerMeta = new Map();

  function maybeTriggerAI() {
    if (winner !== 0 || thinking) return;
    const mode = selMode.value;
    const turn = currentTurn();
    const shouldPlay =
      mode === 'ai-ai' ||
      (mode === 'human-black' && turn === 2) ||
      (mode === 'human-white' && turn === 1);
    if (shouldPlay) {
      aiTimer = setTimeout(() => startSearch(false), 16);
    }
  }

  worker.onmessage = (e) => {
    const msg = e.data;
    if (msg.type === 'threats') {
      threats = msg.threats;
      drawBoard();
      return;
    }

    if (msg.reqId !== activeReqId) return;

    if (msg.type === 'progress') {
      lastSearch = msg;
      updateTelemetry(msg);
      updateEval(msg.score, msg.turn, msg.mateIn);
      drawBoard();
      return;
    }

    if (msg.type === 'result') {
      thinking = false;
      lastSearch = msg;
      if (msg.threats) threats = msg.threats;
      updateTelemetry(msg);
      updateEval(msg.score, msg.turn, msg.mateIn);

      const meta = workerMeta.get(msg.reqId);
      workerMeta.delete(msg.reqId);
      activeReqId = -1;

      if (meta && meta.playMove) {
        const [r, c] = msg.move;
        applyMove(r, c);
        if (selMode.value === 'ai-ai' && winner === 0) {
          aiTimer = setTimeout(() => startSearch(false), 120);
        }
      } else {
        updateStatus();
        drawBoard();
      }
    }
  };

  function updateStatus() {
    statusPill.className = 'status-pill';
    if (winner === 1) {
      statusPill.textContent = 'Black Wins!';
      statusPill.classList.add('win');
    } else if (winner === 2) {
      statusPill.textContent = 'White Wins!';
      statusPill.classList.add('win');
    } else if (winner === 3) {
      statusPill.textContent = 'Draw!';
    } else if (thinking) {
      statusPill.textContent = `${currentTurn() === 1 ? 'Black' : 'White'} AI thinking…`;
      statusPill.classList.add('thinking');
    } else {
      statusPill.textContent = `${currentTurn() === 1 ? 'Black' : 'White'} to move`;
    }
  }

  function formatScore(score, mateIn) {
    if (mateIn !== null && mateIn !== undefined) {
      return mateIn > 0 ? `+M${mateIn}` : `-M${Math.abs(mateIn)}`;
    }
    const v = score / 1000;
    return (v >= 0 ? '+' : '') + v.toFixed(1);
  }

  function updateEval(score, turn, mateIn) {
    // Convert to Black's perspective
    const blackScore = turn === 1 ? score : -score;
    const blackMate = mateIn !== null && mateIn !== undefined ? (turn === 1 ? mateIn : -mateIn) : null;
    let pct;
    if (blackMate !== null) {
      pct = blackMate > 0 ? 97 : 3;
    } else {
      // Smooth logistic curve
      pct = 50 + 48 * Math.tanh(blackScore / 3500);
    }
    evalBarFill.style.height = `${pct.toFixed(1)}%`;
    evalBarFill.style.width = window.innerWidth <= 960 ? `${pct.toFixed(1)}%` : '100%';
    evalBarText.textContent = formatScore(blackScore, blackMate);
  }

  function updateTelemetry(res) {
    if (!res) {
      winBadge.textContent = 'IDLE';
      winBadge.className = 'badge';
      statDepth.textContent = '—';
      statScore.textContent = '—';
      statNodes.textContent = '—';
      statNps.textContent = '—';
      pvLine.textContent = 'Waiting for search…';
      return;
    }

    const wt = res.winType || 'SEARCH';
    winBadge.textContent = wt;
    winBadge.className = 'badge';
    if (wt === 'VCF' || wt === 'VCT' || wt === 'MATE' || wt === 'FIVE' || wt === 'KILL_COMBO') {
      winBadge.classList.add('vcf');
    } else if (wt.startsWith('BOOK')) {
      winBadge.classList.add('book');
    } else {
      winBadge.classList.add('search');
    }

    statDepth.textContent = res.depth;
    statScore.textContent = formatScore(res.score, res.mateIn);
    statNodes.textContent = res.nodes >= 1000000 ? (res.nodes / 1000000).toFixed(2) + 'M'
      : res.nodes >= 1000 ? (res.nodes / 1000).toFixed(1) + 'k' : String(res.nodes);
    statNps.textContent = res.nps >= 1000000 ? (res.nps / 1000000).toFixed(1) + 'M/s'
      : res.nps >= 1000 ? Math.round(res.nps / 1000) + 'k/s' : res.nps + '/s';
    pvLine.textContent = (res.pvCoords && res.pvCoords.length) ? res.pvCoords.join(' → ') : res.coord;
  }

  function updateHistoryUI() {
    moveCounter.textContent = `${moves.length} move${moves.length === 1 ? '' : 's'}`;
    historyList.innerHTML = '';
    moves.forEach(([r, c], idx) => {
      const div = document.createElement('div');
      div.className = 'hist-item' + (idx === moves.length - 1 ? ' active' : '');
      const dot = document.createElement('span');
      dot.className = 'hist-dot ' + ((idx % 2) === 0 ? 'black' : 'white');
      const txt = document.createElement('span');
      txt.textContent = `${idx + 1}. ${rcToCoord(r, c)}`;
      div.appendChild(dot);
      div.appendChild(txt);
      div.addEventListener('click', () => jumpToMove(idx + 1));
      historyList.appendChild(div);
    });
    historyList.scrollTop = historyList.scrollHeight;
  }

  // =========================================================================
  // HiDPI Wooden Board Renderer
  // =========================================================================
  function getMetrics() {
    const w = canvas.width;
    const pad = w * 0.068;
    const step = (w - pad * 2) / (SIZE - 1);
    return { w, pad, step };
  }

  function drawWoodBackground(w) {
    const grad = ctx.createLinearGradient(0, 0, w, w);
    grad.addColorStop(0, '#e3be82');
    grad.addColorStop(0.5, '#d7ad6d');
    grad.addColorStop(1, '#c89b56');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, w);

    // Subtle organic wood grain lines
    ctx.save();
    for (let i = 0; i < 90; i++) {
      const y = (i / 90) * w;
      ctx.strokeStyle = `rgba(92, 58, 22, ${0.03 + (Math.sin(i * 1.7) * 0.015 + 0.015)})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(0, y);
      for (let x = 0; x <= w; x += 48) {
        ctx.lineTo(x, y + Math.sin(x * 0.008 + i * 0.45) * 4);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawStone(x, y, radius, isBlack, alpha = 1) {
    ctx.save();
    ctx.globalAlpha = alpha;

    // Drop shadow
    ctx.fillStyle = 'rgba(0, 0, 0, 0.38)';
    ctx.beginPath();
    ctx.arc(x + radius * 0.14, y + radius * 0.18, radius * 0.98, 0, Math.PI * 2);
    ctx.fill();

    // Realistic 3D sphere shading
    const gx = x - radius * 0.32;
    const gy = y - radius * 0.32;
    const g = ctx.createRadialGradient(gx, gy, radius * 0.08, x, y, radius * 1.05);
    if (isBlack) {
      g.addColorStop(0, '#5a606c');
      g.addColorStop(0.35, '#23262e');
      g.addColorStop(1, '#08090c');
    } else {
      g.addColorStop(0, '#ffffff');
      g.addColorStop(0.55, '#eceee9');
      g.addColorStop(1, '#b8bcc4');
    }
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();

    // Subtle rim
    ctx.strokeStyle = isBlack ? 'rgba(255,255,255,0.08)' : 'rgba(60,50,40,0.22)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.restore();
  }

  function drawBoard() {
    const { w, pad, step } = getMetrics();
    drawWoodBackground(w);

    // Coordinates
    ctx.fillStyle = 'rgba(58, 36, 14, 0.78)';
    ctx.font = `600 ${Math.round(step * 0.31)}px -apple-system, BlinkMacSystemFont, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < SIZE; i++) {
      const p = pad + i * step;
      const col = String.fromCharCode(65 + i);
      const row = String(SIZE - i);
      ctx.fillText(col, p, pad * 0.44);
      ctx.fillText(col, p, w - pad * 0.44);
      ctx.fillText(row, pad * 0.44, p);
      ctx.fillText(row, w - pad * 0.44, p);
    }

    // Grid lines
    ctx.strokeStyle = 'rgba(48, 28, 10, 0.76)';
    for (let i = 0; i < SIZE; i++) {
      const p = pad + i * step;
      ctx.lineWidth = (i === 0 || i === SIZE - 1) ? 2 : 1.15;
      ctx.beginPath();
      ctx.moveTo(pad, p);
      ctx.lineTo(w - pad, p);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(p, pad);
      ctx.lineTo(p, w - pad);
      ctx.stroke();
    }

    // Star points (Hoshi)
    const stars = [3, 7, 11];
    ctx.fillStyle = '#311e0c';
    for (const r of stars) {
      for (const c of stars) {
        if ((r === 7 && c === 7) || (r !== 7 && c !== 7)) {
          ctx.beginPath();
          ctx.arc(pad + c * step, pad + r * step, step * 0.1, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Candidate heatmap overlay
    if (chkHeatmap.checked && lastSearch && lastSearch.candidates && lastSearch.candidates.length > 0 && winner === 0) {
      const cands = lastSearch.candidates;
      const maxS = cands[0].score;
      const minS = cands[cands.length - 1].score;
      const span = Math.max(100, maxS - minS);
      for (let i = 0; i < cands.length; i++) {
        const [r, c] = cands[i].rc;
        if (grid[r][c] !== 0) continue;
        const x = pad + c * step;
        const y = pad + r * step;
        const norm = i === 0 ? 1 : Math.max(0.18, (cands[i].score - minS) / span);
        ctx.save();
        ctx.fillStyle = i === 0
          ? 'rgba(34, 197, 94, 0.36)'
          : `rgba(59, 130, 246, ${(0.12 + norm * 0.22).toFixed(2)})`;
        ctx.strokeStyle = i === 0 ? 'rgba(22, 163, 74, 0.9)' : 'rgba(37, 99, 235, 0.55)';
        ctx.lineWidth = i === 0 ? 2.5 : 1.5;
        ctx.beginPath();
        ctx.arc(x, y, step * 0.36, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }

    // Threat overlay
    if (chkThreats.checked && threats.length > 0 && winner === 0) {
      for (const t of threats) {
        if (grid[t.r][t.c] !== 0) continue;
        const x = pad + t.c * step;
        const y = pad + t.r * step;
        const lvl = Math.max(t.bLvl, t.wLvl);
        if (lvl === 0) continue;
        ctx.save();
        ctx.strokeStyle = lvl >= 4 ? '#ef4444' : lvl === 3 ? '#f97316' : lvl === 2 ? '#a855f7' : '#eab308';
        ctx.lineWidth = lvl >= 3 ? 2.6 : 1.6;
        const sz = step * (lvl >= 3 ? 0.32 : 0.22);
        ctx.strokeRect(x - sz, y - sz, sz * 2, sz * 2);
        ctx.restore();
      }
    }

    // Placed stones
    const radius = step * 0.455;
    for (let i = 0; i < moves.length; i++) {
      const [r, c] = moves[i];
      const x = pad + c * step;
      const y = pad + r * step;
      const isBlack = (i % 2) === 0;
      drawStone(x, y, radius, isBlack, 1);

      if (chkNumbers.checked) {
        ctx.fillStyle = isBlack ? '#f4f6fb' : '#1b1f27';
        ctx.font = `700 ${Math.round(step * 0.32)}px -apple-system, sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(i + 1), x, y + 0.5);
      } else if (i === moves.length - 1) {
        // Highlight last move with a crisp accent dot
        ctx.fillStyle = '#ef4444';
        ctx.beginPath();
        ctx.arc(x, y, step * 0.13, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Winning 5-in-a-row line
    if (winLine.length >= 5) {
      const [r0, c0] = winLine[0];
      const [r1, c1] = winLine[winLine.length - 1];
      ctx.save();
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = step * 0.16;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(pad + c0 * step, pad + r0 * step);
      ctx.lineTo(pad + c1 * step, pad + r1 * step);
      ctx.stroke();
      ctx.restore();
    }

    // PV preview overlay when hovering PV box
    if (showPVPreview && lastSearch && lastSearch.pv && winner === 0) {
      let side = lastSearch.turn || currentTurn();
      for (let i = 0; i < lastSearch.pv.length; i++) {
        const [r, c] = lastSearch.pv[i];
        if (grid[r][c] !== 0) { side = 3 - side; continue; }
        const x = pad + c * step;
        const y = pad + r * step;
        drawStone(x, y, radius * 0.92, side === 1, 0.58);
        ctx.fillStyle = side === 1 ? '#fff' : '#111';
        ctx.font = `700 ${Math.round(step * 0.32)}px -apple-system, sans-serif`;
        ctx.fillText(String(i + 1), x, y + 0.5);
        side = 3 - side;
      }
    }

    // Hover ghost stone
    if (hoverRC && isHumanTurn() && !thinking) {
      const [hr, hc] = hoverRC;
      if (grid[hr][hc] === 0) {
        drawStone(pad + hc * step, pad + hr * step, radius, currentTurn() === 1, 0.42);
      }
    }
  }

  function eventToRC(e) {
    const rect = canvas.getBoundingClientRect();
    const sx = (e.clientX - rect.left) * (canvas.width / rect.width);
    const sy = (e.clientY - rect.top) * (canvas.height / rect.height);
    const { pad, step } = getMetrics();
    const c = Math.round((sx - pad) / step);
    const r = Math.round((sy - pad) / step);
    if (r >= 0 && r < SIZE && c >= 0 && c < SIZE) return [r, c];
    return null;
  }

  // Events
  canvas.addEventListener('mousemove', (e) => {
    const rc = eventToRC(e);
    const changed = (rc && !hoverRC) || (!rc && hoverRC) || (rc && hoverRC && (rc[0] !== hoverRC[0] || rc[1] !== hoverRC[1]));
    if (changed) {
      hoverRC = rc;
      drawBoard();
    }
  });

  canvas.addEventListener('mouseleave', () => {
    hoverRC = null;
    drawBoard();
  });

  canvas.addEventListener('click', (e) => {
    if (!isHumanTurn() || thinking) return;
    const rc = eventToRC(e);
    if (!rc) return;
    if (applyMove(rc[0], rc[1])) {
      lastSearch = null;
      maybeTriggerAI();
    }
  });

  btnNew.addEventListener('click', resetGame);
  btnUndo.addEventListener('click', undoMove);
  btnHint.addEventListener('click', () => {
    if (winner === 0 && !thinking) startSearch(true);
  });

  selMode.addEventListener('change', () => {
    if (aiTimer) { clearTimeout(aiTimer); aiTimer = null; }
    updateStatus();
    maybeTriggerAI();
  });

  selRule.addEventListener('change', resetGame);

  rngTime.addEventListener('input', () => {
    strengthLabel.textContent = LEVELS[parseInt(rngTime.value, 10)].label;
  });

  [chkHeatmap, chkThreats, chkNumbers].forEach((el) => {
    el.addEventListener('change', drawBoard);
  });

  pvBox.addEventListener('mouseenter', () => { showPVPreview = true; drawBoard(); });
  pvBox.addEventListener('mouseleave', () => { showPVPreview = false; drawBoard(); });
  window.addEventListener('resize', () => {
    if (lastSearch) updateEval(lastSearch.score, lastSearch.turn, lastSearch.mateIn);
  });

  // Boot
  strengthLabel.textContent = LEVELS[parseInt(rngTime.value, 10)].label;
  drawBoard();
  updateStatus();
})();
