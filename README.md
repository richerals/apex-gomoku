# ApexGomoku — Five-in-a-Row (Gomoku) AI

Play directly in your browser against **ApexGomoku**, a high-strength, zero-dependency 15×15 Gomoku engine combining exact 9-cell pattern tables, VCF/VCT threat-space solvers, and iterative-deepening PVS search — alongside an experimental pure-NumPy **Policy-Value ResNet** trained from scratch.

**Live Demo:** https://richerals.github.io/apex-gomoku/

## Features
- **Interactive wooden-board UI** (`index.html`, `app.js`, `worker.js`) running entirely client-side in a Web Worker
- **Modes:** Play Black vs AI, Play White vs AI, AI vs AI, Local 2 Player
- **Rules:** Freestyle (5+ in a row wins) & Exact 5 (overline 6+ does not win)
- **Live telemetry:** Evaluation bar, search depth, nodes/sec, PV hover preview, `VCF`/`VCT`/`MATE`/`BOOK` badges
- **Visual overlays:** Candidate Heatmap, Threat Overlay, Move Numbers, Move History scrubbing, Undo, Hint, and stone sound effects
- **Piskvork / Gomocup protocol adapter** (`node engine/index.js --piskvork`) for external Gomoku GUIs

## Classical Engine vs Neural Network Benchmark
Both models were compared on 15×15 Freestyle Gomoku:

| Model | Puzzle Score | Match vs ApexClassic | Avg Time / Move |
|---|---:|---:|---:|
| **ApexClassic** (PVS + VCF + VCT) | **8 / 8** | — | `169.3ms` |
| **NN-MCTS60** (14,966-param ResNet + PUCT) | 6 / 8 | 0 – 6 – 0 | `425.2ms` |
| **PureNN** (1-ply ResNet policy) | 5 / 8 | — | `7.4ms` |

## Run Locally
```powershell
# Start web UI (http://127.0.0.1:8080)
node server.js

# Play in terminal
node engine/index.js --cli

# Run tactical test suite (17/17 tests)
node tests/test_engine.js

# Compare Neural Net vs Classical engine
node tests/compare_nn_vs_classic.js
```

## Retrain the Neural Net
```powershell
node nn/generate_data.js 240 40 3
python -u nn/train.py --epochs 20 --channels 16 --blocks 3 --lr 0.0045
```
