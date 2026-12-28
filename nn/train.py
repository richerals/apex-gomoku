"""
Pure-NumPy Vectorized Fully-Convolutional Policy-Value ResNet for 15x15 Gomoku.
Zero PyTorch/CUDA dependency — runs fast on CPU OpenBLAS with im2col + Adam +
8-fold dihedral symmetry augmentation, then exports compact JSON weights that
run directly inside Node.js and the browser!

Architecture (receptive field = 15x15, translation-equivariant!):
  Input:  (B, 4, 15, 15)  [myStones, oppStones, lastMove, empty]
  Stem:   Conv(4 -> C, 3x3, pad=1) -> ReLU
  Block1: Conv(C -> C, 3x3, pad=1) -> ReLU -> Conv(C -> C, 3x3, pad=1) + skip -> ReLU
  Block2: Conv(C -> C, 3x3, pad=1) -> ReLU -> Conv(C -> C, 3x3, pad=1) + skip -> ReLU
  Block3: Conv(C -> C, 3x3, pad=1) -> ReLU -> Conv(C -> C, 3x3, pad=1) + skip -> ReLU
  Policy: Conv(C -> 8, 1x1) -> ReLU -> Conv(8 -> 1, 1x1) -> masked softmax (225)
  Value:  Conv(C -> 4, 1x1) -> ReLU -> [GlobalAvg, GlobalMax] (8) -> FC(24) -> ReLU -> FC(1) -> tanh
"""

import argparse
import json
import os
import time
import numpy as np

SIZE = 15
CELLS = SIZE * SIZE


def im2col_3x3(x):
    """x: (B, C, 15, 15) -> col: (B*225, C*9) float32"""
    B, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode='constant')
    # Vectorized slice stack over 3x3 kernel offsets (faster & contiguous in NumPy)
    cols = np.empty((B, H, W, C, 3, 3), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            cols[:, :, :, :, ky, kx] = xp[:, :, ky:ky + H, kx:kx + W].transpose(0, 2, 3, 1)
    return cols.reshape(B * H * W, C * 9)


def col2im_3x3(dcol, B, C, H=SIZE, W=SIZE):
    """dcol: (B*225, C*9) -> dx: (B, C, 15, 15) float32"""
    dc = dcol.reshape(B, H, W, C, 3, 3)
    dxp = np.zeros((B, C, H + 2, W + 2), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            dxp[:, :, ky:ky + H, kx:kx + W] += dc[:, :, :, :, ky, kx].transpose(0, 3, 1, 2)
    return dxp[:, :, 1:1 + H, 1:1 + W]


class Conv3x3:
    def __init__(self, cin, cout, rng):
        self.cin = cin
        self.cout = cout
        scale = np.sqrt(2.0 / (cin * 9))
        self.W = (rng.standard_normal((cin * 9, cout)) * scale).astype(np.float32)
        self.b = np.zeros((cout,), dtype=np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cache = None

    def forward(self, x):
        B, C, H, W = x.shape
        col = im2col_3x3(x)                      # (B*225, C*9)
        out = col @ self.W + self.b              # (B*225, cout)
        self._cache = (col, B, C, H, W)
        return out.reshape(B, H, W, self.cout).transpose(0, 3, 1, 2)

    def backward(self, dout):
        col, B, C, H, W = self._cache
        do = dout.transpose(0, 2, 3, 1).reshape(B * H * W, self.cout)
        self.dW = col.T @ do
        self.db = do.sum(axis=0)
        dcol = do @ self.W.T
        return col2im_3x3(dcol, B, C, H, W)

    def params(self):
        return [('W', self.W, self.dW), ('b', self.b, self.db)]


class Conv1x1:
    def __init__(self, cin, cout, rng, init_scale=None):
        self.cin = cin
        self.cout = cout
        scale = init_scale if init_scale is not None else np.sqrt(2.0 / cin)
        self.W = (rng.standard_normal((cin, cout)) * scale).astype(np.float32)
        self.b = np.zeros((cout,), dtype=np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cache = None

    def forward(self, x):
        B, C, H, W = x.shape
        xf = x.transpose(0, 2, 3, 1).reshape(B * H * W, C)
        out = xf @ self.W + self.b
        self._cache = (xf, B, C, H, W)
        return out.reshape(B, H, W, self.cout).transpose(0, 3, 1, 2)

    def backward(self, dout):
        xf, B, C, H, W = self._cache
        do = dout.transpose(0, 2, 3, 1).reshape(B * H * W, self.cout)
        self.dW = xf.T @ do
        self.db = do.sum(axis=0)
        dx = do @ self.W.T
        return dx.reshape(B, H, W, C).transpose(0, 3, 1, 2)

    def params(self):
        return [('W', self.W, self.dW), ('b', self.b, self.db)]


class Linear:
    def __init__(self, din, dout, rng, scale=None):
        s = scale if scale is not None else np.sqrt(2.0 / din)
        self.W = (rng.standard_normal((din, dout)) * s).astype(np.float32)
        self.b = np.zeros((dout,), dtype=np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = None

    def forward(self, x):
        self._x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW = self._x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T

    def params(self):
        return [('W', self.W, self.dW), ('b', self.b, self.db)]


class GomokuResNet:
    def __init__(self, channels=24, num_blocks=3, seed=42):
        rng = np.random.default_rng(seed)
        self.channels = channels
        self.num_blocks = num_blocks
        self.stem = Conv3x3(4, channels, rng)
        self.blocks = [(Conv3x3(channels, channels, rng), Conv3x3(channels, channels, rng)) for _ in range(num_blocks)]
        self.pol1 = Conv1x1(channels, 8, rng)
        self.pol2 = Conv1x1(8, 1, rng, init_scale=0.1)
        self.val1 = Conv1x1(channels, 4, rng)
        self.val_fc1 = Linear(8, 24, rng)
        self.val_fc2 = Linear(24, 1, rng, scale=0.1)

        self.all_layers = [('stem', self.stem)]
        for i, (c1, c2) in enumerate(self.blocks):
            self.all_layers.append((f'b{i}_c1', c1))
            self.all_layers.append((f'b{i}_c2', c2))
        self.all_layers.extend([
            ('pol1', self.pol1),
            ('pol2', self.pol2),
            ('val1', self.val1),
            ('val_fc1', self.val_fc1),
            ('val_fc2', self.val_fc2),
        ])

        # Adam state
        self.adam_m = {}
        self.adam_v = {}
        self.t = 0
        for lname, layer in self.all_layers:
            for pname, p, _ in layer.params():
                key = f'{lname}.{pname}'
                self.adam_m[key] = np.zeros_like(p)
                self.adam_v[key] = np.zeros_like(p)

    def param_count(self):
        return sum(p.size for _, layer in self.all_layers for _, p, _ in layer.params())

    def forward(self, x):
        # Stem
        h = self.stem.forward(x)
        self._stem_mask = h > 0
        h = h * self._stem_mask

        # Residual blocks
        self._blk_masks = []
        for c1, c2 in self.blocks:
            z1 = c1.forward(h)
            m1 = z1 > 0
            a1 = z1 * m1
            z2 = c2.forward(a1)
            s = h + z2
            m2 = s > 0
            h = s * m2
            self._blk_masks.append((m1, m2))

        # Policy head: (B, 1, 15, 15) -> (B, 225)
        p1 = self.pol1.forward(h)
        self._p1_mask = p1 > 0
        p1 = p1 * self._p1_mask
        logits = self.pol2.forward(p1).reshape(x.shape[0], CELLS)

        # Value head: Conv(C->4, 1x1) -> ReLU -> [mean, max] -> FC(8->24) -> ReLU -> FC(24->1) -> tanh
        v1 = self.val1.forward(h)
        self._v1_mask = v1 > 0
        v1 = v1 * self._v1_mask
        v_mean = v1.mean(axis=(2, 3))                # (B, 4)
        v_flat = v1.reshape(v1.shape[0], 4, CELLS)
        v_max_idx = v_flat.argmax(axis=2)            # (B, 4)
        v_max = v_flat.max(axis=2)                   # (B, 4)
        self._v_max_idx = v_max_idx
        vf = np.concatenate([v_mean, v_max], axis=1) # (B, 8)
        vh = self.val_fc1.forward(vf)
        self._vh_mask = vh > 0
        vh = vh * self._vh_mask
        v_pre = self.val_fc2.forward(vh)
        val = np.tanh(v_pre).reshape(-1)
        self._val = val

        return logits, val

    def backward(self, dlogits, dval):
        B = dlogits.shape[0]
        # Policy head backward
        dp2 = dlogits.reshape(B, 1, SIZE, SIZE)
        dp1 = self.pol2.backward(dp2) * self._p1_mask
        dh = self.pol1.backward(dp1)

        # Value head backward
        dv_pre = (dval * (1.0 - self._val * self._val)).reshape(B, 1)
        dvh = self.val_fc2.backward(dv_pre) * self._vh_mask
        dvf = self.val_fc1.backward(dvh)
        dv_mean = dvf[:, :4] / CELLS
        dv_max = dvf[:, 4:]
        dv1 = np.broadcast_to(dv_mean[:, :, None, None], (B, 4, SIZE, SIZE)).copy()
        dv1_flat = dv1.reshape(B, 4, CELLS)
        b_idx = np.arange(B)[:, None]
        c_idx = np.arange(4)[None, :]
        dv1_flat[b_idx, c_idx, self._v_max_idx] += dv_max
        dv1 = dv1 * self._v1_mask
        dh = dh + self.val1.backward(dv1)

        # ResBlocks backward
        for i in range(self.num_blocks - 1, -1, -1):
            c1, c2 = self.blocks[i]
            m1, m2 = self._blk_masks[i]
            ds = dh * m2
            da1 = c2.backward(ds) * m1
            dh = ds + c1.backward(da1)

        # Stem backward
        self.stem.backward(dh * self._stem_mask)

    def adam_step(self, lr, wd=1e-4, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        b1c = 1.0 - beta1 ** self.t
        b2c = 1.0 - beta2 ** self.t
        for lname, layer in self.all_layers:
            for pname, p, g in layer.params():
                key = f'{lname}.{pname}'
                if pname == 'W' and wd > 0:
                    g = g + wd * p
                m = self.adam_m[key]
                v = self.adam_v[key]
                m *= beta1
                m += (1.0 - beta1) * g
                v *= beta2
                v += (1.0 - beta2) * (g * g)
                m_hat = m / b1c
                v_hat = v / b2c
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def export_json(self, path):
        weights = {}
        for lname, layer in self.all_layers:
            if isinstance(layer, Conv3x3):
                # Store W as flat list, shape [cin*9, cout]
                weights[lname] = {
                    'type': 'conv3x3',
                    'cin': layer.cin,
                    'cout': layer.cout,
                    'W': np.round(layer.W, 5).ravel().tolist(),
                    'b': np.round(layer.b, 5).ravel().tolist(),
                }
            elif isinstance(layer, Conv1x1):
                weights[lname] = {
                    'type': 'conv1x1',
                    'cin': layer.cin,
                    'cout': layer.cout,
                    'W': np.round(layer.W, 5).ravel().tolist(),
                    'b': np.round(layer.b, 5).ravel().tolist(),
                }
            elif isinstance(layer, Linear):
                weights[lname] = {
                    'type': 'linear',
                    'din': layer.W.shape[0],
                    'dout': layer.W.shape[1],
                    'W': np.round(layer.W, 5).ravel().tolist(),
                    'b': np.round(layer.b, 5).ravel().tolist(),
                }
        data = {
            'size': SIZE,
            'channels': self.channels,
            'num_blocks': self.num_blocks,
            'params': self.param_count(),
            'weights': weights,
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        size_kb = os.path.getsize(path) / 1024.0
        print(f'Exported model ({self.param_count():,} params, {size_kb:.1f} KB) -> {path}')


def apply_symmetry(planes, target_rc, sym_id):
    """Apply one of 8 dihedral symmetries (4 rotations x 2 flips) to (B,4,15,15)."""
    k = sym_id & 3
    flip = (sym_id >> 2) & 1
    out = planes
    r, c = target_rc
    if k == 1:
        out = np.rot90(out, 1, axes=(2, 3))
        r, c = SIZE - 1 - c, r
    elif k == 2:
        out = np.rot90(out, 2, axes=(2, 3))
        r, c = SIZE - 1 - r, SIZE - 1 - c
    elif k == 3:
        out = np.rot90(out, 3, axes=(2, 3))
        r, c = c, SIZE - 1 - r
    if flip:
        out = out[:, :, :, ::-1]
        c = SIZE - 1 - c
    return np.ascontiguousarray(out), (r, c)


def load_dataset(data_dir):
    boards = np.fromfile(os.path.join(data_dir, 'dataset_boards.bin'), dtype=np.uint8).reshape(-1, SIZE, SIZE)
    meta = np.fromfile(os.path.join(data_dir, 'dataset_meta.bin'), dtype=np.uint8).reshape(-1, 2)
    vals = np.fromfile(os.path.join(data_dir, 'dataset_values.bin'), dtype=np.float32)

    N = boards.shape[0]
    planes = np.zeros((N, 4, SIZE, SIZE), dtype=np.float32)
    planes[:, 0] = (boards == 1).astype(np.float32)
    planes[:, 1] = (boards == 2).astype(np.float32)
    last_moves = meta[:, 0]
    valid_last = last_moves < CELLS
    idxs = np.where(valid_last)[0]
    planes[idxs, 2, last_moves[idxs] // SIZE, last_moves[idxs] % SIZE] = 1.0
    planes[:, 3] = (boards == 0).astype(np.float32)

    targets = meta[:, 1].astype(np.int64)
    return planes, targets, vals


def masked_policy_loss_and_grad(logits, empty_mask, targets):
    """Exact cross-entropy over EMPTY squares only."""
    B = logits.shape[0]
    masked = np.where(empty_mask > 0.5, logits, -1e9)
    max_l = masked.max(axis=1, keepdims=True)
    exps = np.exp(masked - max_l) * (empty_mask > 0.5)
    probs = exps / (exps.sum(axis=1, keepdims=True) + 1e-12)

    t_probs = probs[np.arange(B), targets]
    loss = -np.log(np.clip(t_probs, 1e-9, 1.0)).mean()

    dlogits = probs.copy()
    dlogits[np.arange(B), targets] -= 1.0
    dlogits *= (empty_mask > 0.5)
    dlogits /= B

    pred_top1 = probs.argmax(axis=1)
    top1_acc = (pred_top1 == targets).mean()
    top3_idx = np.argpartition(probs, -3, axis=1)[:, -3:]
    top3_acc = (top3_idx == targets[:, None]).any(axis=1).mean()
    return loss, dlogits, top1_acc, top3_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.json'))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--channels', type=int, default=24)
    parser.add_argument('--blocks', type=int, default=3)
    parser.add_argument('--lr', type=float, default=2.5e-3)
    parser.add_argument('--val-weight', type=float, default=1.2)
    args = parser.parse_args()

    planes, targets, vals = load_dataset(args.data_dir)
    N = planes.shape[0]
    print(f'Loaded {N:,} unique positions from {args.data_dir}')

    rng = np.random.default_rng(12345)
    perm = rng.permutation(N)
    split = int(N * 0.9)
    tr_idx, va_idx = perm[:split], perm[split:]

    model = GomokuResNet(channels=args.channels, num_blocks=args.blocks, seed=42)
    print(f'Initialized GomokuResNet (C={args.channels}, blocks={args.blocks}, params={model.param_count():,})')

    t_start = time.time()
    best_val_top1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        # Cosine LR schedule
        frac = (epoch - 1) / max(1, args.epochs - 1)
        lr = args.lr * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * frac)))

        rng.shuffle(tr_idx)
        tr_ploss = tr_vloss = tr_top1 = tr_top3 = 0.0
        batches = 0

        for start in range(0, len(tr_idx), args.batch):
            bi = tr_idx[start:start + args.batch]
            if len(bi) < 4:
                continue
            bx = planes[bi]
            bt = targets[bi]
            bv = vals[bi]

            # Random dihedral symmetry per batch (8x effective dataset size!)
            sym = int(rng.integers(0, 8))
            tr_r, tr_c = bt // SIZE, bt % SIZE
            bx_aug, (nr, nc) = apply_symmetry(bx, (tr_r, tr_c), sym)
            bt_aug = nr * SIZE + nc
            empty_mask = bx_aug[:, 3].reshape(len(bi), CELLS)

            logits, pred_v = model.forward(bx_aug)
            p_loss, dlogits, top1, top3 = masked_policy_loss_and_grad(logits, empty_mask, bt_aug)
            diff_v = pred_v - bv
            v_loss = float(np.mean(diff_v * diff_v))
            dval = (2.0 * args.val_weight / len(bi)) * diff_v

            model.backward(dlogits, dval)
            model.adam_step(lr=lr, wd=1e-4)

            tr_ploss += p_loss
            tr_vloss += v_loss
            tr_top1 += top1
            tr_top3 += top3
            batches += 1

        # Validation
        va_ploss = va_vloss = va_top1 = va_top3 = va_sign = 0.0
        vb = 0
        for start in range(0, len(va_idx), 128):
            bi = va_idx[start:start + 128]
            bx = planes[bi]
            bt = targets[bi]
            bv = vals[bi]
            empty_mask = bx[:, 3].reshape(len(bi), CELLS)
            logits, pred_v = model.forward(bx)
            p_loss, _, top1, top3 = masked_policy_loss_and_grad(logits, empty_mask, bt)
            diff_v = pred_v - bv
            va_ploss += p_loss
            va_vloss += float(np.mean(diff_v * diff_v))
            va_top1 += top1
            va_top3 += top3
            va_sign += float(np.mean((pred_v >= 0) == (bv >= 0)))
            vb += 1

        tr_ploss /= batches; tr_vloss /= batches; tr_top1 /= batches; tr_top3 /= batches
        va_ploss /= vb; va_vloss /= vb; va_top1 /= vb; va_top3 /= vb; va_sign /= vb
        elapsed = time.time() - t_start

        print(
            f'Epoch {epoch:2d}/{args.epochs} | lr={lr:.5f} | '
            f'tr_p={tr_ploss:.3f} tr_v={tr_vloss:.3f} acc1={tr_top1*100:4.1f}% | '
            f'val_p={va_ploss:.3f} val_v={va_vloss:.3f} acc1={va_top1*100:4.1f}% acc3={va_top3*100:4.1f}% vsign={va_sign*100:4.1f}% | '
            f'{elapsed:.1f}s'
        )
        history.append({
            'epoch': epoch,
            'tr_p': round(float(tr_ploss), 4),
            'tr_v': round(float(tr_vloss), 4),
            'val_p': round(float(va_ploss), 4),
            'val_v': round(float(va_vloss), 4),
            'val_top1': round(float(va_top1), 4),
            'val_top3': round(float(va_top3), 4),
            'val_sign': round(float(va_sign), 4),
        })

        if va_top1 > best_val_top1:
            best_val_top1 = va_top1
            model.export_json(args.out)

    hist_path = os.path.join(args.data_dir, 'train_history.json')
    with open(hist_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    print(f'Done! Best val top-1 accuracy: {best_val_top1*100:.2f}% | Total time: {time.time() - t_start:.1f}s')


if __name__ == '__main__':
    main()
