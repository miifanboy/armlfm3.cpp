#!/usr/bin/env python3
"""Independent float32 reference forward pass for LFM3 (validates armlfm3.cpp).

Reads the original QAD-Q4_0 GGUF with numpy only, runs a plain float32 forward
pass on a list of token ids and writes the final-position logits to a binary
float32 file for comparison against `armlfm-cli --dump-logits`.

Usage:
  python tools/ref_forward.py --gguf model.gguf --ids 124894,124899,... --out logits.bin
  python tools/ref_forward.py --gguf model.gguf --ids-file ids.txt --out logits.bin
"""
import argparse
import mmap
import struct
import sys
import numpy as np


class Gguf:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        mm = self.mm
        assert mm[:4] == b"GGUF"
        pos = 4
        ver, = struct.unpack_from("<I", mm, pos); pos += 4
        nt, nkv = struct.unpack_from("<QQ", mm, pos); pos += 16
        self.ver = ver

        def rstr(p):
            n, = struct.unpack_from("<Q", mm, p); p += 8
            return mm[p:p + n].decode("utf-8", "replace"), p + n

        fm = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
              5: ("<i", 4), 6: ("<f", 4), 7: ("<B", 1), 10: ("<d", 8), 12: ("<q", 8)}

        def rval(p, t):
            if t in fm:
                fmt, sz = fm[t]
                return struct.unpack_from(fmt, mm, p)[0], p + sz
            if t == 8:
                return rstr(p)
            if t == 9:
                et, n = struct.unpack_from("<IQ", mm, p); p += 12
                arr = []
                if et == 8:
                    for _ in range(n):
                        v, p = rstr(p)
                        arr.append(v)
                else:
                    for _ in range(n):
                        v, p = rval(p, et)
                        arr.append(v)
                return arr, p
            raise Exception("kv type %d" % t)

        self.kv = {}
        for _ in range(nkv):
            k, pos = rstr(pos)
            t, = struct.unpack_from("<I", mm, pos); pos += 4
            v, pos = rval(pos, t)
            self.kv[k] = v
        self.tensors = {}
        for _ in range(nt):
            name, pos = rstr(pos)
            nd, = struct.unpack_from("<I", mm, pos); pos += 4
            dims = struct.unpack_from("<%dQ" % nd, mm, pos); pos += 8 * nd
            t, off = struct.unpack_from("<IQ", mm, pos); pos += 12
            self.tensors[name] = (t, dims, off)
        self.align = self.kv.get("general.alignment", 32)
        self.data_off = (pos + self.align - 1) // self.align * self.align

    def raw(self, name):
        t, dims, off = self.tensors[name]
        return self.mm[self.data_off + off:], t, dims

    def f32(self, name, shape=None):
        buf, t, dims = self.raw(name)
        assert t == 0, "expected F32 for %s" % name
        n = int(np.prod(dims))
        # gguf stores ne[0] contiguous; return logical shape with ne[0] as last axis
        arr = np.frombuffer(buf, dtype=np.float32, count=n).reshape(tuple(reversed(dims)))
        return arr.copy() if shape is None else arr.reshape(shape)

    def dequant(self, name, rows, cols):
        """returns float32 [rows, cols] in row-major (rows = gguf ne1, cols = ne0)"""
        buf, t, dims = self.raw(name)
        assert dims[0] == cols and dims[1] == rows, (name, dims, rows, cols)
        n = rows * cols
        if t == 2:  # Q4_0: 18 bytes per 32
            nb = n // 32
            blocks = np.frombuffer(buf, dtype=np.uint8, count=nb * 18).reshape(nb, 18)
            d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(nb)
            qs = blocks[:, 2:18]
            lo = (qs & 0x0F).astype(np.int8) - 8
            hi = (qs >> 4).astype(np.int8) - 8
            out = np.empty((nb, 32), dtype=np.float32)
            out[:, :16] = lo
            out[:, 16:] = hi
            out *= d[:, None]
            return out.reshape(rows, cols)
        if t == 14:  # Q6_K: 210 bytes per 256
            nb = n // 256
            blocks = np.frombuffer(buf, dtype=np.uint8, count=nb * 210).reshape(nb, 210)
            d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(nb)
            ql = blocks[:, 0:128]
            qh = blocks[:, 128:192]
            sc = blocks[:, 192:208].copy().view(np.int8).astype(np.float32)
            out = np.empty((nb, 256), dtype=np.float32)
            for half in range(2):
                qlh = ql[:, half * 64:(half + 1) * 64]
                qhh = qh[:, half * 32:(half + 1) * 32]
                sch = sc[:, half * 8:(half + 1) * 8]
                base = half * 128
                for l in range(32):
                    is_ = l // 16
                    q1 = ((qlh[:, l] & 0xF) | (((qhh[:, l] >> 0) & 3) << 4)).astype(np.int8) - 32
                    q2 = ((qlh[:, l + 32] & 0xF) | (((qhh[:, l] >> 2) & 3) << 4)).astype(np.int8) - 32
                    q3 = ((qlh[:, l] >> 4) | (((qhh[:, l] >> 4) & 3) << 4)).astype(np.int8) - 32
                    q4 = ((qlh[:, l + 32] >> 4) | (((qhh[:, l] >> 6) & 3) << 4)).astype(np.int8) - 32
                    out[:, base + l + 0] = q1 * sch[:, is_ + 0]
                    out[:, base + l + 32] = q2 * sch[:, is_ + 2]
                    out[:, base + l + 64] = q3 * sch[:, is_ + 4]
                    out[:, base + l + 96] = q4 * sch[:, is_ + 6]
            out *= d[:, None]
            return out.reshape(rows, cols)
        if t == 0:
            return np.frombuffer(buf, dtype=np.float32, count=n).reshape(rows, cols).copy()
        raise Exception("unsupported gguf type %d for %s" % (t, name))


def rmsnorm(x, w, eps):
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * w


def rope_neox(x, positions, theta_base, freq_factors):
    # x: [T, n_heads, head_dim]
    T, nh, hd = x.shape
    half = hd // 2
    i = np.arange(half, dtype=np.float32)
    inv = (theta_base ** (-2.0 * i / hd)).astype(np.float32)
    if freq_factors is not None:
        inv = inv / freq_factors.astype(np.float32)
    theta = positions[:, None].astype(np.float32) * inv[None, :]
    c = np.cos(theta)[:, None, :]
    s = np.sin(theta)[:, None, :]
    x0 = x[..., :half].copy()
    x1 = x[..., half:].copy()
    x[..., :half] = x0 * c - x1 * s
    x[..., half:] = x0 * s + x1 * c
    return x


def silu(x):
    return x / (1.0 + np.exp(-x))


def forward(g, ids, verbose=False):
    n_embd = g.kv["lfm3.embedding_length"]
    n_ff = g.kv["lfm3.feed_forward_length"]
    n_layers = g.kv["lfm3.block_count"]
    n_head = g.kv["lfm3.attention.head_count"]
    head_dim = g.kv["lfm3.attention.key_length"]
    eps = g.kv["lfm3.attention.layer_norm_rms_epsilon"]
    rope_base = g.kv["lfm3.rope.freq_base"]
    rope_base_swa = g.kv["lfm3.rope.freq_base_swa"]
    window = g.kv["lfm3.attention.sliding_window"]
    l_cache = g.kv["lfm3.shortconv.l_cache"]
    kv_heads = g.kv["lfm3.attention.head_count_kv"]
    swa_pat = g.kv["lfm3.attention.sliding_window_pattern"]
    rope_freqs = g.f32("rope_freqs.weight")
    n_vocab = len(g.kv["tokenizer.ggml.tokens"])

    T = len(ids)
    pos = np.arange(T, dtype=np.float32)
    # token embedding (Q6_K), only the rows we need
    emb = np.zeros((T, n_embd), dtype=np.float32)
    buf, t, dims = g.raw("token_embd.weight")
    for ti, tok in enumerate(ids):
        # dequantize a single row of Q6_K: row index tok -> bytes tok * (n_embd/256*210)
        row_bytes = (n_embd // 256) * 210
        toff = g.tensors["token_embd.weight"][2]
        sub = g.mm[g.data_off + toff + tok * row_bytes: g.data_off + toff + (tok + 1) * row_bytes]
        blocks = np.frombuffer(sub, dtype=np.uint8).reshape(-1, 210)
        nb = blocks.shape[0]
        d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(nb)
        ql, qh, sc = blocks[:, 0:128], blocks[:, 128:192], blocks[:, 192:208].copy().view(np.int8).astype(np.float32)
        out = np.empty((nb, 256), dtype=np.float32)
        for half in range(2):
            qlh = ql[:, half * 64:(half + 1) * 64]
            qhh = qh[:, half * 32:(half + 1) * 32]
            sch = sc[:, half * 8:(half + 1) * 8]
            base = half * 128
            for l in range(32):
                is_ = l // 16
                q1 = ((qlh[:, l] & 0xF) | (((qhh[:, l] >> 0) & 3) << 4)).astype(np.int8) - 32
                q2 = ((qlh[:, l + 32] & 0xF) | (((qhh[:, l] >> 2) & 3) << 4)).astype(np.int8) - 32
                q3 = ((qlh[:, l] >> 4) | (((qhh[:, l] >> 4) & 3) << 4)).astype(np.int8) - 32
                q4 = ((qlh[:, l + 32] >> 4) | (((qhh[:, l] >> 6) & 3) << 4)).astype(np.int8) - 32
                out[:, base + l + 0] = q1 * sch[:, is_ + 0]
                out[:, base + l + 32] = q2 * sch[:, is_ + 2]
                out[:, base + l + 64] = q3 * sch[:, is_ + 4]
                out[:, base + l + 96] = q4 * sch[:, is_ + 6]
        emb[ti] = (out * d[:, None]).reshape(-1)

    x = emb
    for il in range(n_layers):
        pfx = "blk.%d." % il
        nkv = kv_heads[il]
        is_swa = swa_pat[il] != 0
        xn = rmsnorm(x, g.f32(pfx + "attn_norm.weight"), eps)
        if nkv == 0:
            # shortconv layer
            win = g.f32(pfx + "shortconv.conv.weight").T.copy()  # [l_cache(tap), n_embd]
            w_in = g.dequant(pfx + "shortconv.in_proj.weight", 3 * n_embd, n_embd)
            proj = xn @ w_in.T
            b, c, xx = proj[:, :n_embd], proj[:, n_embd:2 * n_embd], proj[:, 2 * n_embd:]
            bx = b * xx
            padded = np.vstack([np.zeros((l_cache - 1, n_embd), dtype=np.float32), bx])
            y = np.zeros((T, n_embd), dtype=np.float32)
            for t in range(T):
                for k in range(l_cache):
                    y[t] += padded[t + k] * win[k]
            y = y * c
            w_out = g.dequant(pfx + "shortconv.out_proj.weight", n_embd, n_embd)
            h = y @ w_out.T
        else:
            wq = g.dequant(pfx + "attn_q.weight", n_head * head_dim, n_embd)
            wk = g.dequant(pfx + "attn_k.weight", nkv * head_dim, n_embd)
            wv = g.dequant(pfx + "attn_v.weight", nkv * head_dim, n_embd)
            wg = g.dequant(pfx + "attn_gate.weight", n_head, n_embd)
            q = (xn @ wq.T).reshape(T, n_head, head_dim)
            k = (xn @ wk.T).reshape(T, nkv, head_dim)
            v = (xn @ wv.T).reshape(T, nkv, head_dim)
            gate = 1.0 / (1.0 + np.exp(-(xn @ wg.T)))
            qn = g.f32(pfx + "attn_q_norm.weight")
            kn = g.f32(pfx + "attn_k_norm.weight")
            q = rmsnorm(q, qn, eps)
            k = rmsnorm(k, kn, eps)
            theta = rope_base_swa if is_swa else rope_base
            ff = None if is_swa else rope_freqs
            q = rope_neox(q, pos, theta, ff)
            k = rope_neox(k, pos, theta, ff)
            attn_out = np.zeros((T, n_head, head_dim), dtype=np.float32)
            group = n_head // nkv
            scale = 1.0 / np.sqrt(head_dim)
            for t in range(T):
                kstart = max(0, t - window + 1) if is_swa else 0
                for h in range(n_head):
                    kh = h // group
                    scores = (k[kstart:t + 1, kh, :] @ q[t, h, :]) * scale
                    scores -= scores.max()
                    p = np.exp(scores)
                    p /= p.sum()
                    attn_out[t, h] = p @ v[kstart:t + 1, kh, :]
            attn_out *= gate[:, :, None]
            wo = g.dequant(pfx + "attn_output.weight", n_embd, n_head * head_dim)
            h = attn_out.reshape(T, n_head * head_dim) @ wo.T
        if pfx + "post_attention_norm.weight" in g.tensors:
            h = rmsnorm(h, g.f32(pfx + "post_attention_norm.weight"), eps)
        x = x + h
        fn = rmsnorm(x, g.f32(pfx + "ffn_norm.weight"), eps)
        wgate = g.dequant(pfx + "ffn_gate.weight", n_ff, n_embd)
        wup = g.dequant(pfx + "ffn_up.weight", n_ff, n_embd)
        wdown = g.dequant(pfx + "ffn_down.weight", n_embd, n_ff)
        ff_out = (silu(fn @ wgate.T) * (fn @ wup.T)) @ wdown.T
        if pfx + "post_ffw_norm.weight" in g.tensors:
            ff_out = rmsnorm(ff_out, g.f32(pfx + "post_ffw_norm.weight"), eps)
        x = x + ff_out
        if verbose:
            print("layer %d done" % il, file=sys.stderr)

    final = rmsnorm(x, g.f32("output_norm.weight"), eps)
    # lm_head is tied to token_embd.weight (Q6_K): compute in row chunks
    logits = np.zeros(n_vocab, dtype=np.float32)
    chunk = 8192
    for r0 in range(0, n_vocab, chunk):
        r1 = min(n_vocab, r0 + chunk)
        w = dequant_embd_rows(g, r0, r1, n_embd)
        logits[r0:r1] = w @ final[-1]
    return logits


def dequant_embd_rows(g, r0, r1, cols):
    off = g.tensors["token_embd.weight"][2]
    row_bytes = (cols // 256) * 210
    start = g.data_off + off + r0 * row_bytes
    end = g.data_off + off + r1 * row_bytes
    buf = g.mm[start:end]
    nb = (r1 - r0) * (cols // 256)
    blocks = np.frombuffer(buf, dtype=np.uint8).reshape(nb, 210)
    d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(nb)
    ql, qh, sc = blocks[:, 0:128], blocks[:, 128:192], blocks[:, 192:208].copy().view(np.int8).astype(np.float32)
    out = np.empty((nb, 256), dtype=np.float32)
    for half in range(2):
        qlh = ql[:, half * 64:(half + 1) * 64]
        qhh = qh[:, half * 32:(half + 1) * 32]
        sch = sc[:, half * 8:(half + 1) * 8]
        base = half * 128
        for l in range(32):
            is_ = l // 16
            q1 = ((qlh[:, l] & 0xF) | (((qhh[:, l] >> 0) & 3) << 4)).astype(np.int8) - 32
            q2 = ((qlh[:, l + 32] & 0xF) | (((qhh[:, l] >> 2) & 3) << 4)).astype(np.int8) - 32
            q3 = ((qlh[:, l] >> 4) | (((qhh[:, l] >> 4) & 3) << 4)).astype(np.int8) - 32
            q4 = ((qlh[:, l + 32] >> 4) | (((qhh[:, l] >> 6) & 3) << 4)).astype(np.int8) - 32
            out[:, base + l + 0] = q1 * sch[:, is_ + 0]
            out[:, base + l + 32] = q2 * sch[:, is_ + 2]
            out[:, base + l + 64] = q3 * sch[:, is_ + 4]
            out[:, base + l + 96] = q4 * sch[:, is_ + 6]
    out *= d[:, None]
    return out.reshape(r1 - r0, cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--ids-file", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    if args.ids_file:
        txt = open(args.ids_file).read().strip()
    else:
        txt = args.ids
    ids = [int(t) for t in txt.replace("\n", ",").split(",") if t.strip() != ""]
    g = Gguf(args.gguf)
    logits = forward(g, ids, args.verbose)
    logits.astype(np.float32).tofile(args.out)
    top = np.argsort(-logits)[:5]
    print("reference top-5:", [(int(t), float(logits[t])) for t in top])


if __name__ == "__main__":
    main()
