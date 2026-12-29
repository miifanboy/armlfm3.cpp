# AF3 weight format (`*.af3`)

AF3 is the custom on-disk format used by **armlfm3.cpp**. It was designed for
AArch64 NEON GEMV/GEMM kernels (ARMv8.0, RK3399 Cortex-A72/A53 — no dot-product
extension, no FP16 arithmetic) and for mmap-zero-copy inference on minimal
systems such as OpenWrt.

A single `.af3` file is self-contained: architecture config, tokenizer, tensor
index and weights. It is produced from a GGUF model by `armlfm-convert`
(validated against `LFM3-1.7B-QAD-Q4_0.gguf`).

## Design goals

| Goal | How |
|---|---|
| Minimal bytes per weight at decode time | 4-bit symmetric weights (`Q4G`): 4.5 bits/weight incl. fp16 group scale |
| NEON-friendly unpacking | int4 stored as two's complement nibbles; low nibble = weights `0..15`, high nibble = weights `16..31` → sign-extension is `vshl+vshr` / `vshr` (2 instructions per 16 weights) |
| Fast inner products without dotprod | int8 activations (`q8`, group-32 fp16 scales) dotted with int4/int8 weights using `vmull_s8` + `vpadalq_s16` |
| No decode-time scale unpack bottleneck | per-row layout separates fp16 scales (padded to 16 bytes) from weight payload so payload is always 16-byte aligned and scales convert in bulk with `FCVTL` |
| Sequential streaming / prefetch friendly | every matrix is one contiguous byte stream per row range, rows sorted by output feature |
| Accuracy preserved from QAD | `Q4_0 → Q4G` conversion is **bit-exact** (same scale, same nibbles, only re-laid out); token embeddings use `Q8G` (8.5 bpw) instead of Q6_K |
| Fast startup | whole file mmap'd; no weight processing at load time |

## File layout

All integers are little-endian.

```
offset 0      header (128 bytes)
              config JSON (UTF-8)
              tokenizer blob
              padding to 64 bytes
data_off      tensor data (each tensor 64-byte aligned, offsets relative to data_off)
index_off     tensor index: n_tensors × 120 bytes
EOF
```

### Header (128 bytes)

| Offset | Type | Field |
|---|---|---|
| 0 | char[8] | magic `"AF3MODEL"` |
| 8 | u32 | format version (`1`) |
| 12 | u32 | header bytes (`128`) |
| 16 | u64 | flags (0) |
| 24 | u64 | config JSON offset |
| 32 | u64 | config JSON size |
| 40 | u64 | tokenizer blob offset |
| 48 | u64 | tokenizer blob size |
| 56 | u64 | tensor index offset |
| 64 | u64 | n_tensors |
| 72 | u64 | data section offset |
| 80 | u64 | data section size |
| 88 | u64 | total file size |
| 96..128 | – | reserved (zero) |

### Tensor index entry (120 bytes)

| Offset | Type | Field |
|---|---|---|
| 0 | char[64] | tensor name (NUL padded, gguf naming) |
| 64 | u32 | dtype (`0`=F32, `1`=F16, `2`=Q4G, `3`=Q8G) |
| 68 | u32 | rank (1..4) |
| 72 | u64[4] | dims, **row-major**: `dims[0]` = outer (output rows), `dims[rank-1]` = contiguous (input) |
| 104 | u64 | data offset relative to `data_off` |
| 112 | u64 | byte size of the tensor |

Notes:
- GGUF stores `ne[0]` (input) as the contiguous dimension; AF3 lists 2D matrices
  as `{rows = out_features, cols = in_features}`, i.e. `dims = {ne[1], ne[0]}`.
- `blk.N.shortconv.conv.weight` (depthwise kernel) is stored transposed relative
  to GGUF: AF3 dims `{l_cache, n_embd}`, layout `kernel[tap][channel]` so taps
  for one channel are `n_embd`-strided and NEON can accumulate 4 channels/taps.
- `rope_freqs.weight` is F32 `[head_dim/2]`; values are divisors of the per-pair
  RoPE angle (`1.0` = rotate, `1e30` = keep pair unrotated, as in LFM3).

## Quantized row layouts

Both `Q4G` and `Q8G` operate on groups of **32** weights along the contiguous
(input) dimension. For a matrix row with `K` columns (`K` must be a multiple of
32 and >= 256 so the padded scale section is 16-byte aligned):

```
row = [ scales : K/32 fp16 values, padded to a multiple of 16 bytes ]
      [ payload: K/32 blocks ]
```

- `Q4G` payload: 16 bytes per block (4.0 bits/weight). Byte `j` (0..15) holds
  two two's-complement int4 values:
  - low nibble  → weight `j` (value = sign_extend4(nibble))
  - high nibble → weight `j + 16`
  Dequantized weight = `sign_extend4(nibble) * scale[b]`.
  Total: **4.5 bits/weight** (18 bytes per 32 weights).
  Note: ggml `Q4_0` nibbles are offset-8 (`value = (nibble-8)*d`); the converter
  remaps them to two's complement with `nibble ^ 0x8` while keeping `d`. The
  numerical weights are bit-identical to the source GGUF.
- `Q8G` payload: 32 signed int8 values per block (weight = `q * scale[b]`).
  Total: **8.5 bits/weight** (34 bytes per 32 weights). Used for `token_embd`
  (and the tied `lm_head`), converted from GGUF `Q6_K` via dequantize → per-32
  symmetric quantize (relative RMS error < 0.4%).
- `F32`: plain rows of `K` float32 (norms, shortconv kernels).

### Runtime activation format (not stored on disk)

The kernels take activations quantized to `q8` in the same grouping:

```
x_q : K int8 values
x_d : K/32 fp16 scales (one symmetric scale = max|x| / 127 per 32 values)
dot = sum_b (w_scale[b] * x_d[b]) * sum_{i<32} w_q[b][i] * x_q[b][i]
```

`vmull_s8` produces 8 int16 products; `vpadalq_s16` accumulates pairs into int32
lanes; `vaddvq_s32` reduces once per 32-weight block.

## Config JSON

Key fields (version 1):

```json
{
  "format": "af3", "version": 1, "arch": "lfm3",
  "name": "LFM3 1.7B QAD",
  "n_layers": 24, "n_embd": 2048, "n_ff": 7680,
  "n_head": 16, "head_dim": 128, "n_vocab": 128000,
  "rms_eps": 1e-05,
  "rope_theta": 1000000.0, "rope_theta_swa": 10000.0,
  "sliding_window": 256, "context_length": 262144,
  "shortconv_l_cache": 7,
  "tied_embeddings": true,
  "bos_token_id": 124894, "eos_token_id": 124900, "pad_token_id": 124893,
  "add_bos_token": false,
  "layer_kv_heads": [0,0,4,0,4,...],
  "layer_swa": [0,0,0,0,1,...],
  "quant": {"linear": "q4g", "embd": "q8g", "head": "q8g"}
}
```

- `layer_kv_heads[i] == 0` selects a gated short-convolution layer; otherwise the
  layer is GQA attention with that many KV heads (4 of 16 query heads).
- `layer_swa[i] != 0` marks a sliding-window attention layer (window
  `sliding_window`, rope base `rope_theta_swa`, no `rope_freqs`); otherwise
  global attention with `rope_theta` and `rope_freqs.weight`.

## Tokenizer blob

```
u32 magic = 0x33544641 ("AFT3")
u32 version = 1
u32 n_tokens, n_merges
u32 bos, eos, pad, add_bos
for each token: u16 len, raw bytes (decoded from GPT-2 byte-unicode)
u8 token_type[n_tokens]     (gguf: 1 normal, 3 control, 4 user_defined, 5 unused)
n_merges × (u32 left_id, u32 right_id)   ascending rank order
```

Merges are stored as token-id pairs (not strings): the converter verifies that
both pieces and the merged result are in the vocabulary. Special tokens (control
/ user_defined) are matched literally during tokenization; the pre-tokenizer
implements the llama3/lfm2 regex (contractions, optional prefix + letters,
`\p{N}{1,3}`, optional space + punctuation + CR/LF, whitespace runs).

## mmap / alignment rules

- `data_off` is 64-byte aligned; every tensor's `offset` is 64-byte aligned.
- Within a quantized row, the payload starts at `row + align_up(n_blocks*2, 16)`
  which is 16-byte aligned because `row_bytes` is itself a multiple of 16 for all
  LFM3 shapes (K ∈ {512, 2048, 6144, 7680}).
- Tensors are independent; a reader can mmap the file and point into the data
  section without copying.

## Versioning

`version` is `1`. Readers reject unknown versions. Adding new dtypes (e.g. Q6G)
or new architecture keys is backwards compatible: unknown dtypes fail on load,
new config keys are ignored by older readers but the arch check is strict.
