# armlfm3.cpp

A from-scratch, dependency-free **LFM3 inference engine in C++17**, optimized for
older 64-bit ARM devices such as the **Rockchip RK3399** (2× Cortex-A72 +
4× Cortex-A53, ARMv8.0-A, NEON without dot-product or FP16 arithmetic).

It ships two user-facing binaries, similar to llama.cpp's ecosystem:

| Binary | Purpose |
|---|---|
| `armlfm-cli` | prompt / chat / interactive CLI with llama-cli style flags and benchmark mode |
| `armlfm-server` | OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`, SSE streaming) |
| `armlfm-convert` | GGUF (QAD-Q4_0) → **AF3** custom weight format converter |

No external libraries are required: only libc, libm and pthreads. The AArch64
build is a single statically linked executable (~1–2 MB stripped) that runs on
minimal systems such as OpenWrt.

---

## 1. Model: LFM3-1.7B

Target: [`LiquidAI/LFM3-1.7B-GGUF`](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)
(`LFM3-1.7B-QAD-Q4_0.gguf`, quantization-aware distilled 4-bit checkpoint).

| Property | Value |
|---|---|
| Layers | 24: **13 gated short-conv** + **5 sliding-window attention** + **6 global attention** |
| Embedding | 2048, FFN 7680 (SwiGLU), vocab 128 000, tied embeddings |
| Attention | 16 query heads / 4 KV heads, head_dim 128, per-head Q/K RMSNorm, NEOX RoPE, per-head sigmoid output gate |
| RoPE | global layers θ=1 000 000 with `rope_freqs` mask; SWA layers θ=10 000 |
| SWA window | 256 tokens |
| Short conv | depthwise causal conv, kernel 7, `y = C * conv(B * x)` (no activation) |
| Norms | RMSNorm ε=1e-5, pre-norm + post-attention/post-FFW norms |
| Chat template | ChatML (`<|im_start|>role ... <|im_end|>`), thinking enabled by default (`<think>…</think>`) |

Layer pattern: layers 0,1,3,5,…,23 are short-conv; 4,8,12,16,20 are SWA attention;
2,6,10,14,18,22 are global attention.

The engine is arch-config driven (`src/model.cpp` reads everything from the AF3
config JSON), so newer LFM3 variants with different layer mixes can be supported
by extending the architecture descriptor.

---

## 2. AF3 weight format

GGUF is not laid out for NEON: `Q4_0` blocks interleave a fp16 scale with 16
bytes of nibbles (18-byte stride, misaligned) and nibble encoding requires offset
arithmetic. **AF3** (`*.af3`, see [FORMAT.md](FORMAT.md)) fixes this:

- **Q4G**: group-32 symmetric int4 in *two's complement* nibbles, per-row fp16
  scales in a separate 16-byte-aligned section → sign-extension is 2 shift
  instructions; 4.5 bits/weight.
- **`Q4_0 → Q4G` is bit-exact** (same scale, nibbles XOR 0x8): the QAD-Q4_0
  accuracy is preserved exactly.
- **Q8G** (8.5 bpw) for `token_embd` / tied `lm_head`, re-quantized from Q6_K by
  the converter (rel. RMS error < 0.4%).
- Self-contained: config JSON + binary tokenizer + aligned tensor index; whole
  file is mmap'd, nothing is processed at load time.
- `Q4_0` linear layers stay at **4.5 bpw**; the converted model is 1053 MiB
  (GGUF source 993 MiB, the difference is Q6_K→Q8G embeddings).

---

## 3. Building

### Host (x86_64 Linux/WSL, scalar kernels — for development/validation)

```bash
make native -j4          # build/native/bin/{armlfm-convert,armlfm-cli,armlfm-server,armlfm-test}
make test                # unit tests (codecs, pre-tokenizer, kernels)
```

### AArch64 cross-compile (static, RK3399)

Toolchain: `sudo apt install g++-aarch64-linux-gnu` (Ubuntu/Debian).

```bash
make aarch64 -j4         # build/aarch64/bin/{armlfm-convert,armlfm-cli,armlfm-server,armlfm-test}
```

The build uses `-march=armv8-a+simd -mtune=cortex-a72 -static` — no dot-product
or fp16 instructions, so it runs on RK3399 (and any ARMv8-A aarch64 core).
Binaries are stripped and self-contained.

### Running aarch64 builds on an x86 host (qemu)

```bash
sudo apt install qemu-user-static
make test-qemu           # run NEON kernel tests under qemu-aarch64-static
qemu-aarch64-static build/aarch64/bin/armlfm-cli -m lfm3-q4.af3 -p "Hello"
```

---

## 4. Converting the model

```bash
armlfm-convert -i LFM3-1.7B-QAD-Q4_0.gguf -o lfm3-q4.af3
```

Output on the reference checkpoint:

```
AF3 conversion summary
  source gguf   : 993.13 MiB (4.819 bpw over 1728801600 params)
  af3 weights   : 1053.67 MiB (5.113 bpw)
    f32  :     387904 params      1.48 MiB  (32.000 bpw)
    q4g  : 1466269696 params    786.57 MiB  (4.500 bpw)
    q8g  :  262144000 params    265.62 MiB  (8.500 bpw)
```

Useful flags: `--linear-type q4g|q8g|f32`, `--embd-type q8g|q4g|f32`,
`--head-type ...`, `--all-type ...`, `--list`, `--dry-run`, `-q/-v`.

You can convert on the device itself with the aarch64 `armlfm-convert`, or on a
PC and copy the `.af3` file.

---

## 5. `armlfm-cli`

```bash
# chat (ChatML template, thinking on)
armlfm-cli -m lfm3-q4.af3 -p "Explain how a heat pump works."

# raw completion, greedy, capped at 64 tokens
armlfm-cli -m lfm3-q4.af3 --raw -p "The capital of France is" -n 64 --temp 0

# multi-turn interactive chat
armlfm-cli -m lfm3-q4.af3 -i

# benchmark: prefill prompt + generate N tokens, report tok/s
armlfm-cli -m lfm3-q4.af3 -p "Hello" --bench 32 -c 512 -t 4

# inspect tokens / dump prompt logits
armlfm-cli -m lfm3-q4.af3 -p "Hello" --tokenize
armlfm-cli -m lfm3-q4.af3 -p "Hello" --dump-logits logits.bin --top-logits 5
```

Options (see `--help`):

```
-m, --model PATH         AF3 model
-c, --ctx-size N         context size (default 2048)
-t, --threads N          worker threads (default: all cores up to 6)
-b, --batch-size N       prompt chunk size (default 64, max 64)
-p, --prompt TEXT        prompt / user message
-f, --file PATH          read prompt from file
-s, --system TEXT        system prompt
-n, --n-predict N        tokens to predict (-1 = until EOS/context)
--raw                    skip the chat template
--enable-thinking / --no-thinking
-i, --interactive        conversation mode
--temp T                 temperature (default 0.1, 0 = greedy)
--top-k N                top-k (default 50)
--top-p P                top-p (default 1.0)
--min-p P                min-p (default 0.0)
--repeat-penalty P       repetition penalty (default 1.1)
--repeat-last-n N        penalty window (default 64)
--frequency-penalty P / --presence-penalty P
--seed N                 RNG seed (default 42)
--ignore-eos, --no-warmup, --bench N, --tokenize, --dump-logits, --top-logits
```

Sampling pipeline: repetition/frequency/presence penalties on the last
`repeat-last-n` tokens → temperature → top-k → top-p → min-p → RNG sample.
`--temp 0` is greedy (penalties still applied).

---

## 6. `armlfm-server`

```bash
armlfm-server -m lfm3-q4.af3 --host 0.0.0.0 --port 8080 -c 4096 -t 4
```

Endpoints:

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | `{"status":"ok"}` |
| GET | `/props` | model/runtime info + default sampling settings |
| GET | `/v1/models` | OpenAI model list |
| POST | `/v1/chat/completions` | ChatML template, streaming + non-streaming, `reasoning_content` extraction |
| POST | `/v1/completions` | raw text completion, streaming + non-streaming |
| POST | `/tokenize` | `{"content": "..."}` → token ids |

Request fields (OpenAI compatible plus extras): `messages`, `prompt`, `model`,
`max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`,
`repeat_penalty`, `repeat_last_n`, `frequency_penalty`, `presence_penalty`,
`seed`, `stop` (string or array), `stream`, `stream_options.include_usage`,
`tools` (function schemas injected into `<tools>` in the system prompt),
`enable_thinking` / `chat_template_kwargs.enable_thinking`.

Thinking traces: when thinking is enabled the model streams reasoning before
`</think>`; the server returns it as `reasoning_content` (stream deltas and
final message) and the answer as `content`, matching llama-server behaviour.

Example:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 2+2? Answer briefly."}],
       "temperature":0, "max_tokens":200}'

curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi"}], "stream":true}'
```

Server flags: `-m/--model`, `--host`, `--port`, `--api-key` (Bearer auth), `-c`,
`-t`, `-s/--system` (default system prompt), `--enable-thinking/--no-thinking`,
`-n/--n-predict`, and default sampling flags (`--temp --top-k --top-p --min-p
--repeat-penalty --repeat-last-n --seed`). Requests run one at a time (single KV
cache) guarded by a mutex; concurrent HTTP connections queue automatically.

---

## 7. Performance notes for RK3399

RK3399: 2× Cortex-A72 @1.8 GHz (big) + 4× Cortex-A53 @1.4 GHz (little), dual
channel LPDDR3 (~7–9 GB/s effective). Decode is memory-bandwidth bound; prompt
processing is int8 SIMD bound.

Kernel design (`src/kernels_neon.cpp`):

- Q4G/Q8G GEMV: 4 output rows per pass (activations reused), 4 blocks prefetch,
  int8 dot via `vmull_s8` + `vpadalq_s16` + `vaddvq_s32`, fp16 scales converted
  with `FCVTL` in chunks and multiplied into activation scales once.
- Batched GEMM for prefill: weights decoded once per block and reused across up
  to 8 token activations; rows split across worker threads.
- Vectorized `rmsnorm`, `silu*up` (fast polynomial `vexp`), `softmax`, NEOX
  RoPE, depthwise short-conv, attention dot/axpy.
- KV cache: global layers linear `[ctx][4*128]`, SWA layers ring buffer of
  `256 + 64` slots (prevents chunked-prefill clobbering), fp32.
  Memory: ~12 KB per context token (50 MB at ctx 4096) plus 640 KB conv state.

Tuning tips:

- `-t 4` is usually the sweet spot (2 big + 2 little); try `-t 2` if you pin to
  the A72 cluster (e.g. `taskset -c 4,5`) — big cores matter most for prefill.
- `-c 2048` keeps KV memory ~25 MB; raise only if needed.
- `--batch-size`: prompt chunk size (≤64). Larger chunk = fewer weight re-reads
  during prefill; 64 is the compiled-in maximum.
- Use `--embd-type q4g` when converting to shrink the model by ~120 MB and speed
  up `lm_head` (tied embeddings) at some quality cost; `q8g` is the default.
- Expected (order of magnitude on a stock RK3399, 4 threads, Q4G model):
  decode ~ 1.5–4 tok/s, prefill ~ 8–20 tok/s (A72 cluster). Use the built-in
  `--bench` flag on the device to measure.

---

## 8. Validation

Performed on the reference checkpoint (`LFM3-1.7B-QAD-Q4_0.gguf`):

1. **Unit tests** (`make test`, `make test-qemu`): fp16, Q4G/Q8G codecs,
   Q4_0→Q4G bit-exactness, pre-tokenizer pieces, scalar-vs-NEON kernels
   (15 901 checks on aarch64 under qemu).
2. **Tokenizer parity**: tokenization matches `llama-tokenize` exactly on chat
   templates with special tokens, punctuation, numbers and multi-byte text.
3. **Float32 reference**: `tools/ref_forward.py` runs an independent NumPy
   float32 forward pass over the original GGUF weights and compares final
   logits — identical top-5 tokens, cosine similarity 0.99986, RMS logit
   difference 0.067 (logits ~24), which is the expected int8 activation
   quantization noise of the Q4G×Q8 kernels.
4. **llama.cpp parity** (`tests/parity_llama.py`): greedy chat generation on
   short/medium/long (404-token, exercises SWA window + chunked prefill)
   prompts. Long prompt: exact match for 48 tokens. Short prompts differ only
   at near-tie logits (margins 0.02–0.14).
5. **aarch64 NEON under qemu**: 32-token greedy output is byte-identical to the
   x86 scalar build; server endpoints smoke-tested under qemu.

Re-run parity:

```bash
python tests/parity_llama.py --gguf <model.gguf> --llama <path/to/llama-cli>
python tools/ref_forward.py --gguf <model.gguf> --ids-file ids.txt --out ref.bin
```

---

## 9. Repository layout

```
Makefile                     native / aarch64 static builds, tests, qemu
FORMAT.md                    AF3 on-disk format specification
src/
  common.h/.cpp              types, fp16 conversion, logging
  json.h/.cpp                minimal JSON parser/writer (converter + server)
  gguf.h/.cpp                read-only GGUF v2/v3 parser
  quant.h/.cpp               GGUF dequantizers + AF3 Q4G/Q8G codecs
  format.h/.cpp              AF3 reader (mmap) / writer
  tokenizer.h/.cpp           byte-level BPE + llama3/lfm2 pre-tokenizer + ChatML
  unicode_tables.h           generated Unicode L/N/space tables
  kernels.h/.cpp             kernel API + dispatch
  kernels_scalar.cpp         portable reference kernels
  kernels_neon.cpp           AArch64 NEON kernels
  threadpool.h/.cpp          pthread worker pool
  model.h/.cpp               LFM3 model: weights, KV/conv state, forward pass
  sampler.h/.cpp             sampling + RNG
tools/
  armlfm-convert.cpp         GGUF → AF3
  armlfm-cli.cpp             CLI
  armlfm-server.cpp          OpenAI-compatible server
  http.h/.cpp                minimal HTTP/1.1 + chunked SSE
  gen_unicode_tables.py      regenerates src/unicode_tables.h
  ref_forward.py             independent NumPy float32 reference
  dump_gguf.py               GGUF inspection helper
tests/
  test_main.cpp              unit tests + model validation harness
  parity_llama.py            llama.cpp greedy parity checker
  fixtures/                  parity prompts
docs/lfm3-chat_template.jinja  original LFM3 chat template (reference)
```

## 10. Limitations

- CPU-only, single sequence / single KV cache; requests are serialized.
- No mmap locking beyond `MADV_SEQUENTIAL` prefetch hints; weights are read-only.
- No grammar/schema constrained decoding; tool calls are returned as the model's
  XML text inside `content`.
- AF3 supports F32, Q4G and Q8G tensor types (F16 is reserved).

## License

MIT (source code). The LFM3 model weights are governed by the LFM Open License
v1.0 from Liquid AI.
