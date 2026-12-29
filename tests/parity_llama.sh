#!/usr/bin/env bash
# Compare armlfm-cli greedy output against llama.cpp's llama-cli on the same GGUF/AF3.
# Usage: tests/parity_llama.sh <armlfm-cli> <af3-model> <gguf-model> <llama-cli>
set -euo pipefail
CLI="${1:?armlfm-cli}"
AF3="${2:?af3 model}"
GGUF="${3:?gguf model}"
LLAMA="${4:?llama-cli}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
N="${N:-40}"

for fx in prompt_short medium_prompt long_prompt; do
  f="$ROOT/tests/fixtures/$fx.txt"
  [ -f "$f" ] || continue
  ours=$("$CLI" -m "$AF3" -f "$f" -n "$N" -t 4 --temp 0 --repeat-penalty 1.0 --no-warmup 2>/dev/null | tr -d '\r')
  theirs=$("$LLAMA" -m "$GGUF" -f "$f" -n "$N" --temp 0 --repeat-penalty 1.0 -st --no-display-prompt \
           --log-disable --no-warmup 2>/dev/null | tr -d '\r')
  # extract generated text from llama output (strip banner and timing lines)
  theirs_py=$(python3 - "$theirs" <<'PY'
import sys,re
t=sys.argv[1]
# drop everything up to the last banner/first user text is hard; instead rely on llama-cli --no-display-prompt
# the generated text is between the last "build" / banner block and the "[ Prompt:" timing line
m=re.search(r'\[ Prompt:', t)
body = t[:m.start()] if m else t
# remove common.log lines and banner (lines starting with common.log or box drawing)
lines=[l for l in body.split('\n') if not l.startswith('common.') and not l.startswith('llama_')]
txt='\n'.join(lines)
# banner is the first block; drop up to the last line that contains box drawing or 'build'
idx=txt.find('build      :')
if idx>=0:
    nl=txt.find('\n', idx)
    # skip following non-empty model info lines until an empty line
    rest=txt[nl+1:]
    parts=rest.split('\n\n')
    txt=parts[-1] if len(parts)>1 else rest
print(txt.strip())
PY
)
  # compare the common prefix (armlfm may cut at different whitespace if n differs)
  if [ "${ours:0:40}" == "${theirs_py:0:40}" ]; then
    echo "PASS $fx: greedy prefix matches llama.cpp (${#ours} chars)"
  else
    echo "FAIL $fx"
    echo "  ours  : ${ours:0:120}"
    echo "  llama : ${theirs_py:0:120}"
    exit 1
  fi
done
