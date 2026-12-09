#!/usr/bin/env bash
# Serve Qwen4-35B-A3B-FP8 with TensorFold's native CUDA engine on one DGX Spark.
# Runs scripts/prepare.sh when needed, waits for the OpenAI API on port 8888, then sends a chat request.
#
# Usage: ./start.sh [restart] [extra tensorfold-native serve args]
#   ./start.sh                         # Nosia v4: DFlash2 Marlin, four 524,288-token windows, FP8 KV, port 8888
#   PARALLEL=auto ./start.sh           # let TensorFold admit up to eight streams that fit
#   ./start.sh restart                 # stop, then start again; the new arguments are checked before stopping
#   QWEN4_PROFILE=nvfp4-1m ./start.sh restart  # NVFP4 target with MTP instead of the DFlash2 drafter
#   NOSIA_V4_IMAGE= ./start.sh restart  # v3: four lanes on the base DFlash2 image
#   QWEN4_PROFILE=dflash2-1m PARALLEL=2 CONTEXT=1048576 ./start.sh restart  # two full windows, base DFlash2
#   QWEN4_PROFILE=fast-1m PARALLEL=2 CONTEXT=1048576 ./start.sh restart     # original block-FP8 MTP profile
#   QWEN4_PROFILE=fp8-mtp-c8 ./start.sh restart # eight 147,456-token windows, official weight precision and BF16 KV
#   ./start.sh restart --parallel 2 --context 131072
#   CONTEXT=131072 ./start.sh restart  # a shorter window leaves more of the KV pool to the other streams
#   DRAFTS=0 ./start.sh restart        # disable speculative decoding (--no-drafts)
#   DRY_RUN=1 ./start.sh               # print the docker command and exit
# Extra arguments go to tensorfold-native serve after the defaults, so they win.
# Settings, from the environment or ./.env (scripts/config.sh):
#   serving  CONTEXT, PARALLEL, MAX_TOKENS, THINKING, DRAFTS, TEMPERATURE, TOP_P, TOP_K, SERVED_NAME, HOST, PORT
#   files    MODEL_DIR (local official Qwen4 checkpoint), DFLASH2_DIR (RadixArk drafter for DFlash2), KERNEL_CACHE, STATE_DIR
#   vision   VISION (0|1), VISION_URLS (0|1, public https media), PDF (0|1, PDF document parts through the engine's PDFium),
#            VIDEO (0|1, video parts; puts the image's libtfvideo.so, FFmpeg 9.0.2, on the loader's path)
#   image    IMAGE, TF_REPO, TF_REF, ZIG_VERSION, BASE_IMAGE, GHCR_IMAGE, CONTAINER_NAME
#            NOSIA_V4_IMAGE defaults to the measured local image ID on a plain launch; an explicit IMAGE wins.
#   setup    PREPARE (auto | 1 | 0), PULL, FOREGROUND=1, WAIT_TIMEOUT, DRY_RUN=1, MEM_NEED_GIB, MEM_CHECK=0
#   engine   every TENSORFOLD_* and TF_FLASHNEXT_* variable goes into the container
#            (TENSORFOLD_API_KEY by name only). KV_DTYPE is fp8 or bf16. VISION=1 passes --vision (image and video).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh --serve

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-1800}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help) usage; exit 0 ;;
esac
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage; exit 0 ;;
    --no-drafts) export DRAFTS=0; DRAFT_KIND=off ;;
  esac
done

valid_context() { [[ "$1" =~ ^[1-9][0-9]{0,6}$ ]] && (( $1 <= CONTEXT_LIMIT )); }
valid_context "$CONTEXT" || die "CONTEXT must be 1 to $CONTEXT_LIMIT for $MODEL_ID, not $CONTEXT"
valid_parallel() { [[ "$1" =~ ^([1-9]|1[0-6])$ || "${1,,}" == auto ]]; }
valid_parallel "$PARALLEL" || die "PARALLEL is 1 to 16 or auto, not $PARALLEL"
[[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_TOKENS is a token count, not $MAX_TOKENS"
for v in THINKING DRAFTS VISION VISION_URLS PDF VIDEO; do [[ "${!v}" =~ ^[01]$ ]] || die "$v is 0 or 1, not ${!v}"; done
[[ "$PDF" != 1 || "$VISION" == 1 ]] || die "PDF=1 renders pages through the vision path: start it with VISION=1 (the default)"
[[ "$VIDEO" != 1 || "$VISION" == 1 ]] || die "VIDEO=1 decodes through the vision path: start it with VISION=1 (the default)"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

SERVE_ARGS=(--context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS"
            --temperature "$TEMPERATURE" --top-p "$TOP_P" --top-k "$TOP_K")
if [[ "$THINKING" == 1 ]]; then SERVE_ARGS+=(--thinking); else SERVE_ARGS+=(--no-thinking); fi
[[ "$DRAFTS" == 1 ]] || SERVE_ARGS+=(--no-drafts)
[[ "$DRAFT_KIND" != DFlash2 ]] || SERVE_ARGS+=(--drafter /drafter)
[[ "$KV_DTYPE" =~ ^(bf16|fp8)$ ]] || die "KV_DTYPE is bf16 or fp8, not $KV_DTYPE"
SERVE_ARGS+=(--kv-cache "$KV_DTYPE")
[[ "$MAX_VIDEOS" =~ ^[0-9]+$ ]] || die "MAX_VIDEOS is a count, not $MAX_VIDEOS"
[[ "$TENSORFOLD_VIDEO_TOKENS" =~ ^[0-9]+$ ]] || die "TENSORFOLD_VIDEO_TOKENS is a token count, not $TENSORFOLD_VIDEO_TOKENS"
if [[ "$VISION" == 1 ]]; then
  SERVE_ARGS+=(--vision --vision-max-images "$TENSORFOLD_MAX_IMAGES" --vision-max-videos "$MAX_VIDEOS"
               --vision-image-tokens "$TENSORFOLD_IMAGE_TOKENS")
  [[ "$VISION_URLS" == 1 ]] && SERVE_ARGS+=(--vision-urls)
  [[ "$PDF" == 1 ]] && SERVE_ARGS+=(--vision-pdf)
  # the engine's own ceiling for --vision-video-tokens is 64 to 262,144 rows; better to say so here than at serve time
  (( TENSORFOLD_VIDEO_TOKENS >= 64 && TENSORFOLD_VIDEO_TOKENS <= 262144 )) || die "TENSORFOLD_VIDEO_TOKENS is 64 to 262144 (the engine's range for --vision-video-tokens), not $TENSORFOLD_VIDEO_TOKENS"
  [[ "$VIDEO" == 1 ]] && SERVE_ARGS+=(--vision-video-tokens "$TENSORFOLD_VIDEO_TOKENS")
fi
USER_ARGS=("$@")
arg_value() {
  local flag=$1 value=${2:-} i
  local -a all=("${SERVE_ARGS[@]}" "${USER_ARGS[@]}")
  for (( i = 0; i < ${#all[@]}; i++ )); do
    case "${all[i]}" in
      "$flag") value="${all[i + 1]:-}" ;;
      "$flag="*) value="${all[i]#*=}" ;;
    esac
  done
  echo "$value"
}
effective_context=$(arg_value --context)
valid_context "$effective_context" || die "--context must be 1 to $CONTEXT_LIMIT for $MODEL_ID, not $effective_context"
effective_parallel=$(arg_value --parallel)
valid_parallel "$effective_parallel" || die "--parallel must be 1 to 16 or auto"
KV_DTYPE=$(arg_value --kv-cache)
[[ "$KV_DTYPE" =~ ^(bf16|fp8)$ ]] || die "--kv-cache must be bf16 or fp8"
# Default to FP4 only on the measured four-lane setup and when no prompt precision was requested.
if [[ "$QWEN4_PROFILE" == dflash2-1m && "$effective_parallel" == 4 && "$effective_context" == 524288 &&
      "$KV_DTYPE" == fp8 && -z "$(arg_value --prompt-precision)" ]]; then
  export TF_FLASHNEXT_PROMPT_FP4_TC="${TF_FLASHNEXT_PROMPT_FP4_TC:-2}"
  if [[ -n "$nosia_v4_image" && "$DRAFT_KIND" == DFlash2 && "$TF_FLASHNEXT_PROMPT_FP4_TC" == 2 &&
        "${TF_FLASHNEXT_DFLASH_MARLIN:-1}" == 1 ]]; then
    [[ "$nosia_v4_image" =~ ^sha256:[0-9a-f]{64}$ ]] || die "NOSIA_V4_IMAGE must be a local image ID (sha256:...)"
    [[ "${TF_FLASHNEXT_PREFILL_NVFP4_LT:-0}" == 0 ]] || die "Nosia v4 uses the baseline target prefill"
    IMAGE="$nosia_v4_image"
    PREPARE=0  # Run the measured binary; prepare.sh builds the base recipe.
    KERNEL_CACHE="$KERNEL_CACHE/nosia-v4"
    export TF_FLASHNEXT_DFLASH_MARLIN=1
    SERVE_ARGS+=(--prompt-cache-gib 17.4)
  fi
fi
case "$QWEN4_PROFILE:${TF_FLASHNEXT_PROMPT_FP4_TC:-0}" in
  dflash2-1m:1|nvfp4-1m:1) QUANT_LABEL+=", FP4 activations on routed gate/up" ;;
  dflash2-1m:2|nvfp4-1m:2) QUANT_LABEL+=", FP4 activations on routed gate/up and down" ;;
esac
PORT=$(arg_value --port "$PORT")
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 65535 )) || die "port must be 1 to 65535, not $PORT"
API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
[[ "$API_HOST" == *:* ]] && API_HOST="[$API_HOST]"
URL="http://$API_HOST:$PORT"

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
served_name() {
  curl -s --max-time 5 "$URL/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
streams_label="$effective_parallel at once"
[[ "${effective_parallel,,}" != auto ]] || streams_label="up to 8 streams (auto)"
printf '\n%s  Nosia AI · TensorFold on DGX Spark%s\n' "$M" "$R"
printf '%s  %s · %s · %s-token window · %s KV · vision %s · drafts %s · port %s%s\n\n' "$D" "$MODEL_ID" \
  "$streams_label" "$effective_context" "$KV_DTYPE" \
  "$( [[ "$VISION" == 1 ]] && echo on || echo off)" \
  "$DRAFT_KIND" "$PORT" "$R"
STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another ./start.sh is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing the docker command; nothing is stopped or started"

if (( ! DRY )) && [[ "$MODE" == start ]] && running; then
  live_model=$(served_name) || die "$CONTAINER_NAME is running but no model answers at $URL/v1/models. Check docker logs $CONTAINER_NAME; use ./start.sh restart to apply a changed port."
  log "$CONTAINER_NAME is already running (model: $live_model, port $PORT): nothing to do."
  log "Use ./start.sh restart to restart it, or ./stop.sh to stop it."
  exit 0
fi

step 1 "Setup: image and checkpoint"
prepared_now=0
if [[ ! -s "$MODEL_DIR/config.json" && $DRY -eq 0 ]]; then
  die "missing or empty $MODEL_DIR/config.json; check MODEL_DIR or finish the download; no server was stopped"
fi
source ./scripts/qwen4-model.sh "$DRY"
if [[ "${PREPARE:-auto}" == 1 || ( "${PREPARE:-auto}" != 0 && "$(prepared_state 2>/dev/null)" != "$(cat "$PREPARED_MARKER" 2>/dev/null)" ) ]]; then
  if (( DRY )); then log "DRY_RUN: scripts/prepare.sh would run now"
  else
    log "Not ready yet: running scripts/prepare.sh"
    QWEN4_PROFILE="$QWEN4_PROFILE" ./scripts/prepare.sh
    prepared_now=1
  fi
else
  log "Using local $IMAGE (patches $(image_hash)) for $MODEL_ID"
fi
why="scripts/prepare.sh did not"; [[ "${PREPARE:-auto}" == 0 ]] && why="PREPARE=0 skipped scripts/prepare.sh, which would"
(( DRY )) && why="DRY_RUN: scripts/prepare.sh would"
missing() { if (( DRY )); then warn "$1"; else die "$1"; fi; }
have_image=1
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  have_image=0
  if [[ "$IMAGE" == "$nosia_v4_image" ]]; then
    load_hint="'docker image load -i nosia-v4.tar'"
    if [[ "$IMAGE" == "$NOSIA_V4_QUALIFIED_ID" ]]; then
      load_hint="'docker pull ghcr.io/nosia-ai/qwen4-tensorfold:v4' or $load_hint"
    fi
    missing "Nosia v4 image $IMAGE is not loaded. Run $load_hint (see README.md)."
  else
    missing "image $IMAGE missing: $why build it"
  fi
fi
if (( have_image )); then
  kernels=$(docker image inspect -f '{{index .Config.Labels "tf.kernels"}}' "$IMAGE" 2>/dev/null || true)
  [[ "$kernels" == embedded ]] || missing "$IMAGE is not an image of this recipe (tf.kernels=${kernels:-?}): scripts/prepare.sh --rebuild"
  geometry=$(docker image inspect -f '{{with index .Config.Labels "tf.geometry"}}{{.}}{{end}}' "$IMAGE")
  [[ "$geometry" == "$GEOMETRY" ]] || missing "$IMAGE was not built for the $GEOMETRY geometry"
  image_profile=$(docker image inspect -f '{{with index .Config.Labels "tf.qwen4.profile"}}{{.}}{{end}}' "$IMAGE")
  # Reference images built before the optional NVFP4 profile have no profile label.
  [[ "${image_profile:-fast-1m}" == "$QWEN4_PROFILE" ]] ||
    missing "$IMAGE: image profile ${image_profile:-fast-1m} does not match QWEN4_PROFILE=$QWEN4_PROFILE"
fi
KCACHE=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
[[ "$KCACHE" =~ ^[0-9a-f]{12}$ ]] || KCACHE=$(image_hash)
if (( ! have_image )); then   # dry-run before the image has been built
  python3 -I scripts/check_qwen4.py "$MODEL_DIR" || missing "check MODEL_DIR or finish the download"
elif (( ! prepared_now )); then
  # Even a prepared directory can change. Check inside the mount before stopping a server.
  qwen4_check_mounted || missing "checkpoint verification failed in the read-only mount for $MODEL_DIR"
fi

step 2 "Checks: arguments, previous server, port, memory"
if (( have_image )); then
  code=0
  docker run --rm --network none --entrypoint /opt/tensorfold/native/bin/tensorfold-native "$IMAGE" \
    serve /nonexistent/argument-check --name "$SERVED_NAME" --host "$HOST" --port "$PORT" "${SERVE_ARGS[@]}" "${USER_ARGS[@]}" \
    >/dev/null 2>"$STATE_DIR/args.err" || code=$?
  if (( code == 2 )) || ! grep -q 'neither a directory' "$STATE_DIR/args.err"; then
    if (( DRY )); then warn "DRY_RUN: tensorfold-native rejects these arguments: $(grep -v '^usage:' "$STATE_DIR/args.err" | tail -1)"
    else cat "$STATE_DIR/args.err" >&2; die "tensorfold-native serve rejects these arguments; nothing was changed"; fi
  fi
fi
if (( DRY )); then
  running && log "DRY_RUN: $CONTAINER_NAME is running; a real start would stop it first"
elif [[ "$MODE" == restart ]] && running; then
  ./stop.sh
elif [[ "$MODE" == start ]] && running; then
  log "A server was left running: stopping it, then starting"
  ./stop.sh
fi
if (( ! DRY )) && docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "Removing the previous container $CONTAINER_NAME"
  mkdir -p "$LOG_DIR"
  docker logs "$CONTAINER_NAME" > "$LOG_DIR/$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi
if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
  (( DRY )) && log "DRY_RUN: port $PORT is in use" ||
    die "port $PORT is already in use: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)"
fi
need_gib=${MEM_NEED_GIB:-$(mem_need_gib "$effective_context" "$effective_parallel")}
avail_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)   # not free(1): its row labels are translated
if (( avail_gb >= need_gib )); then
  log "Arguments OK, port $PORT free, ${avail_gb} GiB memory available (this window needs ~$need_gib at start)"
else
  msg="only ${avail_gb} GiB memory available; a $effective_context-token window needs ~$need_gib (MemAvailable)"
  if [[ -z "$MEM_NEED_GIB" && "${effective_parallel,,}" != auto && "$effective_parallel" != 1 ]]; then
    msg+="; one stream needs ~$(mem_need_gib "$effective_context" 1) GiB"
  fi
  if (( DRY )) || [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg (MEM_CHECK=0 starts anyway)"; fi
fi
full=$(kv_gib "$effective_context")
if [[ "${effective_parallel,,}" != auto ]] && (( effective_parallel * full + WEIGHTS_GIB + TENSORFOLD_MEMORY_RESERVE_GIB > 121 )); then
  warn "$effective_parallel full windows are ~$((effective_parallel * full)) GiB of $KV_DTYPE cache beside ~$WEIGHTS_GIB GiB of weights, before the engine's $TENSORFOLD_MEMORY_RESERVE_GIB GiB reserve"
fi

ENV_ARGS=(-e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}")
while IFS='=' read -r name _; do
  [[ "$name" == TENSORFOLD_API_KEY ]] && continue
  ENV_ARGS+=(-e "$name=${!name}")
done < <(env | grep -E '^(TENSORFOLD|TF_FLASHNEXT)_[A-Z0-9_]+=' || true)
KEY_ARGS=(); [[ -z "${TENSORFOLD_API_KEY:-}" ]] || { export TENSORFOLD_API_KEY; KEY_ARGS=(-e TENSORFOLD_API_KEY); }

step 3 "Launch: container $CONTAINER_NAME"
# libtfvideo.so (FFmpeg, VIDEO=1) is built into the image but kept off every path the server probes for it, in libexec/tfvideo; VIDEO=1 is what puts that
# directory on the loader's path. The container's own shell composes the value so what the NVIDIA runtime injected (the CUDA stubs) stays in front of it.
CMD_PREFIX=()
[[ "$VIDEO" == 1 ]] && CMD_PREFIX=(sh -c 'export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/opt/tensorfold/libexec/tfvideo"; exec "$@"' tfvideo)
CMD_PREFIX+=(sh "${QWEN4_VIEW_ARGS[@]}")
log "tensorfold-native serve $MODEL_ARG --name $SERVED_NAME --host $HOST --port $PORT ${SERVE_ARGS[*]} ${USER_ARGS[*]}"
here_cmd=(docker run -d --name "$CONTAINER_NAME"
          --gpus all --ipc=host --network host
          --ulimit memlock=-1 --ulimit stack=67108864
          "${ENV_ARGS[@]}" "${KEY_ARGS[@]}"
          "${MODEL_MOUNTS[@]}"
          -v "$KERNEL_CACHE/$KCACHE":/cache
          "$IMAGE"
          "${CMD_PREFIX[@]}"
          tensorfold-native serve "$MODEL_ARG" --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
          "${SERVE_ARGS[@]}" "${USER_ARGS[@]}")
if (( DRY )); then
  printf '[dry-run]\n  %s\n' "$(printf '%q ' "${here_cmd[@]}" | sed 's/ $//')"
  exit 0
fi
"${here_cmd[@]}" >/dev/null

if [[ "${FOREGROUND:-0}" == 1 ]]; then
  trap './stop.sh; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  exit "$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)"
fi

step 4 "Loading: ~$WEIGHTS_GIB GiB for $MODEL_ID"
NOISE='^\s*$|^=+$|^== PyTorch ==|^NVIDIA Release|Copyright|All rights reserved|PyTorch Version|Various files include|NOTE: CUDA Forward|Using CUDA|cuda-compatibility|Container image|^\[tensorfold\] [^ ]+ "GET /(health|v1/models|models|metrics|stats|slots)[ ?]'
docker logs -f "$CONTAINER_NAME" > >(grep --line-buffered -v -E "$NOISE" | sed -u "s/^/  ${D}│${R} /") 2>&1 &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
loaded_gib() {
  local pids
  pids=$(docker top "$CONTAINER_NAME" -eo pid 2>/dev/null | tail -n +2 | paste -sd'|')
  [[ -n "$pids" ]] || { echo 0; return; }
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    awk -F', *' -v re="^($pids)$" '$1 ~ re { s += $2 } END { printf "%.1f", s / 1024 }'
}
fail() {
  kill $LOGS_PID 2>/dev/null || true
  sleep 0.5
  printf '\n%s── last server log lines ──%s\n' "$D" "$R"
  docker logs --tail 40 "$CONTAINER_NAME" 2>&1 | sed 's/^/  │ /'
  die "$1"
}
start=$SECONDS
next_beat=15
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  running || fail "the server exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s; it is still running: docker logs -f $CONTAINER_NAME"
  a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if (( a < MEM_FLOOR_GIB )); then
    docker stop -t 5 "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fail "only $a GiB memory left while loading (MEM_FLOOR_GIB $MEM_FLOOR_GIB): stopped"
  fi
  if (( SECONDS - start >= next_beat )); then
    printf '  %s⋯ %ss elapsed, %s GiB on the GPU (%s GiB free)%s\n' "$D" "$((SECONDS - start))" "$(loaded_gib)" "$a" "$R"
    next_beat=$((next_beat + 15))
  fi
  sleep 3
done
kill $LOGS_PID 2>/dev/null || true
sleep 0.3
LOADED_S=$((SECONDS - start))
log "Server answered after ${LOADED_S}s"

step 5 "Smoke test: one chat completion"
SERVED=$(served_name || echo "$SERVED_NAME")
body="{\"model\": \"$SERVED\", \"max_tokens\": 32, \"temperature\": 0, \"chat_template_kwargs\": {\"enable_thinking\": false}, \"messages\": [{\"role\": \"user\", \"content\": \"Reply with OK.\"}]}"
if smoke=$(curl -s --max-time 180 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); c = r["choices"][0]["message"].get("content") or ""; assert c.strip(); print(repr(c.strip()[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the server is still running"
fi
IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s is now LIVE! on port %s%s\n\n' "$G" "$SERVED" "$PORT" "$R"
cat <<EOF
    API      http://${IP:-<spark-address>}:$PORT/v1   (model: $SERVED)
    Loaded   in ${LOADED_S}s · ${avail_gb} GiB was free
    Model    $MODEL_DIR (local; $QUANT_LABEL)
    Window   $effective_context tokens · $streams_label · $KV_DTYPE KV · drafts $DRAFT_KIND
    Logs     docker logs -f $CONTAINER_NAME
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF
