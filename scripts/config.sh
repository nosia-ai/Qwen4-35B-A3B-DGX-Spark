# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `PULL=0 scripts/prepare.sh`
#   2. ./.env (KEY=value lines, read, never run)
#   3. the defaults below
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

# Accept existing Qwen4 configurations, but never silently substitute a different model.
[[ "${CHECKPOINT:-fp8}" == fp8 ]] || die "CHECKPOINT=$CHECKPOINT is unsupported; this recipe serves only Qwen/Qwen4-35B-A3B-FP8"
[[ "${ABLIT:-0}" == 0 ]] || die "ABLIT=$ABLIT is unsupported; this recipe serves the official Qwen4 weights"
# The launcher and publisher use the same local Docker config digest for the measured binary.
NOSIA_V4_QUALIFIED_ID=sha256:d8505b97e5e6c0829c14a6ac9746c80ce36ea76c7ca65c2a29553bbd8b6d529d
# The default launch is the measured Nosia v4 configuration. Explicit profiles keep
# their own geometry. The source-image tools still build fast-1m unless asked otherwise.
if [[ -z "${QWEN4_PROFILE:-}" && "${1:-}" != --source-image ]]; then
  QWEN4_PROFILE=dflash2-1m
  : "${PARALLEL:=4}" "${CONTEXT:=524288}"
  # An explicitly empty pin selects v3, including when it overrides .env.
  : "${NOSIA_V4_IMAGE=$NOSIA_V4_QUALIFIED_ID}"
fi
QWEN4_PROFILE="${QWEN4_PROFILE:-fast-1m}"
_id=Qwen/Qwen4-35B-A3B-FP8
_rev=4d35041fcd017a5608bd83bb65388757919d029c
: "${MODEL_ID:=$_id}" "${MODEL_REVISION:=$_rev}"
[[ "$MODEL_ID" == "$_id" && "$MODEL_REVISION" == "$_rev" ]] ||
  die "MODEL_ID and MODEL_REVISION must match $_id @ $_rev; set MODEL_DIR to its local directory"
unset _id _rev

# Local download: prefer the namespaced directory, then the flat layout.
if [[ -z "${MODEL_DIR:-}" ]]; then
  MODEL_DIR="$HOME/models/hf/$MODEL_ID"
  if [[ ! -d "$MODEL_DIR" && -d "$HOME/models/hf/${MODEL_ID##*/}" ]]; then
    MODEL_DIR="$HOME/models/hf/${MODEL_ID##*/}"
  fi
fi
MODEL_DIR=$(realpath -m -- "$MODEL_DIR")
GEOMETRY=qwen4-35b-a3b
_image=tensorfold-qwen4-a3b
_container=qwen4-35b-a3b-tf
DRAFT_KIND=MTP
WEIGHTS_GIB="${WEIGHTS_GIB:-41}"
case "$QWEN4_PROFILE" in
  fast-1m|fp8-dflash2-c8|fp8-mtp-c8)
    [[ "${TF_FLASHNEXT_NVFP4_ATTENTION:-0}" == 0 ]] || die "TF_FLASHNEXT_NVFP4_ATTENTION needs an NVFP4 target"
    [[ "${TF_FLASHNEXT_NVFP4_SMALL_OUT:-0}" == 0 ]] || die "TF_FLASHNEXT_NVFP4_SMALL_OUT needs an NVFP4 target"
    QUANT_LABEL="block-128 FP8 experts"
    if [[ "$QWEN4_PROFILE" != fast-1m ]]; then
      : "${CONTEXT:=147456}" "${PARALLEL:=8}" "${KV_DTYPE:=bf16}"
    fi
    if [[ "$QWEN4_PROFILE" == fp8-mtp-c8 ]]; then
      _image+=-fp8-mtp-c8
      export TF_FLASHNEXT_DENSE_MXFP8="${TF_FLASHNEXT_DENSE_MXFP8:-0}"
      export TF_FLASHNEXT_ATTN_LANES="${TF_FLASHNEXT_ATTN_LANES:-1}"
      # The original MTP proposal list was faster in the eight-request sweep.
      export TF_FLASHNEXT_DRAFT_RANKED="${TF_FLASHNEXT_DRAFT_RANKED:-0}"
      [[ "$TF_FLASHNEXT_DRAFT_RANKED" == 0 || "$TF_FLASHNEXT_DRAFT_RANKED" == 32768 ]] || die "TF_FLASHNEXT_DRAFT_RANKED is 0 or 32768"
    else
      [[ "${TF_FLASHNEXT_DRAFT_RANKED:-0}" == 0 ]] || die "TF_FLASHNEXT_DRAFT_RANKED needs an image with the MTP shortlist"
      if [[ "$QWEN4_PROFILE" == fp8-dflash2-c8 ]]; then
        _image+=-fp8-dflash2
        DRAFT_KIND=DFlash2
      fi
    fi
    ;;
  nvfp4-1m|dflash2-1m)
    _image+=-nvfp4
    if [[ "$QWEN4_PROFILE" == dflash2-1m ]]; then
      _image+=-dflash2
      DRAFT_KIND=DFlash2
      # Keep the raw prompt up to the final lookahead token on the first pass.
      export TF_FLASHNEXT_RAW_TAIL="${TF_FLASHNEXT_RAW_TAIL:-1}"
      [[ "$TF_FLASHNEXT_RAW_TAIL" =~ ^[01]$ ]] || die "TF_FLASHNEXT_RAW_TAIL is 0 or 1"
    fi
    QUANT_LABEL="main routed experts requantized to NVFP4"
    export TF_FLASHNEXT_NVFP4_ATTENTION="${TF_FLASHNEXT_NVFP4_ATTENTION:-both}"
    case "$TF_FLASHNEXT_NVFP4_ATTENTION" in
      0|input) _draft_rows=0; _small_out=0 ;;
      both) _draft_rows=32768; _small_out=1 ;;
      *) die "TF_FLASHNEXT_NVFP4_ATTENTION is 0, input or both" ;;
    esac
    # Only MTP proposals use the smaller vocabulary. The target still verifies over all 248,320 columns.
    export TF_FLASHNEXT_DRAFT_RANKED="${TF_FLASHNEXT_DRAFT_RANKED:-$_draft_rows}"
    export TF_FLASHNEXT_NVFP4_SMALL_OUT="${TF_FLASHNEXT_NVFP4_SMALL_OUT:-$_small_out}"
    unset _draft_rows _small_out
    [[ "$TF_FLASHNEXT_DRAFT_RANKED" == 0 || "$TF_FLASHNEXT_DRAFT_RANKED" == 32768 ]] || die "TF_FLASHNEXT_DRAFT_RANKED is 0 (legacy) or 32768"
    [[ "$TF_FLASHNEXT_NVFP4_SMALL_OUT" =~ ^[01]$ ]] || die "TF_FLASHNEXT_NVFP4_SMALL_OUT is 0 or 1"
    ;;
  *) die "unknown QWEN4_PROFILE=$QWEN4_PROFILE (expected fast-1m, nvfp4-1m, dflash2-1m, fp8-dflash2-c8 or fp8-mtp-c8)" ;;
esac
if [[ "$DRAFT_KIND" == DFlash2 ]]; then
  _hub="${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}"
  DFLASH2_DIR="${DFLASH2_DIR:-$_hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7}"
  unset _hub
fi
export TF_FLASHNEXT_DENSE_MXFP8="${TF_FLASHNEXT_DENSE_MXFP8:-1}"
case "$TF_FLASHNEXT_DENSE_MXFP8" in
  0) QUANT_LABEL+=", checkpoint BF16 projections" ;;
  1) QUANT_LABEL+=", MXFP8 projections, BF16 lm_head" ;;
  all) QUANT_LABEL+=", MXFP8 projections and lm_head" ;;
  *) die "TF_FLASHNEXT_DENSE_MXFP8 is 0, 1 or all" ;;
esac
case "${TF_FLASHNEXT_NVFP4_ATTENTION:-0}" in
  input) QUANT_LABEL+=" (main attention inputs NVFP4)" ;;
  both) QUANT_LABEL+=" (main attention inputs and outputs NVFP4)" ;;
esac

# The engine: TensorFold's Zig engine (tensorfold-native), built from TF_REPO at TF_REF (the v1.2.7 release) with patches/ and patches/qwen4/
# applied (git apply in the checkout's root), with Zig ZIG_VERSION. Only the Zig build goes into the image, plus the two
# image decoders the engine wants (libjpeg-turbo for JPEG, libwebp's decoder for WebP), built from pinned sources.
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-93a2e93ecebff8aa52b88e58c5dd222516e69c5f}"   # v1.2.7
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
LIBJPEG_TURBO_VERSION=3.1.4.1
LIBJPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
LIBWEBP_VERSION=1.6.0
LIBWEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
# libpdfium.so (PDF document parts, PDF=1) is the PDFium the pypdfium2 wheel ships, taken out of the pinned aarch64 wheel and checked against its SHA-256.
# The engine reads it through TENSORFOLD_LIBPDFIUM (zig/src/platform/optional_libraries.zig); it is in the image whether PDF is on or off, so one image serves both.
PYPDFIUM2_VERSION=5.14.0
PYPDFIUM2_WHEEL_URL="https://files.pythonhosted.org/packages/92/b4/0c31aa51887cd6cd032191dfe010a6d01ed43cf03204cfbd2184ebe4b715/pypdfium2-5.14.0-py3-none-manylinux_2_17_aarch64.manylinux2014_aarch64.whl"
PYPDFIUM2_AARCH64_SHA256=f1b696e6901e16f114a2ec6332e5e3f8f5033a901614ead28499ab18ca6024f5
# libtfvideo.so (video input, VIDEO=1) is TensorFold's own tf_video.c over a static FFmpeg: `zig build video -Dffmpeg=PREFIX` links it against the
# FFmpeg that TensorFold's tools/zig/build_ffmpeg.sh builds from the release its script pins (9.0.2, PyAV 19.0.1's), so the tarball here is the one that
# script checks its own download against. No release archive carries libtfvideo.so, so the image builds it; VIDEO=0 keeps it off the loader's path, where
# a server would otherwise find it and take video parts. Decoders only: --disable-network, --disable-programs, H.264, HEVC, VP8, VP9, MPEG-4, MP4/MOV and WebM.
FFMPEG_VERSION=9.0.2
FFMPEG_SHA256=8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e
# libtfgrammar.so (structured output, tool_choice "required" and named functions) comes prebuilt from TensorFold's own release archive, checked against its SHA-256;
# the archive ships it with xgrammar's Apache-2.0 notices. TF_RELEASE is the release that matches TF_REF.
TF_RELEASE_VERSION=1.2.7
TF_RELEASE_AARCH64_SHA256=250b7cd3d1aa2685cbf011f501c4f10bbff44c6ccd876dc63a7a4bbf337ed01b
TF_TAG="v1.2.7-${TF_REF:0:7}"
nosia_v4_image=
[[ -n "${IMAGE:-}" ]] || nosia_v4_image="${NOSIA_V4_IMAGE:-}"
IMAGE="${IMAGE:-${_image}:${TF_TAG}}"
_recipe_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RECIPE_PATCHES=("$_recipe_root"/patches/*.patch "$_recipe_root"/patches/qwen4/*.patch)
if [[ "$QWEN4_PROFILE" == nvfp4-1m || "$QWEN4_PROFILE" == dflash2-1m ]]; then
  RECIPE_PATCHES+=("$_recipe_root"/patches/qwen4-nvfp4/*.patch)
elif [[ "$QWEN4_PROFILE" == fp8-mtp-c8 ]]; then
  # Compact only the MTP proposal vocabulary. Do not select either target requantization patch.
  RECIPE_PATCHES+=("$_recipe_root"/patches/qwen4-nvfp4/0019-*.patch)
fi
if [[ "$DRAFT_KIND" == DFlash2 || "$QWEN4_PROFILE" == fp8-mtp-c8 ]]; then
  RECIPE_PATCHES+=("$_recipe_root"/patches/qwen4-dflash2/0021-qwen4-dflash2.patch)
fi
if [[ "$QWEN4_PROFILE" == fp8-*-c8 ]]; then
  RECIPE_PATCHES+=("$_recipe_root"/patches/qwen4-c8/*.patch)
elif [[ "$QWEN4_PROFILE" == dflash2-1m ]]; then
  # Prompt logprobs come from the target's full vocabulary, independent of the DFlash2 proposals.
  RECIPE_PATCHES+=("$_recipe_root"/patches/qwen4-c8/0022-flashnext-prompt-logprobs.patch)
  RECIPE_PATCHES+=("$_recipe_root"/patches/qwen4-dflash2/0023-qwen4-raw-prompt-replay.patch)
fi
image_hash() {
  ( cd "$_recipe_root" || exit 1
    cat "${RECIPE_PATCHES[@]}"
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$GEOMETRY $TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE jpeg-$LIBJPEG_TURBO_VERSION-$LIBJPEG_TURBO_SHA256 webp-$LIBWEBP_VERSION-$LIBWEBP_SHA256 pdfium-$PYPDFIUM2_VERSION-$PYPDFIUM2_AARCH64_SHA256 ffmpeg-$FFMPEG_VERSION-$FFMPEG_SHA256 grammar-$TF_RELEASE_VERSION-$TF_RELEASE_AARCH64_SHA256"
  ) | sha256sum | cut -c1-12
}
GHCR_IMAGE="${GHCR_IMAGE:-}"   # build locally unless an explicit Qwen4 image registry is configured
IMAGE_TAG="${IMAGE_TAG:-}"
IMAGE_DIGEST="${IMAGE_DIGEST:-}"
prebuilt_image() {
  local tag
  tag="${TF_TAG}-$(image_hash)"
  if [[ "$tag" == "$IMAGE_TAG" && -n "$IMAGE_DIGEST" ]]; then echo "$GHCR_IMAGE@$IMAGE_DIGEST"; else echo "$GHCR_IMAGE:$tag"; fi
}
CONTAINER_NAME="${CONTAINER_NAME:-$_container}"

SERVED_NAME="${SERVED_NAME:-${MODEL_ID##*/}}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
CONTEXT_LIMIT=1048576
CONTEXT="${CONTEXT:-$CONTEXT_LIMIT}"
PARALLEL="${PARALLEL:-2}"
# Larger prompt passes when no other stream is decoding. An explicit CHUNK applies to both sizes unless SOLO is also set.
export TF_FLASHNEXT_CHUNK_SOLO="${TF_FLASHNEXT_CHUNK_SOLO:-${TF_FLASHNEXT_CHUNK:-8192}}"
export TF_FLASHNEXT_CHUNK="${TF_FLASHNEXT_CHUNK:-3072}"
# MTP: up to this many drafts a round (the engine's default is 6; drafts are checked, so replies match serial decoding).
export TF_FLASHNEXT_DRAFTS="${TF_FLASHNEXT_DRAFTS:-6}"
# TensorFold's Qwen4 port uses the TF_FLASHNEXT_* names for its native kernels.
export TF_FLASHNEXT_SAMPLED_HEADS="${TF_FLASHNEXT_SAMPLED_HEADS:-1}"
export TF_FLASHNEXT_KEEP_LATE="${TF_FLASHNEXT_KEEP_LATE:-1}"
export TF_FLASHNEXT_SHARED_SIDE="${TF_FLASHNEXT_SHARED_SIDE:-1}"
export TF_FLASHNEXT_GDN_LANES="${TF_FLASHNEXT_GDN_LANES:-1}"
# Hint the next prompt chunk's n-gram rows to the page cache.
export TF_FLASHNEXT_WARM_AHEAD="${TF_FLASHNEXT_WARM_AHEAD:-1}"
# Use the tiled prompt kernel for wide MXFP8 projections (patch 0004).
export TF_FLASHNEXT_PROMPT_MX128="${TF_FLASHNEXT_PROMPT_MX128:-1024}"
# Fused hyper-connection up-projection, two-stage output head, and FP8 attention reads.
export TF_FLASHNEXT_HC_UPMIX="${TF_FLASHNEXT_HC_UPMIX:-1}"
export TF_FLASHNEXT_HEAD_TWOSTAGE="${TF_FLASHNEXT_HEAD_TWOSTAGE:-1}"
export TF_FLASHNEXT_ATTN_RAW="${TF_FLASHNEXT_ATTN_RAW:-1}"
# Tensor-core QSA scoring and chunked DeltaNet prefill trade a different rounding order for speed.
export TF_FLASHNEXT_QSA_TC="${TF_FLASHNEXT_QSA_TC:-1}"
export TF_FLASHNEXT_GDN_WY="${TF_FLASHNEXT_GDN_WY:-1}"
export TF_FLASHNEXT_WARM_ASYNC="${TF_FLASHNEXT_WARM_ASYNC:-1}"
export TF_FLASHNEXT_TABLE_WARM="${TF_FLASHNEXT_TABLE_WARM:-1}"
export TF_FLASHNEXT_MOE_B16="${TF_FLASHNEXT_MOE_B16:-0}"
# Keep the running-product stop rule for the draft chain when both streams are active.
export TF_FLASHNEXT_CONFIDENCE="${TF_FLASHNEXT_CONFIDENCE:--0.4}"
export TF_FLASHNEXT_SHARED_DRAFTS="${TF_FLASHNEXT_SHARED_DRAFTS:-0}"
# The 4-bit MTP proposal head reduces bytes read per draft; the target still verifies each token.
# With MXFP8 dense projections on this Qwen4 build, DRAFT_HEAD=bf16 fails the first drafted request (FormatMismatch).
export TF_FLASHNEXT_DRAFT_HEAD="${TF_FLASHNEXT_DRAFT_HEAD:-affine4}"
# The FP8 KV cache is lossy and works with vision; BF16 needs more memory.
KV_DTYPE="${KV_DTYPE:-fp8}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
THINKING="${THINKING:-1}"
DRAFTS="${DRAFTS:-1}"
[[ "$DRAFTS" != 0 ]] || DRAFT_KIND=off
# Sampling defaults (a request's own values win). The Zig server honours these flags.
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
# Image and video. VISION=1 (default) passes --vision: the engine decodes JPEG and WebP itself (libjpeg-turbo, libwebp's
# decoder) through the Qwen-VL tower on rank 0. VISION=0 is text only and returns the 2 GiB workspace to the KV budget.
# VISION_URLS=1 also accepts public https:// URLs; the default is data URLs only.
VISION="${VISION:-1}"
VISION_URLS="${VISION_URLS:-0}"
# VIDEO=1 adds --vision-video-tokens and puts libtfvideo.so (FFmpeg 9.0.2, built by prepare.sh) on the loader's path, which is what
# lets the server take a video at all: it finds that library by dlopen, so with VIDEO=0 it is off the path and a video part is refused.
# A video is sampled at 2 frames a second and fed to the tower two frames a group; each group counts as one image against
# TENSORFOLD_MAX_IMAGES, so 50 holds about 50 seconds of a request's footage, images included. Needs VISION=1.
VIDEO="${VIDEO:-0}"
# PDF=1 passes --vision-pdf: PDF document parts (Anthropic's `document`, OpenAI's `file`/`input_file`, and an
# image_url carrying a data:application/pdf;base64 URL) are rendered to page images by the engine's own PDFium,
# in a worker process started per document. Off by default: nothing reads a PDF until you ask for it. Needs VISION=1.
# Caps are the engine's: 32 MiB a document, 16 pages, and the pages share the request's image budget; TENSORFOLD_MAX_PDF_PAGES lowers the page count.
PDF="${PDF:-0}"
export TENSORFOLD_MAX_IMAGES="${TENSORFOLD_MAX_IMAGES:-50}"                    # image groups a request, a video's frame pairs counted among them (the engine's own ceiling is 64)
MAX_VIDEOS="${MAX_VIDEOS:-4}"                                          # videos a request (--vision-max-videos)
export TENSORFOLD_IMAGE_TOKENS="${TENSORFOLD_IMAGE_TOKENS:-16384}"
export TENSORFOLD_VIDEO_TOKENS="${TENSORFOLD_VIDEO_TOKENS:-16384}"     # a request's video row budget (--vision-video-tokens, VIDEO=1)
export TENSORFOLD_VISION_WORKSPACE_MIB="${TENSORFOLD_VISION_WORKSPACE_MIB:-2048}"
# The engine keeps this much MemAvailable free when it sizes the KV pool. prepare.sh and start.sh refuse a Spark
# that has less than this free.
export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-9}"
export TENSORFOLD_NO_UPDATE_CHECK="${TENSORFOLD_NO_UPDATE_CHECK:-1}"

# Start estimate: weights + KV for each fixed stream + scratch + vision + reserve + slack.
# During loading start.sh stops the container if MemAvailable drops below MEM_FLOOR_GIB.
MEM_NEED_GIB="${MEM_NEED_GIB:-}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"
# Qwen4 KV bytes per token (10 QSA layers and the MTP head), rounded up to whole GiB per stream.
kv_gib() {
  local ctx=${1:-$CONTEXT} bytes=26048
  [[ "$ctx" =~ ^[0-9]+$ ]] || ctx=$CONTEXT
  [[ "$KV_DTYPE" == fp8 ]] && bytes=15136
  echo $(( (bytes * ctx + 1073741823) / 1073741824 ))
}
# mem_need_gib <context> [streams]: start budget including KV, scratch, vision and the reserve.
# Qwen4 budgets a full window per fixed stream. With auto, the engine chooses the count after load;
# the preflight needs room for at least one.
mem_need_gib() {
  local ctx=${1:-$CONTEXT} streams=${2:-$PARALLEL} vision=0
  if [[ "${streams,,}" == auto ]]; then streams=1; fi
  [[ "$VISION" == 1 ]] && vision=2
  echo $(( WEIGHTS_GIB + streams * $(kv_gib "$ctx") + 8 + vision + MEM_FLOOR_GIB + 2 ))
}

KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/$_image}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/$_container}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/$_image/logs}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-40}"

PREPARED_MARKER="$STATE_DIR/prepared"
prepared_state() {
  local hash label
  hash=$(image_hash)
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  echo "model=$MODEL_ID@$MODEL_REVISION image=$label patches=$hash dir=$MODEL_DIR"
}
