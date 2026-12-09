#!/usr/bin/env bash
# Publish the qualified local image as ghcr.io/<origin owner>/qwen4-tensorfold:v4:
#   scripts/publish-image.sh --v4                       # uses your existing docker login ghcr.io
#   GHCR_IMAGE=ghcr.io/OWNER/IMAGE scripts/publish-image.sh --v4
# For CI, set GHCR_TOKEN and GHCR_USER, or GITHUB_TOKEN and GITHUB_ACTOR.
# For images built by prepare.sh, keep the version/hash and profile tags:
#   GHCR_IMAGE=ghcr.io/OWNER/IMAGE scripts/publish-image.sh --source-image
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh --source-image

mode=--v4
if (( $# > 0 )); then
  mode=$1
elif [[ -n "$GHCR_IMAGE" ]]; then
  mode=--source-image  # Keep the original GHCR_IMAGE=... invocation for source builds.
fi
[[ $# -le 1 && ( "$mode" == --v4 || "$mode" == --source-image ) ]] ||
  die "usage: scripts/publish-image.sh [--v4 | --source-image]"

if [[ -z "$GHCR_IMAGE" || ( "$mode" == --source-image && -z "${REPO_URL:-}" ) ]]; then
  origin=$(git remote get-url origin 2>/dev/null || true)
  [[ "$origin" =~ ^([[:alpha:]]+://([^/@]+@)?|git@)?github\.com[:/]([[:alnum:]_.-]+)/([[:alnum:]_.-]+)/?$ ]] ||
    die "cannot infer GitHub repository from origin; set GHCR_IMAGE (and REPO_URL for --source-image)"
  owner=${BASH_REMATCH[3]}
  GHCR_IMAGE="${GHCR_IMAGE:-ghcr.io/${owner,,}/qwen4-tensorfold}"
  REPO_URL="${REPO_URL:-https://github.com/$owner/${BASH_REMATCH[4]%.git}}"
fi
[[ "$GHCR_IMAGE" == ghcr.io/*/* && "$GHCR_IMAGE" != *[:@]* ]] ||
  die "GHCR_IMAGE must be an untagged ghcr.io/OWNER/IMAGE name"

if [[ "$mode" == --v4 ]]; then
  # V3 has the same tf.patches label. Tag the exact image by ID; adding even a label changes it.
  docker image inspect "$NOSIA_V4_QUALIFIED_ID" >/dev/null 2>&1 ||
    die "qualified Nosia v4 image $NOSIA_V4_QUALIFIED_ID is missing locally"
  refs=("$GHCR_IMAGE:v4")
  docker tag "$NOSIA_V4_QUALIFIED_ID" "${refs[0]}"
else
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE missing, run scripts/prepare.sh first"
  hash=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE")
  [[ "$hash" == "$(image_hash)" ]] || die "$IMAGE was built from other patches; run scripts/prepare.sh first"
  [[ "$(docker image inspect -f '{{index .Config.Labels "tf.kernels"}}' "$IMAGE")" == embedded ]] ||
    die "$IMAGE has no kernel set: it cannot serve, so it is not published"
  alias=$QWEN4_PROFILE
  [[ "$alias" != fast-1m ]] || alias=latest
  refs=("$GHCR_IMAGE:$TF_TAG-$hash" "$GHCR_IMAGE:$alias")
  log "Labelling $IMAGE as ${refs[0]}"
  docker build -q -t "${refs[0]}" -t "${refs[1]}" \
    --label org.opencontainers.image.source="$REPO_URL" \
    --label org.opencontainers.image.description="$MODEL_ID on one DGX Spark: TensorFold's Zig engine (${TF_REF:0:12}) with patches $hash" \
    - <<<"FROM $IMAGE" >/dev/null
fi

token="${GHCR_TOKEN:-${GITHUB_TOKEN:-}}"
if [[ -z "$token" && "$mode" == --source-image ]]; then
  token=$(gh auth token 2>/dev/null || true)
fi
if [[ -n "$token" ]]; then
  namespace=${GHCR_IMAGE#ghcr.io/}
  user="${GHCR_USER:-${GITHUB_ACTOR:-$(gh api user --jq .login 2>/dev/null || echo "${namespace%%/*}")}}"
  login_dir=$(mktemp -d)
  trap 'rm -rf -- "$login_dir"' EXIT
  export DOCKER_CONFIG="$login_dir"
  printf '%s\n' "$token" | docker login ghcr.io -u "$user" --password-stdin >/dev/null
fi
for ref in "${refs[@]}"; do
  log "Pushing $ref"
  docker push "$ref"
done
log "Done: docker pull ${refs[0]}"
