# Sourced by prepare.sh and start.sh after config.sh.
# Build the same read-only model view for offline verification and serving.
# start.sh passes 1 for a dry run, which can preview mounts before the download.
MODEL_ARG=/tmp/qwen4-model
_mount_root=$MODEL_DIR
_model_src=/weights
_parent=${MODEL_DIR%/*}
if [[ "${_parent##*/}" == snapshots && -d "${_parent%/*}/blobs" ]]; then
  # A Hub snapshot links to ../../blobs, so mount the enclosing model cache.
  _mount_root=${_parent%/*}
  _model_src="/weights/snapshots/${MODEL_DIR##*/}"
fi
# --mount is CSV. Quote the full src field so commas and quotes in a local path survive.
MODEL_MOUNTS=(--mount "type=bind,\"src=${_mount_root//\"/\"\"}\",dst=/weights,readonly")
drafter_check=()
if [[ "$DRAFT_KIND" == DFlash2 ]]; then
  for _file in config.json model.safetensors; do
    if [[ ! -f "$DFLASH2_DIR/$_file" || ! -r "$DFLASH2_DIR/$_file" ]]; then
      _missing="missing or unreadable $_file in DFLASH2_DIR=$DFLASH2_DIR"
      [[ "${1:-}" == 1 ]] || die "$_missing"
      warn "DRY_RUN: $_missing"
    fi
    _path=$(realpath -m -- "$DFLASH2_DIR/$_file")
    # A Hub snapshot links to blobs outside its directory. Bind just these two resolved files.
    MODEL_MOUNTS+=(--mount "type=bind,\"src=${_path//\"/\"\"}\",dst=/drafter/$_file,readonly")
  done
  drafter_check=(--drafter /drafter)
  unset _file _path _missing
fi
QWEN4_VIEW_ARGS=(-ec 'src=$1; view=$2; shift 2
  mkdir -p "$view"
  ln -sfn "$src"/* "$view/"
  for file in tokenizer.json tokenizer_config.json chat_template.jinja; do
    ln -sfn "$src/tokenizer-compat/$file" "$view/$file"
  done
  exec "$@"' qwen4-model "$_model_src" "$MODEL_ARG")
unset _mount_root _model_src _parent

qwen4_check_mounted() {
  # Read the verifier on stdin: the serving image and the download need no extra files.
  docker run --rm -i --network none -e NVIDIA_VISIBLE_DEVICES=void --memory=512m \
    --read-only --tmpfs /tmp --entrypoint sh "${MODEL_MOUNTS[@]}" "$IMAGE" "${QWEN4_VIEW_ARGS[@]}" \
    python3 -I - --served-view "$MODEL_ARG" "${drafter_check[@]}" "$@" < "$_recipe_root/scripts/check_qwen4.py"
}
