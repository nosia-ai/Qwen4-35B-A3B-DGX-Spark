# Nosia wordmark for start.sh. Small terminals and logs get the launcher's text summary.
banner() {
  [[ -t 1 ]] || return 0
  local cols project
  cols=$(tput cols 2>/dev/null || echo 120)
  (( cols >= 86 )) || return 0

  project='@nosia-ai'
  if (( cols >= 108 )); then
    project='https://github.com/nosia-ai/nosia-qwen4-spark'
  fi

  printf '  \033[1;38;2;%sm%s\033[0m%s\n' \
    '255;150;80'  '███╗   ██╗ ██████╗ ███████╗██╗ █████╗'   '' \
    '245;122;128' '████╗  ██║██╔═══██╗██╔════╝██║██╔══██╗' '    Qwen4-35B-A3B-FP8 · one DGX Spark' \
    '223;102;175' '██╔██╗ ██║██║   ██║███████╗██║███████║' '    TensorFold by Ash Hart and contributors' \
    '196;95;212'  '██║╚██╗██║██║   ██║╚════██║██║██╔══██║' "    From MiaAI-Lab's Qwen3.8-Flash-Next recipe" \
    '155;107;245' '██║ ╚████║╚██████╔╝███████║██║██║  ██║' "    $project" \
    '100;140;255' '╚═╝  ╚═══╝ ╚═════╝ ╚══════╝╚═╝╚═╝  ╚═╝' ''
}
