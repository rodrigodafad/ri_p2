#!/usr/bin/env bash
# Plays matches without window and saves their metrics in CSV and JSON. It runs inside the
# container, from ~/ros2_ws and with install/setup.bash sourced:
#   ./scripts/run_batch.sh fast     [rounds] [world] [config] [results_dir]
#   ./scripts/run_batch.sh tb4      [matches] [world] [config] [localization] [results_dir]
#   ./scripts/run_batch.sh rl_batch [rounds] [results_dir]
#
# Optional environment variables:
#   EPSILON=0.05 SPEED=1.0 ROUND_TIME=60.0 LIGHT=true WITH_PERCEPTION=false TIMEOUT_S=900
set -euo pipefail

WS="$HOME/ros2_ws"
CONFIG_DIR="$WS/src/escondite_ri/config"
MODEL="$WS/modelos/qlearning.pkl"
RESULTS_DIR="$WS/resultados"

# Path of a configuration of the package, checking that the RL model exists if it uses it
config_path() {
  local path="$CONFIG_DIR/$1"
  [[ -f "$path" ]] || { echo "Configuration not found: $path" >&2; return 1; }
  if grep -q "brain: rl" "$path" && [[ ! -f "$MODEL" ]]; then
    echo "Missing model. From the root of the repository:" >&2
    echo "  cp training/weights/qlearning.pkl ros2_ws/modelos/" >&2
    return 1
  fi
  echo "$path"
}

run_fast() {
  local rounds="${1:-20}" world="${2:-arena_9x9_cajas}" name="${3:-match_rl.yaml}"
  local results="${4:-$RESULTS_DIR}" config
  config="$(config_path "$name")"
  echo "=== Fast mode: $rounds rounds, $world, $name ==="
  timeout "${TIMEOUT_S:-$((rounds * 70 + 60))}s" ros2 launch escondite_ri fast.launch.py \
    gui:=false world:="$world" config:="$config" max_rounds:="$rounds" \
    epsilon:="${EPSILON:-0.05}" speed:="${SPEED:-1.0}" round_time:="${ROUND_TIME:-60.0}" \
    results_dir:="$results" || true
  "$WS/stop.sh"
}

run_tb4() {
  local matches="${1:-3}" world="${2:-arena_9x9_cajas}" name="${3:-match_rl.yaml}"
  local localization="${4:-ground_truth}" results="${5:-$RESULTS_DIR}" config i
  config="$(config_path "$name")"
  for i in $(seq 1 "$matches"); do
    echo "=== Full match $i/$matches: $world, $name, $localization ==="
    timeout "${TIMEOUT_S:-600}s" ros2 launch escondite_ri match.launch.py \
      gui:=false light:="${LIGHT:-true}" with_perception:="${WITH_PERCEPTION:-false}" \
      world:="$world" config:="$config" localization:="$localization" \
      exit_when_done:=true results_dir:="$results" || true
    "$WS/stop.sh"
  done
}

run_rl_batch() {
  local rounds="${1:-20}" results="${2:-${RESULTS_DIR}_rl}" world name
  for world in arena_9x9_vacio arena_9x9_cajas; do
    for name in match_rl match_rl_2v2 match_rl_3v2; do
      run_fast "$rounds" "$world" "$name.yaml" "$results"
    done
  done
  for name in match_rl_vs_heur match_heur_vs_rl match_rl_vs_random match_heur_vs_heur \
              match_heur_vs_heur_2v2; do
    run_fast "$rounds" arena_9x9_cajas "$name.yaml" "$results"
  done
}

case "${1:-}" in
  fast) run_fast "${@:2}" ;;
  tb4) run_tb4 "${@:2}" ;;
  rl_batch) run_rl_batch "${@:2}" ;;
  *) echo "Usage: $0 fast|tb4|rl_batch [options] (see the top of the file)" >&2; exit 1 ;;
esac
