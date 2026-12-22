#!/usr/bin/env bash
# Menu to play a match in Gazebo. It prepares everything: image, container, RL model and
# packages. The initial options can be given as variables, and --play skips the menu:
#   ./demo.sh
#   MODE=full POLICE=perception THIEF=perception ./demo.sh --play
#   TEAMS=5v5 WORLD=arena_16x16_cajas RATE=2 CAPTURE=2 ROUNDS=10 ./demo.sh --play
set -euo pipefail
cd "$(dirname "$0")"

MODE="${MODE:-fast}"
WORLD="${WORLD:-arena_9x9_cajas}"
TEAMS="${TEAMS:-1v1}"             # police v thieves, from 1v1 to 5v5
POLICE="${POLICE:-qlearning}"
THIEF="${THIEF:-qlearning}"
SPEED="${SPEED:-1.0}"
ROUND_TIME="${ROUND_TIME:-60}"
RATE="${RATE:-1.0}"                 # decisions per second of every brain
CAPTURE="${CAPTURE:-1}"             # capture distance, in cells
ROUNDS="${ROUNDS:-0}"               # rounds to play in the fast mode (0 = no limit)
GAZEBO="${GAZEBO:-yes}"
RVIZ="${RVIZ:-no}"

BRAINS=(random greedy voronoi qlearning perception)
mapfile -t WORLDS < <(basename -s .sdf ros2_ws/src/escondite_ri/worlds/*.sdf | sort -V)
CONFIG=/tmp/demo_match.yaml          # inside the container

# Asks for one of the given values and prints it. Usage: choose <title> <current> <values...>
choose() {
  local title="$1" current="$2" answer i
  shift 2
  echo >&2
  for ((i = 1; i <= $#; i++)); do echo "  $i) ${!i}" >&2; done
  while read -rp "$title [$current]: " answer; do
    [[ -z "$answer" ]] && break
    if [[ "$answer" =~ ^[0-9]{1,2}$ ]] && ((10#$answer >= 1 && 10#$answer <= $#)); then
      i=$((10#$answer)); echo "${!i}"; return
    fi
    echo "Write a number from 1 to $#" >&2
  done
  echo "$current"
}

is_positive() { [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ && "$1" =~ [1-9] ]]; }

# Asks for a positive number and prints it. Usage: ask_number <title> <current>
ask_number() {
  local answer
  while read -rp "$1 [$2]: " answer; do
    [[ -z "$answer" ]] && break
    if is_positive "$answer"; then echo "$answer"; return; fi
    echo "Write a positive number, like 1.5" >&2
  done
  echo "$2"
}

# Asks for a whole number (0 or more) and prints it. Usage: ask_whole <title> <current>
ask_whole() {
  local answer
  while read -rp "$1 [$2]: " answer; do
    [[ -z "$answer" ]] && break
    if [[ "$answer" =~ ^[0-9]+$ ]]; then echo "$answer"; return; fi
    echo "Write a whole number, like 10" >&2
  done
  echo "$2"
}

toggle() { [[ "$1" == yes ]] && echo no || echo yes; }

uses_perception() { [[ "$POLICE" == perception || "$THIEF" == perception ]]; }

# Stops with an error if an option given as a variable is wrong
check_options() {
  local option
  for option in "MODE fast full" "WORLD ${WORLDS[*]}" "CAPTURE 1 2 3" \
                "POLICE ${BRAINS[*]}" "THIEF ${BRAINS[*]}" "GAZEBO yes no" "RVIZ yes no"; do
    local name="${option%% *}" values=" ${option#* } "
    [[ "$values" == *" ${!name} "* ]] || { echo "$name=${!name}: use one of$values" >&2; exit 1; }
  done
  for option in SPEED ROUND_TIME RATE; do
    is_positive "${!option}" || { echo "$option must be a positive number" >&2; exit 1; }
  done
  [[ "$ROUNDS" =~ ^[0-9]+$ ]] || { echo "ROUNDS must be a whole number" >&2; exit 1; }
  [[ "$TEAMS" =~ ^[1-5]v[1-5]$ ]] || { echo "TEAMS must be like 3v2, from 1v1 to 5v5" >&2; exit 1; }
  if [[ "$MODE" == fast ]] && uses_perception; then
    echo "Perception needs the camera, so it only works with MODE=full" >&2
    exit 1
  fi
  if [[ "$MODE" == full && "$TEAMS" != 1v1 ]]; then
    echo "The full mode only works with TEAMS=1v1" >&2
    exit 1
  fi
}

show_menu() {
  local speed="$SPEED m/s"
  [[ "$MODE" == full ]] && speed="Nav2"
  cat <<MENU

=== Police and thieves ===
  1) Mode        $MODE
  2) Map         $WORLD
  3) Teams       $TEAMS
  4) Police      $POLICE
  5) Thief       $THIEF
  6) Speed       $speed
  7) Round time  $ROUND_TIME s
  8) Decisions   $RATE per second
  9) Capture     $CAPTURE cell(s)
  a) Rounds      $ROUNDS
  g) Gazebo      $GAZEBO
  r) RViz        $RVIZ
  p) Play        q) Quit
MENU
}

# Runs a command in the container, with ROS 2 loaded
in_container() {
  ./docker/run.sh bash -c "source /opt/ros/jazzy/setup.bash && cd ~/ros2_ws && $1"
}

# Leaves the container ready: image, RL model and packages
prepare() {
  if ! docker container inspect "${NAME:-pyl}" >/dev/null 2>&1 \
      && ! docker image inspect "${IMAGE:-pyl:jazzy}" >/dev/null 2>&1; then
    echo "Building the Docker image (only the first time, it takes several minutes)..."
    ./docker/build.sh
  fi
  mkdir -p ros2_ws/modelos
  cp -u training/weights/qlearning.pkl ros2_ws/modelos/
  echo "Building the packages..."
  local build="colcon build --symlink-install --event-handlers console_direct- \
    --packages-select escondite_interfaces escondite_ri"
  # A build left by an older version of the code can fail: clean it and build again
  in_container "$build" || {
    echo "The build failed: cleaning the old build and trying again..."
    in_container "rm -rf build/escondite_ri install/escondite_ri && $build"
  }
}

play() {
  local gui=false rviz=false light=true perception=false launch
  [[ "$GAZEBO" == yes ]] && gui=true
  [[ "$RVIZ" == yes ]] && rviz=true
  uses_perception && { light=false; perception=true; }
  if [[ "$MODE" == fast ]]; then
    launch="fast.launch.py rviz:=$rviz speed:=$SPEED round_time:=$ROUND_TIME epsilon:=0.05 rate:=$RATE max_rounds:=$ROUNDS"
    echo "Rounds start in about 10 s and go on until you press Ctrl+C"
  else
    launch="match.launch.py game_rviz:=$rviz light:=$light with_perception:=$perception"
    echo "The match starts in about 2 minutes. Ctrl+C to finish"
  fi
  in_container "source install/setup.bash && python3 scripts/make_config.py --world $WORLD \
    --teams $TEAMS --police $POLICE --thief $THIEF --round-time $ROUND_TIME \
    --rate $RATE --capture-radius $CAPTURE --output $CONFIG \
    && ros2 launch escondite_ri $launch gui:=$gui config:=$CONFIG" || true
  echo "Closing the simulation..."
  in_container "./stop.sh" || true
}

check_options
if [[ "${1:-}" == --play ]]; then
  prepare
  play
  exit
fi

ready=no
while show_menu && read -rp "Option: " option; do
  case "$option" in
    1) MODE="$(choose Mode "$MODE" fast full)"
       if [[ "$MODE" == fast ]] && uses_perception; then
         [[ "$POLICE" == perception ]] && POLICE=qlearning
         [[ "$THIEF" == perception ]] && THIEF=qlearning
         echo "The fast mode has no camera: perception changed to qlearning"
       fi ;;
    2) WORLD="$(choose Map "$WORLD" "${WORLDS[@]}")" ;;
    3) if [[ "$MODE" == fast ]]; then
         police_n="$(choose "Police" "${TEAMS%v*}" 1 2 3 4 5)"
         thief_n="$(choose "Thieves" "${TEAMS#*v}" 1 2 3 4 5)"
         TEAMS="${police_n}v${thief_n}"
       else echo "The full mode only works with 1v1"; fi ;;
    4) POLICE="$(choose "Police brain" "$POLICE" "${BRAINS[@]}")" ;;
    5) THIEF="$(choose "Thief brain" "$THIEF" "${BRAINS[@]}")" ;;
    6) if [[ "$MODE" == fast ]]; then SPEED="$(ask_number "Speed in m/s" "$SPEED")"
       else echo "In the full mode, Nav2 sets the speed"; fi ;;
    7) ROUND_TIME="$(ask_number "Round time in seconds" "$ROUND_TIME")" ;;
    g) GAZEBO="$(toggle "$GAZEBO")" ;;
    r) RVIZ="$(toggle "$RVIZ")" ;;
    8) RATE="$(ask_number "Decisions per second" "$RATE")" ;;
    9) CAPTURE="$(choose "Capture cells" "$CAPTURE" 1 2 3)" ;;
    a) ROUNDS="$(ask_whole "Rounds, 0 for no limit" "$ROUNDS")" ;;
    p) if [[ "$ready" == no ]]; then prepare; ready=yes; fi
       play ;;
    q) break ;;
    *) echo "Unknown option: $option" ;;
  esac
  if [[ "$MODE" == fast ]] && uses_perception; then
    MODE=full
    echo "Perception needs the camera: changed to the full mode"
  fi
  # With four TurtleBot 4 there are more than 200 processes, and ROS 2 fails to connect them
  if [[ "$MODE" == full && "$TEAMS" != 1v1 ]]; then
    TEAMS=1v1
    echo "The full mode only works with two robots: teams changed to 1v1"
  fi
done
