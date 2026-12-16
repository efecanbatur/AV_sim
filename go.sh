PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CARLA_ROOT="${CARLA_ROOT:-$HOME/carla}"
CARLA_ROOT="${CARLA_ROOT/#\~/$HOME}"
VENV="${VENV:-$HOME/carla-env}"
VENV="${VENV/#\~/$HOME}"
CARLA_PORT="${CARLA_PORT:-2000}"
CARLA_LOG="${CARLA_LOG:-/tmp/carla-av-carla.log}"
WAIT_SECONDS="${WAIT_SECONDS:-240}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}"

say()  { printf '\033[1;36m[go]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[go]\033[0m %s\n' "$*" >&2; exit 1; }
run()  { if [ -n "${DRY_RUN:-}" ]; then echo "DRY_RUN: $*"; else "$@"; fi; }

usage() { sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

MODE="demo"
MODE_SET=0
OFFSCREEN="${OFFSCREEN:-}"
MAP=""
START=1
PASS=()
while [ $# -gt 0 ]; do
    case "$1" in
        demo|fixed|random|check|stop|reset|test|help)
            if [ "$MODE_SET" = 0 ]; then MODE="$1"; MODE_SET=1; else PASS+=("$1"); fi ;;
        -h|--help)    MODE="help" ;;
        --offscreen)  OFFSCREEN=1 ;;
        --no-start)   START=0 ;;
        --map)        shift; MAP="${1:-}"; [ -n "$MAP" ] || die "--map needs a name, e.g. --map Town05" ;;
        --map=*)      MAP="${1#--map=}" ;;
        *)            PASS+=("$1") ;;
    esac
    shift
done
[ "$MODE" = fixed ] && MODE=demo

[ "$MODE" = help ] && { usage; exit 0; }

if [ -f "$VENV/bin/activate" ]; then

    source "$VENV/bin/activate"
fi
command -v python3 >/dev/null || die "python3 not found"
cd "$PROJECT" || die "cannot enter $PROJECT"

carla_up() { 
    python3 - "$CARLA_PORT" >/dev/null 2>&1 <<'EOF'
import sys
import carla
c = carla.Client("localhost", int(sys.argv[1]))
c.set_timeout(2.0)
c.get_server_version()
EOF
}

carla_running() { pgrep -f "CarlaUE4" >/dev/null 2>&1; }

start_carla() {
    [ -x "$CARLA_ROOT/CarlaUE4.sh" ] || die "CarlaUE4.sh not found in $CARLA_ROOT"
    local args=(-quality-level=Low -prefernvidia)
    [ -n "$OFFSCREEN" ] && args+=(-RenderOffScreen)
    [ -n "$MAP" ] && args=("/Game/Carla/Maps/$MAP" "${args[@]}")
    say "starting CARLA (log: $CARLA_LOG) ..."
    if [ -n "${DRY_RUN:-}" ]; then echo "DRY_RUN: (cd $CARLA_ROOT && ./CarlaUE4.sh ${args[*]})"; return 0; fi
    ( cd "$CARLA_ROOT" && exec nohup ./CarlaUE4.sh "${args[@]}" ) >"$CARLA_LOG" 2>&1 </dev/null &
    disown 2>/dev/null || true
}

wait_for_carla() {
    [ -n "${DRY_RUN:-}" ] && return 0
    local t=0
    say "waiting for CARLA ..."
    while ! carla_up; do
        if ! carla_running; then
            tail -n 15 "$CARLA_LOG" >&2
            die "CARLA stopped (log: $CARLA_LOG)"
        fi
        t=$((t + 3))
        [ "$t" -ge "$WAIT_SECONDS" ] && die "CARLA did not answer within ${WAIT_SECONDS} s (log: $CARLA_LOG)."
        sleep 3
    done
}

ensure_carla() {
    python3 -c "import carla" 2>/dev/null || die "the Python package 'carla' is missing"
    carla_up && return 0
    if ! carla_running; then
        [ "$START" = 1 ] || die "no CARLA on port $CARLA_PORT and --no-start was given"
        start_carla
    fi
    wait_for_carla
}

case "$MODE" in
    stop)
        if carla_running; then
            say "closing CARLA"
            run pkill -f CarlaUE4
        else
            say "CARLA is not running"
        fi
        ;;
    test)
        run python3 -m tests.run_all "${PASS[@]}"
        ;;
    reset)
        carla_up || die "CARLA is not reachable on port $CARLA_PORT"
        run python3 tools/reset_sim.py
        ;;
    check)
        ensure_carla
        run python3 tools/check_carla.py "${PASS[@]}"
        ;;
    demo)
        ensure_carla
        run python3 run.py "${PASS[@]}"
        ;;
    random)
        ensure_carla
        run python3 run_random.py "${PASS[@]}"
        ;;
    *)
        usage; exit 2 ;;
esac
status=$?
exit "$status"
