#!/bin/bash
# Server check: process one whole day in a single doas + pyplis run and record time and memory.
# Use it to see whether a new server can handle the pipeline. It is not the daily pipeline
# (that is run_mvp.py) and it does not publish anything.
#
# Usage (as root on the server):   bash server_check.sh 2026-11-29
#
# Settings are read from server.env, which stays on the server and is never committed.
# Make it from the template:   cp pipeline/server.env.example ~/pycam_mvp/server.env   then edit.
# It is looked for in ~/pycam_mvp/server.env, or set SERVER_ENV=/path/to/server.env.
set -u

DATE=${1:?give a date, e.g. 2026-11-29}
YYYY=${DATE:0:4}; MM=${DATE:5:2}; DD=${DATE:8:2}

ENV_FILE=${SERVER_ENV:-$HOME/pycam_mvp/server.env}
if [ -f "$ENV_FILE" ]; then
    # shellcheck disable=SC1090
    source "$ENV_FILE"
else
    echo "no settings file at $ENV_FILE: copy pipeline/server.env.example there and fill it in"
    exit 1
fi

PI=${PI:?set PI in $ENV_FILE}
ROOT=${ROOT:?set ROOT in $ENV_FILE}
TEMPLATE=${TEMPLATE:?set TEMPLATE in $ENV_FILE}
PY=${PY:-python}
PI_DAY=${PI_DAY_PATH:-/home/pi/pycam/Images}/$YYYY/$MM/$DD
BUFFER=${BUFFER:-500}
MEMORY_CAP=${MEMORY_CAP:-6800M}   # PyCam is killed above this, so the rest of the server keeps running
CODE=${CODE:-$(cd "$(dirname "$0")/.." && pwd)}

WORK=$ROOT/server_check/$DATE
DATA=$WORK/data
OUT=$WORK/output
mkdir -p "$DATA" "$OUT"
cd "$WORK" || exit 1

log() { echo "$(date -u '+%H:%M:%S') $*" | tee -a "$WORK/summary.txt"; }

# Run a command under a memory cap if systemd-run is available, and record time and peak memory
run_measured() {
    local name=$1; shift
    if command -v systemd-run > /dev/null; then
        /usr/bin/time -v -o "$WORK/$name.time" systemd-run --scope -q -p MemoryMax=$MEMORY_CAP "$@" > "$WORK/$name.out" 2>&1
    else
        /usr/bin/time -v -o "$WORK/$name.time" "$@" > "$WORK/$name.out" 2>&1
    fi
    local status=$?
    local elapsed peak
    elapsed=$(grep "Elapsed" "$WORK/$name.time" | awk '{print $NF}')
    peak=$(grep "Maximum resident" "$WORK/$name.time" | awk '{printf "%.2f GB", $NF/1048576}')
    log "$name: exit $status, time $elapsed, peak memory $peak"
    return $status
}

log "=== server check for $DATE"
log "server: $(nproc) CPUs, $(free -h | awk '/Mem:/{print $2}') RAM, swap $(free -h | awk '/Swap:/{print $2}'), disk free $(df -h "$ROOT" | awk 'NR==2{print $4}')"

# Memory use of the whole server every 30 s, to see the curve, not just the peak
vmstat -t 30 > "$WORK/vmstat.log" &
VMSTAT_PID=$!
trap 'kill $VMSTAT_PID 2>/dev/null' EXIT

# 1. Copy the whole day into one folder (PyCam does not look inside sub-folders)
run_measured copy rsync -a --partial --bwlimit=2000 --include='*.png' --include='*.npy' --exclude='*' "$PI:$PI_DAY/*/" "$DATA/" || exit 1
log "copied: $(ls "$DATA" | grep -c '\.png$') png, $(ls "$DATA" | grep -c '\.npy$') npy, $(du -sh "$DATA" | cut -f1)"

# 2. Config: the site template with this folder and the pipeline's buffer size
sed -e "s#^img_dir:.*#img_dir: $DATA/#" \
    -e "s#^spec_dir:.*#spec_dir: $DATA/#" \
    -e "s#^transfer_dir:.*#transfer_dir: $DATA/#" \
    -e "s#^img_buff_size:.*#img_buff_size: $BUFFER#" \
    "$TEMPLATE" > "$WORK/config.yml"
grep -qE "^img_buff_size: $BUFFER$" "$WORK/config.yml" || { log "img_buff_size not found in template"; exit 1; }

# 3. Spectrometer step
cd "$CODE" || exit 1
run_measured doas "$PY" process_emission_rates.py doas --config_path "$WORK/config.yml" || exit 1
DOAS_DIR=$(ls -d "$DATA"/Processed_spec_* 2>/dev/null | sort | tail -1)
[ -n "$DOAS_DIR" ] || { log "doas wrote no Processed_spec_ folder"; exit 1; }
if ! "$PY" -c "import pandas as pd, glob, sys; d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(sys.argv[1] + '/*.csv'))]); d.to_csv(sys.argv[2], index=False); print(len(d))" \
        "$DOAS_DIR" "$WORK/doas_results.csv" > "$WORK/doas_rows.txt"; then
    log "combining the DOAS results failed"
    exit 1
fi
log "doas rows: $(cat "$WORK/doas_rows.txt")"

# 4. Camera step
run_measured pyplis "$PY" process_emission_rates.py pyplis --config_path "$WORK/config.yml" \
    --doas_results "$WORK/doas_results.csv" --output_directory "$OUT"
PYPLIS_DIR=$(ls -d "$OUT"/Processed_2* 2>/dev/null | sort | tail -1)
if [ -n "$PYPLIS_DIR" ]; then
    log "emission files: $(ls "$PYPLIS_DIR"/line_*/*_EmissionRates_*.txt 2>/dev/null | wc -l)"
    log "rows on line_0: $(for f in "$PYPLIS_DIR"/line_0/*_EmissionRates_*.txt; do echo $(($(wc -l < "$f") - 1)); done | sort -n | tail -1)"
    log "first and last time on line_0: $(head -2 "$(ls "$PYPLIS_DIR"/line_0/*_EmissionRates_*.txt | head -1)" | tail -1 | cut -c1-25) / $(tail -1 "$(ls "$PYPLIS_DIR"/line_0/*_EmissionRates_*.txt | head -1)" | cut -c1-25)"
else
    log "pyplis wrote no Processed_ folder"
fi

# vmstat column 4 is free memory; only lines starting with a number are data (not headers)
log "lowest free memory during the run: $(awk '$1 ~ /^[0-9]+$/ {print $4}' "$WORK/vmstat.log" | sort -n | head -1) kB"
log "out-of-memory kills in the kernel log: $(journalctl -k --since "-6 hours" 2>/dev/null | grep -ci 'out of memory')"
log "=== done"
