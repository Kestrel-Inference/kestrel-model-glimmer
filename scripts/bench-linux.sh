#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Use a dedicated, already warm glimmer instance with profile=summary or stages.
set -euo pipefail
umask 077
log=${1:?pass the service stderr log path}
trials=${2:-3}
port=${PORT:-38558}
[[ -f "$log" && "$trials" =~ ^[1-9][0-9]*$ && "$port" =~ ^[0-9]+$ ]] || exit 2
url="http://127.0.0.1:$port"
out=$(mktemp -d "${TMPDIR:-/tmp}/glimmer.XXXXXX")
echo "$out"
grep '^{"event":"glimmer.load",' "$log" | tail -1 > "$out/load.json"
curl --noproxy '*' -fsS --max-time 10 "$url/v1/models" > "$out/models.json"
sha256sum "$0" > "$out/script.sha256"
echo 'name,start_s,end_s,limit' > "$out/runs.csv"
nvidia-smi --query-gpu=timestamp,index,name,driver_version,pcie.link.gen.current,pcie.link.width.current,clocks.sm,clocks.mem,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu --format=csv,nounits -lms 250 > "$out/gpu.csv" &
sampler=$!
cleanup() {
    kill -TERM "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
}
trap cleanup EXIT

measure() {
    local tag=$1 prompt=$2 limit=$3 stem="$out/$trial-$1"
    local offset start
    offset=$(stat -c %s "$log")
    start=$EPOCHREALTIME
    curl --noproxy '*' -N -fsS --max-time 240 "$url/v1/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"glimmer","prompt":"'"$prompt"'","temperature":0,"max_tokens":'"$limit"',"stream":true,"stream_options":{"include_usage":true}}' |
        while IFS= read -r event; do
            if [[ "$event" == data:* ]]; then
                printf '%s %s\n' "$EPOCHREALTIME" "$event"
            fi
        done > "$stem.sse"
    echo "$trial-$tag,$start,$EPOCHREALTIME,$limit" >> "$out/runs.csv"
    grep -Fq 'data: [DONE]' "$stem.sse"
    grep -Eq '"completion_tokens":'"$limit"'[,}]' "$stem.sse"
    tail -c "+$((offset+1))" "$log" | grep '^{"event":"glimmer.request",' > "$stem.json"
    if [[ $(wc -l < "$stem.json") != 1 ]] || ! grep -Fq '"status":"ok"' "$stem.json"; then
        echo "Missing, failed or concurrent request for $stem" >&2
        exit 1
    fi
    grep -oE '"text":"([^"\\]|\\.)*"' "$stem.sse" > "$stem.chunks"
    cmp "$out/1-$tag.chunks" "$stem.chunks"
    sha256sum "$stem.chunks" >> "$out/chunks.sha256"
    kill -0 "$sampler"
    echo "$trial-$tag OK"
}

for ((trial=1;trial<=trials;trial++)); do
    measure short 'The capital of France is' 64
    measure prose 'On a cold winter morning, the lighthouse keeper discovered a letter hidden in the lantern room. It said' 128
    measure code 'Write a Rust program to parse comma-separated records, aggregate totals by department and print a sorted report.\n\n```rust\nuse std::' 128
    measure table 'The following CSV table lists the first 60 days of the year, one row per day.\nnumber,date,category,status\n1,2025-01-01,operations,complete\n2,2025-01-02,operations,complete\n3,2025-01-03,operations,complete\n4,2025-01-04,operations,complete\n' 192
done
