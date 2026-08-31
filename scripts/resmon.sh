#!/usr/bin/env bash
# Sample CPU load, memory, GPU utilisation and the busiest process every N
# seconds into a log, so a long run can be read back for where its time and
# memory went.
#
#     scripts/resmon.sh data/work/resmon.log 15 &
#     python src/ablation_cohort_stages.py
#     kill %1
#
# Columns: time  load1  mem_used_gb/mem_total_gb  gpu_util%  gpu_mem_mib  top_process(cpu%,rss_mb)
set -u
log="${1:-resmon.log}"
interval="${2:-15}"
while true; do
    load=$(cut -d' ' -f1 /proc/loadavg)
    mem=$(free -g | awk 'NR==2{printf "%d/%d", $3, $2}')
    if command -v nvidia-smi >/dev/null 2>&1; then
        gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | awk -F', ' '{printf "%s%% %sMiB", $1, $2}')
    else
        gpu="n/a"
    fi
    top=$(ps -eo pcpu,rss,comm --sort=-pcpu | awk 'NR==2{printf "%s(%.0f%%,%dMB)", $3, $1, $2/1024}')
    printf '%s  load %s  mem %sGB  gpu %s  %s\n' "$(date +%H:%M:%S)" "$load" "$mem" "$gpu" "$top" >> "$log"
    sleep "$interval"
done
