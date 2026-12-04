#!/bin/bash
# Memory log every 15 s: cgroup use (limit 720 GB), host MemAvailable, number of train.py processes.
# Above LIMIT_GB (cgroup), the val processes are stopped first (training is kept).
LOG=${1:-logs/memwatch.log}; LIMIT_GB=${LIMIT_GB:-620}
while true; do
    cur=$(( ( $(awk '/^anon /{a=$2} /^shmem /{s=$2} END{print a+s}' /sys/fs/cgroup/memory.stat) ) / 1000000000 ))  # anon + shmem: the page cache can be freed by the kernel
    host=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1000000 ))
    n=$(pgrep -u $USER -fc "[t]rain.py")
    echo "$(date '+%F %T') anon_shmem_GB $cur cgroup_GB $(( $(cat /sys/fs/cgroup/memory.current) / 1000000000 )) host_avail_GB $host trainpy $n oom_kill $(awk '/^oom_kill /{print $2}' /sys/fs/cgroup/memory.events)" >> $LOG
    if [ $cur -gt $LIMIT_GB ]; then
        echo "$(date '+%F %T') above $LIMIT_GB GB: stopping val processes" >> $LOG
        pgrep -u $USER -f "[r]un-mode val" | xargs -r kill
    fi
    sleep 15
done
