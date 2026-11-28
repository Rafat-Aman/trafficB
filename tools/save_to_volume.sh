#!/bin/bash
# Pack field-test caches onto the persistent Global volume (runs ON the pod). The volume is object storage (geesefs):
# fine for big files, bad for thousands of small ones, so each cache goes as one tar. Plus the logs.
#   bash /root/save_to_volume.sh v1 v2
mkdir -p /workspace/data/results
for n in "$@"; do
  [ -d /root/data/full/$n ] || continue
  tar -C /root/data/full -cf /workspace/data/results/$n.tar.part $n && mv -f /workspace/data/results/$n.tar.part /workspace/data/results/$n.tar \
    && echo "saved $n $(date -u '+%F %T')" >> /workspace/data/results/SAVED.txt
done
cp -r /root/logs /workspace/data/results/ 2>/dev/null; true
