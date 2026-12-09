#!/bin/bash
# Example 3: an animation of the scheduler's rules on a toy workload (eight agent sessions, one GPU with 3 slots, a
# small KV pool and CPU tier): deadline order, eviction of the least recently used idle cache, reload or recompute.
# Writes examples/out/scheduler.gif in a few seconds; needs Pillow.
cd "$(dirname "$0")/.."
mkdir -p examples/out
${PYTHON:-python} scripts/scheduler_gif.py examples/out/scheduler.gif && echo "wrote examples/out/scheduler.gif"
