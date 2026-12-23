#!/bin/bash
# gasnet_launch.sh <process count> <node count> <spike_real arguments...>
# Starts build/spike_real through GASNet's gasnetrun_ibv inside the current allocation.
# Chapel's slurm-gasnetrun_ibv launcher always calls salloc for a new job, so it cannot be used here.
# Only variables that are set are propagated: gasnetrun passes an unset one as an empty value.
set -u
GASNETRUN=$CHPL_HOME/third-party/gasnet/install/linux64-x86_64-none-llvm-none/substrate-ibv/seg-large/bin/gasnetrun_ibv
processCount=$1 nodeCount=$2; shift 2
propagated=""
for name in LD_LIBRARY_PATH PATH CHPL_RT_MAX_HEAP_SIZE CHPL_RT_NUM_THREADS_PER_LOCALE CHPL_RT_LOCALES_PER_NODE \
            OMP_NUM_THREADS OMP_PROC_BIND OMP_PLACES QT_AFFINITY QT_STEAL_RATIO GASNET_PHYSMEM_MAX GASNET_PHYSMEM_NOPROBE; do
  [ -n "${!name:-}" ] && propagated="$propagated,$name"
done
# SPIKE_BINARY: another gasnet-built program (its _real executable); default spike_real
exec "$GASNETRUN" -n "$processCount" -N "$nodeCount" -c 0 -E "${propagated#,}" "${SPIKE_BINARY:-$SPIKE_DIR/build/spike_real}" "$@"
