#!/bin/bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Sourced by the prototype's sbatch scripts: the spike's environment, GASNet settings, and the remote-spawn choice of
# dist_paper/spike/sbatch_spike_run.sh. Plain ssh is used only if it sees exactly this job's GPUs on every node (ssh
# outside the job's cgroup could see other users' GPUs on these 8-GPU nodes); otherwise every process starts as an
# overlapping Slurm step (srun_as_ssh.sh). Needs GPUS_PER_NODE set by the caller.
source ${CHAI_ROOT}/dist_paper/spike/spike_env.sh
PROTO=$CHAI_ROOT/dist_paper/proto
JOB=${SLURM_JOB_ID:-local}
HOSTS=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')
export CHPL_RT_MAX_HEAP_SIZE=${CHPL_RT_MAX_HEAP_SIZE:-16g} GASNET_PHYSMEM_MAX=${GASNET_PHYSMEM_MAX:-48G} GASNET_PHYSMEM_NOPROBE=1
export GASNET_IBV_SPAWNER=ssh GASNET_SSH_SERVERS="$HOSTS"
export SPIKE_BINARY=$PROTO/build/proto_ddp_parity_real
LAUNCH=$CHAI_ROOT/dist_paper/spike/gasnet_launch.sh
SPAWN_VIA=ssh
for host in $HOSTS; do
  gpusOverSsh=$(timeout 60 ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$host" 'nvidia-smi -L 2>/dev/null | wc -l' 2>&1 | tail -1)
  echo "probe $host: GPUs seen over ssh: $gpusOverSsh (allocated: $GPUS_PER_NODE)"
  [ "$gpusOverSsh" = "$GPUS_PER_NODE" ] || SPAWN_VIA=srun
done
[ "$SPAWN_VIA" = srun ] && export GASNET_SSH_CMD=$CHAI_ROOT/dist_paper/spike/srun_as_ssh.sh
echo "remote spawn via: $SPAWN_VIA"
echo "binary built from source_hash and commit: $(cat "$PROTO/build/proto_ddp_parity.provenance" 2>/dev/null || echo unknown)"
BINARY_SOURCE_HASH=$(cut -d' ' -f1 "$PROTO/build/proto_ddp_parity.provenance" 2>/dev/null || echo unknown)

# a killed gasnetrun can leave processes on the other node
cleanupPrototype() {
  for host in $HOSTS; do
    timeout 30 ssh -o BatchMode=yes "$host" "pkill -KILL -f '[p]roto_ddp_parity_real'" 2>/dev/null \
      || timeout 30 srun --overlap --nodes=1 --ntasks=1 --nodelist="$host" pkill -KILL -f '[p]roto_ddp_parity_real' 2>/dev/null
  done
}
