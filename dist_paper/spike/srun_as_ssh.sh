#!/bin/bash
# Stand-in for ssh in GASNet's ssh spawner (GASNET_SSH_CMD), used only if plain ssh does not see exactly the job's GPUs.
# GASNet calls it as: srun_as_ssh.sh <host> <command string>. The command runs as an overlapping Slurm step on that
# host, so the process gets the job's GPUs and cgroup.
# GASNet first runs "<command> -V" to detect OpenSSH; answering without "OpenSSH" keeps it from adding ssh options.
if [ "${1:-}" = -V ]; then echo "srun wrapper"; exit 0; fi
host=$1; shift
exec srun --overlap --nodes=1 --ntasks=1 --nodelist="$host" --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" --mem=0 \
  --cpu-bind=none bash -c "$*"
