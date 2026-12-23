// ChAI distributed data-parallel training benchmark, twin of
// benchmarks/pytorch/bench_models_ddp.py. Each DDP rank is a Chapel task (one per
// GPU in one process), or a process when started by torchrun or srun.
// -sEngine=c10d uses libtorch's c10d Reducer + NCCL with DDP defaults, -sEngine=native
// ChAI's own engine (both in lib/BridgeDist.chpl). -sBatch is the per-GPU batch.
//   -sGraphs=false   eager DDP step
//   -sGraphs=true    the whole DDP step (forward, backward with its bucketed
//                    all-reduces, optimizer) captured once as a CUDA graph per
//                    rank and replayed (the ChAI Graphs configuration)
// Each step is timed between syncs, and the step time is the maximum over ranks.
// Rank 0 prints "<model> ddp throughput: train=..." with the rate over all GPUs.
// Models, inputs, step, timing and CSV row are in BenchDdp.chpl.
use BenchDdp;
use Bridge;
use BridgeDist;

proc main() {
    Bridge.useGPU();
    if Engine != "c10d" && Engine != "native" then halt("unknown Engine: " + Engine);
    seedProcess();
    const (isProc, l) = procLaunch();
    if isProc {
        // one rank per process (torchrun --no-python / srun)
        Launch = "procs";
        if l.rank == 0 then
            writeln("=== ChAI DDP benchmark: ", Model, " ranks=", l.worldSize, " (processes) Engine=", Engine, " Graphs=", Graphs,
                    " AdamMode=", AdamMode, " FuseOps=", FuseOps, " ChannelsLast=", ChannelsLast, " ===");
        var store = procStore(l);
        if Engine == "native" {
            var comm = new NcclComm(store.borrow(), l.rank, l.worldSize, device=l.localRank);
            runRank(comm.borrow());
            comm.barrier();
        } else {
            var pg = new ProcessGroup(store.borrow(), l.rank, l.worldSize, device=l.localRank);
            runRank(pg.borrow());
            pg.barrier();
        }
        return;
    }
    const n = if NGPUs > 0 then NGPUs else Bridge.numCudaDevices();
    writeln("=== ChAI DDP benchmark: ", Model, " ranks=", n, " (threads) Engine=", Engine, " Graphs=", Graphs,
            " AdamMode=", AdamMode, " FuseOps=", FuseOps, " ChannelsLast=", ChannelsLast, " ===");
    var store = new DistStore();
    coforall r in 0..<n do serial {
        // serial: a rank's own data-parallel loops (a forall building a table,
        // for example) must not queue work on other workers. Those workers run
        // other ranks' tasks, which block inside NCCL calls waiting for this
        // rank, and the tasking layer does not steal work, so it would deadlock.
        if Engine == "native" {
            var comm = new NcclComm(store.borrow(), r, n, device=r);
            runRank(comm.borrow());
            comm.barrier();
        } else {
            var pg = new ProcessGroup(store.borrow(), r, n, device=r);
            runRank(pg.borrow());
            pg.barrier();
        }
    }
}
