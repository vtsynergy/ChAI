// Timing program for Chapel-driven DDP: one locale per node, one Chapel task per
// GPU. Chapel computes the rank numbering, moves the NCCL id between locales, and issues every bucket's all-reduce
// while libtorch's backward runs on its own thread (ChapelDDP.chpl). Models, inputs, step, timing and CSV row are
// those of bench_models_ddp (benchmarks/chai/BenchDdp.chpl). Eager only. Started by Chapel's launcher:
//   bench_chapel_ddp -nl <nodes> -sEngine=chapel -sgpusPerLocale=8 -sModel=gpt ...
use BenchDdp;
use Bridge;
use BridgeDist;
use ChapelDDP;

config const gpusPerLocale = 0;            // 0: every GPU of the locale

proc main() {
    if Engine != "chapel" then halt("bench_chapel_ddp runs -sEngine=chapel only, not " + Engine);
    if Graphs then halt("Chapel-driven DDP is eager only");
    const gpusHere = if gpusPerLocale > 0 then gpusPerLocale else here.gpus.size;
    for loc in Locales do
        if loc.gpus.size < gpusHere then halt("locale ", loc.id, " has ", loc.gpus.size, " GPUs, need ", gpusHere);
    Launch = "locales";
    writeln("=== ChAI DDP benchmark: ", Model, " ranks=", numLocales * gpusHere, " (", numLocales, " locales x ", gpusHere,
            " GPUs) Engine=", Engine, " AdamMode=", AdamMode, " FuseOps=", FuseOps, " ChannelsLast=", ChannelsLast,
            " pollMode=", pollMode, " ===");
    // per process, so on every locale
    coforall loc in Locales do on loc {
        Bridge.useGPU();
        seedProcess();
    }
    const ncclId = createNcclId();
    coforall loc in Locales do on loc {
        const localeId = here.id;
        // serial: as in bench_models_ddp, a rank's own loops must not queue work on workers that run other ranks
        coforall localGpu in 0..<gpusHere do serial {
            var group = new ChapelRank(ncclId, rankPlace(localeId, localGpu, gpusHere));
            runRank(group.borrow());
            group.barrier();
        }
    }
}
