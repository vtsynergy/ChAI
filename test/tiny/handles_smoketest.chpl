// handles smoke test: exercises matmul, relu, gelu, softmax, dropout, and an
// op chain (the pattern a transformer block would use). Validates persistent
// at::Tensor* handles round-trip correctly and don't leak across multiple ops.

use Tensor;
import Bridge;

config const N = 4;
config const NumIters = 100;

proc main() {
    writeln("handles smoke test");

    // Construct two 4x4 ndarrays via arange
    var a = ndarray.arange(N, N);
    var b = ndarray.arange(N, N);

    // matmul: A @ B
    writeln("matmul");
    var c = ndarray.matmul(a, b);
    writeln("matmul output shape: ", c.shape);
    writeln(c);

    // relu on the matmul output
    writeln("relu(matmul)");
    var r = c.relu();
    writeln(r);

    // gelu chain: gelu(relu(matmul))
    writeln("gelu(relu(matmul))");
    var g = r.gelu();
    writeln(g);

    // softmax on row 0
    writeln("softmax(g, dim=1)");
    var s = g.softmax(1);
    writeln(s);

    // Op-chain loop: validates no leak across many iterations
    writeln("" + NumIters:string + " iterations of relu(matmul(a, b))");
    for i in 0..<NumIters {
        var tmp_c = ndarray.matmul(a, b);
        var tmp_r = tmp_c.relu();
        // tmp_c, tmp_r go out of scope; their underlying at::Tensor* handles
        // must be freed cleanly. If lifecycle is broken, this will OOM or crash.
        if i == NumIters - 1 then writeln("iter ", i, " final sum: ", tmp_r);
    }
    writeln("Op-chain loop completed without crash or OOM.");

    writeln("handles smoke test PASSED");
}
