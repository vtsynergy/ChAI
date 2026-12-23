// Plain MLP image classifier on the Bridge (libtorch) path. Follows the
// BridgeVision/BridgeZoo idiom exactly: explicit owned sub-layer fields, an
// explicit forward(x, B) producing logits [B, numClasses], and the standard
// collectParams/collectBuffers/setTraining trio. PyTorch counterpart mirrors
// this layer-for-layer (plain torch.nn, no torchvision).
//
// Architecture (3 Linear layers, no dropout for simplicity):
//   flatten [B,C,H,W] -> [B,inDim]
//   Linear(inDim, hidden) -> ReLU
//   Linear(hidden, hidden) -> ReLU
//   Linear(hidden, numClasses) -> logits [B, numClasses]
//
// inDim is the flattened image size (e.g. 3*32*32 = 3072 for CIFAR).

module BridgeMLP {
    public use Bridge;
    public use BridgeLayers;
    public use BridgeVision;
    public use BridgeZoo;
    public use BridgeLM;
    use CTypes;
    use List;
    use Math;

    // MLP: flatten -> 3 fully-connected layers with ReLU activations.
    // Linear layers have no buffers, so collectBuffers is a no-op.
    class MLP {
        var inDim: int;
        var hidden: int;
        var numClasses: int;
        var training: bool;
        var fc1: owned BridgeLinear;
        var fc2: owned BridgeLinear;
        var fc3: owned BridgeLinear;

        proc init(inDim: int, hidden: int = 512, numClasses: int = 10,
                  training: bool = true) {
            this.inDim = inDim;
            this.hidden = hidden;
            this.numClasses = numClasses;
            this.training = training;
            this.fc1 = new BridgeLinear(inDim, hidden);
            this.fc2 = new BridgeLinear(hidden, hidden);
            this.fc3 = new BridgeLinear(hidden, numClasses);
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var flat = flatten2dBT(x, B);
            var f1 = fc1.forward(flat.borrow());
            var r1 = reluBT(f1.borrow());
            var f2 = fc2.forward(r1.borrow());
            var r2 = reluBT(f2.borrow());
            return fc3.forward(r2.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            fc1.collectParams(into);
            fc2.collectParams(into);
            fc3.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) { }  // none
        proc setTraining(t: bool) { this.training = t; }
    }
}
