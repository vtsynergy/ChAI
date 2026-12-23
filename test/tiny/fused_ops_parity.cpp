// Op-level parity and micro-timing for the fused ops.
// Calls the bridge entry points with fused kernels on and off (off = the unfused
// ATen chain, for example at::batch_norm [-> add] -> relu, or relu(x + bias)) on
// the same inputs and compares outputs, every gradient and the running statistics.
// Build/run: see benchmarks/scaling/sbatch_fusion_dev.sh.
#include <bridge.h>
#include <torch/torch.h>
#include <torch/cuda.h>
#include <array>
#include <chrono>
#include <string>
#include <cmath>
#include <cstdio>

bridge_tensor_t torch_to_bridge(at::Tensor tensor);
at::Tensor& bridge_to_torch(bridge_tensor_t& bt);

static bridge_tensor_t H(const at::Tensor& t) {
    if (!t.defined()) { bridge_tensor_t n; n.impl = nullptr; n.was_freed = false; return n; }
    return torch_to_bridge(t);
}
static at::Tensor TT(bridge_tensor_t b) { return bridge_to_torch(b); }  // wrap a returned handle
static at::Tensor leaf(const at::Tensor& t) { return t.defined() ? t.clone().requires_grad_(true) : t; }
static at::Tensor G(const at::Tensor& t) { return t.defined() ? t.grad() : at::Tensor(); }

struct Out { std::vector<at::Tensor> v; };

static Out run_bn(bool fused, const at::Tensor& x0, const at::Tensor& r0, const at::Tensor& w0,
                  const at::Tensor& b0, const at::Tensor& rm0, const at::Tensor& rv0, const at::Tensor& gy) {
    bridge_set_fused_ops_enabled(fused);
    auto x = leaf(x0), r = leaf(r0), w = leaf(w0), b = leaf(b0);
    auto rm = rm0.clone(), rv = rv0.clone();
    auto yb = bridge_fused_bn_relu(H(x), H(r), H(w), H(b), H(rm), H(rv), true, 0.1, 1e-5);
    at::Tensor y = bridge_to_torch(yb);
    y.backward(gy);
    return {{y.detach(), G(x), G(r), G(w), G(b), rm, rv}};
}

static Out run_bias(bool fused, const at::Tensor& x0, const at::Tensor& b0, const at::Tensor& gy) {
    bridge_set_fused_ops_enabled(fused);
    auto x = leaf(x0), b = leaf(b0);
    auto yb = bridge_fused_bias_relu(H(x), H(b));
    at::Tensor y = bridge_to_torch(yb);
    y.backward(gy);
    return {{y.detach(), G(x), G(b)}};
}

// Max-pool, linear, LayerNorm, DenseNet and Inception ops
// Name of y's autograd node, plus the node behind it when y is a view/reshape.
static std::string fn_name(const at::Tensor& y) {
    if (!y.grad_fn()) return "none";
    std::string n = y.grad_fn()->name();
    for (const auto& e : y.grad_fn()->next_edges())
        if (e.function) n += "<-" + e.function->name();
    return n;
}
static int g_fail = 0;
static void expect_fused(bool fused, const at::Tensor& y, const char* fn, const char* tag) {
    if (fused && fn_name(y).find(fn) == std::string::npos) {
        std::printf("  FAIL %s: fused path NOT taken (grad_fn=%s)\n", tag, fn_name(y).c_str());
        ++g_fail;
    }
}

static Out run_pool(bool fused, const at::Tensor& x0, const at::Tensor& b0, int k, int s, int p,
                    const at::Tensor& gy, const char* tag) {
    bridge_set_fused_ops_enabled(fused);
    auto x = leaf(x0), b = leaf(b0);
    auto yb = b0.defined() ? bridge_bias_relu_max_pool2d(H(x), H(b), k, s, p)
                           : bridge_max_pool2d_fused(H(x), k, s, p);
    at::Tensor y = bridge_to_torch(yb);
    expect_fused(fused, y, b0.defined() ? "BiasReluMaxPool" : "MaxPool", tag);
    y.backward(gy);
    return {{y.detach(), G(x), G(b)}};
}

static Out run_linrelu(bool fused, const at::Tensor& x0, const at::Tensor& w0, const at::Tensor& b0,
                       const at::Tensor& gy, const char* tag) {
    bridge_set_fused_ops_enabled(fused);
    auto x = leaf(x0), w = leaf(w0), b = leaf(b0);
    auto yb = bridge_linear_relu(H(x), H(w), H(b));
    at::Tensor y = bridge_to_torch(yb);
    expect_fused(fused, y, "FusedBiasRelu", tag);
    y.backward(gy);
    return {{y.detach(), G(x), G(w), G(b)}};
}

// Residual add + LayerNorm: (s, y) = (x + (d [+ b]), LN(s)); backward from gy
// (and gs on s when given; undefined gs == s unused, as at the end of a stack).
static Out run_addln(bool fused, const at::Tensor& x0, const at::Tensor& d0, const at::Tensor& b0,
                     const at::Tensor& g0, const at::Tensor& be0, const at::Tensor& gy, const at::Tensor& gs,
                     const char* tag) {
    bridge_set_fused_ops_enabled(fused);
    auto x = leaf(x0), d = leaf(d0), b = leaf(b0), g = leaf(g0), be = leaf(be0);
    bridge_tensor_t sh;
    auto yb = bridge_add_layer_norm(H(x), H(d), H(b), H(g), H(be), 1e-5, &sh);
    at::Tensor y = bridge_to_torch(yb), s = bridge_to_torch(sh);
    expect_fused(fused, y, "AddLn", tag);
    if (gs.defined()) torch::autograd::backward({y, s}, {gy, gs});
    else y.backward(gy);
    return {{s.detach(), y.detach(), G(x), G(d), G(b), G(g), G(be)}};
}

// DenseNet layer: y = cat(x, conv(relu(bn(x)))); the concatenation's x-gradient
// goes to the BN (side input slot) instead of an autograd add.
static Out run_dense(bool fused, const at::Tensor& x0, const at::Tensor& W0, const at::Tensor& g0,
                     const at::Tensor& b0, const at::Tensor& gy, const char* tag) {
    bridge_set_fused_ops_enabled(fused);
    auto x = leaf(x0), W = leaf(W0), g = leaf(g0), b = leaf(b0);
    auto rm = torch::zeros_like(g0), rv = torch::ones_like(g0);
    auto r = bridge_fused_bn_relu(H(x), H(at::Tensor()), H(g), H(b), H(rm), H(rv), true, 0.1, 1e-5);
    at::Tensor c = at::convolution(TT(r), W, c10::nullopt, {1, 1}, {1, 1}, {1, 1}, false, {0, 0}, 1);
    at::Tensor y = TT(bridge_cat_side(H(x), H(c)));
    expect_fused(fused, y, "DenseCat", tag);
    y.backward(gy);
    return {{y.detach(), G(x), G(W), G(g), G(b), rm, rv}};
}
// Self-attention q/k/v projections of one input (QkvFn): bias in the GEMMs,
// one accumulated input gradient, one kernel for the three bias gradients.
static Out run_qkv(bool fused, const at::Tensor& x0, const std::vector<at::Tensor>& W0,
                   const std::vector<at::Tensor>& B0, const std::vector<at::Tensor>& gy, const char* tag) {
    bridge_set_fused_ops_enabled(fused);
    auto x = leaf(x0);
    std::vector<at::Tensor> W, Bs;
    for (int i = 0; i < 3; ++i) { W.push_back(leaf(W0[i])); Bs.push_back(leaf(B0[i])); }
    bridge_tensor_t o[3];
    bridge_qkv_proj(H(x), H(W[0]), H(W[1]), H(W[2]), H(Bs[0]), H(Bs[1]), H(Bs[2]), &o[0], &o[1], &o[2]);
    std::vector<at::Tensor> y{TT(o[0]), TT(o[1]), TT(o[2])};
    expect_fused(fused, y[0], "Qkv", tag);
    torch::autograd::backward(y, gy);
    return {{y[0].detach(), y[1].detach(), y[2].detach(), G(x), G(W[0]), G(W[1]), G(W[2]),
             G(Bs[0]), G(Bs[1]), G(Bs[2])}};
}
static Out run_avg2(bool fused, const at::Tensor& x0, const at::Tensor& gy, const char* tag) {
    bridge_set_fused_ops_enabled(fused);
    auto x = leaf(x0);
    at::Tensor y = TT(bridge_avg_pool2x2(H(x)));
    expect_fused(fused, y, "AvgPool2", tag);
    y.backward(gy);
    return {{y.detach(), G(x)}};
}

struct Incep { at::Tensor x; std::vector<at::Tensor> W, Gm, Bt, RM, RV; };
static Out run_incep(bool fused, const Incep& in, const at::Tensor& gy, const char* tag) {
    bridge_set_fused_ops_enabled(fused);
    auto x = leaf(in.x);
    std::vector<at::Tensor> W, Gm, Bt, RM, RV;
    std::vector<bridge_tensor_t> hw, hg, hb, hm, hv;
    for (int k = 0; k < 6; ++k) {
        W.push_back(leaf(in.W[k])); Gm.push_back(leaf(in.Gm[k])); Bt.push_back(leaf(in.Bt[k]));
        RM.push_back(in.RM[k].clone()); RV.push_back(in.RV[k].clone());
        hw.push_back(H(W[k])); hg.push_back(H(Gm[k])); hb.push_back(H(Bt[k]));
        hm.push_back(H(RM[k])); hv.push_back(H(RV[k]));
    }
    auto yb = bridge_inception_fused(H(x), hw.data(), hg.data(), hb.data(), hm.data(), hv.data(), true, 0.1, 1e-5);
    at::Tensor y = bridge_to_torch(yb);
    expect_fused(fused, y, "Inception", tag);
    y.backward(gy);
    Out o; o.v.push_back(y.detach()); o.v.push_back(G(x));
    for (int k = 0; k < 6; ++k) o.v.push_back(G(W[k]));
    for (int k = 0; k < 6; ++k) o.v.push_back(G(Gm[k]));
    for (int k = 0; k < 6; ++k) o.v.push_back(G(Bt[k]));
    for (int k = 0; k < 6; ++k) { o.v.push_back(RM[k]); o.v.push_back(RV[k]); }
    return o;
}
static Incep make_incep(int64_t N, int64_t Cin, int64_t Hs, const int64_t c[6], const at::TensorOptions& o) {
    // c = {c1, c2a, c2b, c3a, c3b, c4}; kernels 1, 1, 3, 1, 5, 1
    const int64_t ks[6] = {1, 1, 3, 1, 5, 1};
    const int64_t ins[6] = {Cin, Cin, c[1], Cin, c[3], Cin};
    Incep in;
    in.x = (torch::randn({N, Cin, Hs, Hs}, o) + 0.3).contiguous(at::MemoryFormat::ChannelsLast);
    for (int k = 0; k < 6; ++k) {
        in.W.push_back((torch::randn({c[k], ins[k], ks[k], ks[k]}, o) / std::sqrt((double)(ins[k] * ks[k] * ks[k])))
                           .contiguous(at::MemoryFormat::ChannelsLast));
        in.Gm.push_back(torch::rand({c[k]}, o) + 0.5); in.Bt.push_back(torch::randn({c[k]}, o) * 0.1);
        in.RM.push_back(torch::randn({c[k]}, o) * 0.1); in.RV.push_back(torch::rand({c[k]}, o) + 0.5);
    }
    return in;
}
// Residual chain with side gradients
// stem y0 = relu(bn(x)); block A (identity skip) y1 = relu(bn(conv_side(y0)) + y0);
// block B (downsample) y2 = relu(bn2(conv_side(y1, s2)) + bn3(conv(y1, 1x1 s2))),
// the tail as one bridge_fused_bn2_add_relu.
// *grad_y0 receives the norm of the gradient autograd delivers to y0: on the
// fused path it excludes the conv_side part (summed inside the stem's backward).
struct ResIn { at::Tensor x, W1, W2, Wd; std::vector<at::Tensor> Gm, Bt; };
static ResIn make_res(int64_t N, int64_t C, int64_t C2, int64_t Hs, bool cl, const at::TensorOptions& o) {
    const auto fmt = cl ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;
    ResIn r;
    r.x  = torch::randn({N, C, Hs, Hs}, o).contiguous(fmt);
    r.W1 = (torch::randn({C, C, 3, 3}, o) / std::sqrt(9.0 * C)).contiguous(fmt);
    r.W2 = (torch::randn({C2, C, 3, 3}, o) / std::sqrt(9.0 * C)).contiguous(fmt);
    r.Wd = (torch::randn({C2, C, 1, 1}, o) / std::sqrt((double)C)).contiguous(fmt);
    for (int64_t c : {C, C, C2, C2}) { r.Gm.push_back(torch::rand({c}, o) + 0.5); r.Bt.push_back(torch::randn({c}, o) * 0.1); }
    return r;
}
static Out run_res(bool fused, const ResIn& in, const at::Tensor& gy, const char* tag, double* grad_y0) {
    bridge_set_fused_ops_enabled(fused);
    auto x = leaf(in.x), W1 = leaf(in.W1), W2 = leaf(in.W2), Wd = leaf(in.Wd);
    std::vector<at::Tensor> g, b, rm, rv;
    for (int k = 0; k < 4; ++k) {
        g.push_back(leaf(in.Gm[k])); b.push_back(leaf(in.Bt[k]));
        rm.push_back(torch::zeros_like(in.Gm[k])); rv.push_back(torch::ones_like(in.Gm[k]));
    }
    auto bn = [&](const at::Tensor& z, const at::Tensor& r, int k) {
        return TT(bridge_fused_bn_relu(H(z), H(r), H(g[k]), H(b[k]), H(rm[k]), H(rv[k]), true, 0.1, 1e-5));
    };
    at::Tensor y0 = bn(x, at::Tensor(), 0);
    y0.register_hook([grad_y0](const at::TensorBase& gr) { *grad_y0 = at::Tensor(gr).norm().item<double>(); });
    at::Tensor z1 = TT(bridge_conv2d_side(H(y0), H(W1), 1, 1));
    at::Tensor y1 = bn(z1, y0, 1);
    at::Tensor z2 = TT(bridge_conv2d_side(H(y1), H(W2), 2, 1));
    at::Tensor d = at::convolution(y1, Wd, c10::nullopt, {2, 2}, {0, 0}, {1, 1}, false, {0, 0}, 1);
    at::Tensor y2 = TT(bridge_fused_bn2_add_relu(H(z2), H(g[2]), H(b[2]), H(rm[2]), H(rv[2]),
                                                              H(d), H(g[3]), H(b[3]), H(rm[3]), H(rv[3]), true, 0.1, 1e-5));
    expect_fused(fused, z1, "ConvSideFn", tag);
    expect_fused(fused, z2, "ConvSideFn", tag);
    expect_fused(fused, y2, "FusedBn2AddRelu", tag);
    y2.backward(gy);
    return {{y2.detach(), G(x), G(W1), G(W2), G(Wd), G(g[0]), G(b[0]), G(g[1]), G(b[1]), G(g[2]), G(b[2]),
             G(g[3]), G(b[3]), rm[2], rv[2], rm[3], rv[3]}};
}

static void cmp(const char* tag, const Out& a, const Out& ref, const char* const* names, double tol = 2e-4) {
    for (size_t i = 0; i < ref.v.size(); ++i) {
        if (!ref.v[i].defined()) continue;
        const auto& r = ref.v[i];
        const auto& f = a.v[i];
        if (!f.defined()) { std::printf("  FAIL %s %s: fused result missing\n", tag, names[i]); ++g_fail; continue; }
        const double scale = r.abs().max().item<double>() + 1e-12;
        const double err = (f - r).abs().max().item<double>();
        const double rel = err / scale;
        const bool ok = rel < tol && std::isfinite(err);
        if (!ok) ++g_fail;
        std::printf("  %s %-26s %-6s max|d|=%.3e  rel=%.3e\n", ok ? "ok  " : "FAIL", tag, names[i], err, rel);
    }
}

template <class F>
static double time_us(F f, int iters = 50) {
    for (int i = 0; i < 10; ++i) f();
    torch::cuda::synchronize();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) f();
    torch::cuda::synchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
}

int main() {
    TORCH_CHECK(torch::cuda::is_available(), "need CUDA");
    TORCH_CHECK(bridge_fused_ops_available(), "bridge built WITHOUT fused CUDA ops");
    torch::manual_seed(0);
    auto o = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat);
    const char* bn_names[] = {"y", "dx", "dres", "dgamma", "dbeta", "run_mean", "run_var"};
    const char* bias_names[] = {"y", "dx", "dbias"};

    struct Shape { int64_t N, C, H, W; };
    const Shape shapes[] = {{8, 64, 16, 16}, {4, 10, 7, 7}, {128, 256, 4, 4},
                            {16, 512, 1, 1}, {128, 64, 32, 32}, {3, 6, 5, 3}};
    std::printf("== parity: fused vs unfused ATen chain ==\n");
    for (const auto& s : shapes) {
        for (int cl = 0; cl < 2; ++cl) {
            const auto fmt = cl ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;
            // non-zero mean + non-unit scale so the stats path is exercised
            auto x = (torch::randn({s.N, s.C, s.H, s.W}, o) * 2.0 + 0.7).contiguous(fmt);
            auto r = torch::randn({s.N, s.C, s.H, s.W}, o).contiguous(fmt);
            // upstream grad in the other layout, to exercise the re-layout
            auto gy = torch::randn({s.N, s.C, s.H, s.W}, o)
                          .contiguous(cl ? at::MemoryFormat::Contiguous : at::MemoryFormat::ChannelsLast);
            auto w = torch::rand({s.C}, o) + 0.5, b = torch::randn({s.C}, o);
            auto rm = torch::randn({s.C}, o) * 0.1, rv = torch::rand({s.C}, o) + 0.5;
            char tag[96];
            for (int res = 0; res < 2; ++res) {
                std::snprintf(tag, sizeof tag, "bn%s %ldx%ldx%ldx%ld %s", res ? "+add" : "",
                              (long)s.N, (long)s.C, (long)s.H, (long)s.W, cl ? "NHWC" : "NCHW");
                auto rr = res ? r : at::Tensor();
                cmp(tag, run_bn(true, x, rr, w, b, rm, rv, gy), run_bn(false, x, rr, w, b, rm, rv, gy), bn_names);
            }
            std::snprintf(tag, sizeof tag, "bias %ldx%ldx%ldx%ld %s",
                          (long)s.N, (long)s.C, (long)s.H, (long)s.W, cl ? "NHWC" : "NCHW");
            cmp(tag, run_bias(true, x, b, gy), run_bias(false, x, b, gy), bias_names);
        }
    }

    std::printf("\n== micro-timing: fwd+bwd per op, us (unfused -> fused) ==\n");
    const Shape tshapes[] = {{128, 64, 32, 32}, {128, 256, 32, 32}, {128, 128, 16, 16},
                             {128, 512, 8, 8}, {128, 2048, 4, 4}};
    for (const auto& s : tshapes) {
        for (int cl = 0; cl < 2; ++cl) {
            const auto fmt = cl ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;
            auto x = torch::randn({s.N, s.C, s.H, s.W}, o).contiguous(fmt).requires_grad_(true);
            auto r = torch::randn({s.N, s.C, s.H, s.W}, o).contiguous(fmt).requires_grad_(true);
            auto gy = torch::randn({s.N, s.C, s.H, s.W}, o).contiguous(fmt);
            auto w = (torch::rand({s.C}, o) + 0.5).requires_grad_(true);
            auto b = torch::randn({s.C}, o).requires_grad_(true);
            auto rm = torch::zeros({s.C}, o), rv = torch::ones({s.C}, o);
            auto clear = [&] { for (auto* t : {&x, &r, &w, &b}) t->mutable_grad() = at::Tensor(); };
            auto bnrelu = [&](bool res) {
                clear();
                auto yb = bridge_fused_bn_relu(H(x), res ? H(r) : H(at::Tensor()), H(w), H(b), H(rm), H(rv), true, 0.1, 1e-5);
                bridge_to_torch(yb).backward(gy);
                free_bridge_tensor(yb);
            };
            auto biasrelu = [&]() {
                clear();
                auto yb = bridge_fused_bias_relu(H(x), H(b));
                bridge_to_torch(yb).backward(gy);
                free_bridge_tensor(yb);
            };
            double t[3][2];
            for (int f = 0; f < 2; ++f) {
                bridge_set_fused_ops_enabled(f);
                t[0][f] = time_us([&] { bnrelu(false); });
                t[1][f] = time_us([&] { bnrelu(true); });
                t[2][f] = time_us(biasrelu);
            }
            std::printf("  %4ldx%4ldx%2ldx%2ld %s  bn+relu %7.1f -> %7.1f (%.2fx)  bn+add+relu %7.1f -> %7.1f (%.2fx)  bias+relu %7.1f -> %7.1f (%.2fx)\n",
                        (long)s.N, (long)s.C, (long)s.H, (long)s.W, cl ? "NHWC" : "NCHW",
                        t[0][0], t[0][1], t[0][0] / t[0][1], t[1][0], t[1][1], t[1][0] / t[1][1],
                        t[2][0], t[2][1], t[2][0] / t[2][1]);
        }
    }
    // Max-pool, linear, LayerNorm, DenseNet, Inception: parity
    std::printf("\n== parity: max-pool / bias+ReLU+max-pool (NHWC) ==\n");
    const char* pool_names[] = {"y", "dx", "dbias"};
    struct PoolCase { int64_t N, C, H; int k, s, p; };
    const PoolCase pcs[] = {{8, 64, 55, 3, 2, 0}, {8, 192, 16, 3, 1, 1}, {4, 10, 9, 3, 2, 1},
                            {8, 64, 32, 2, 2, 0}, {3, 6, 7, 3, 2, 0}};
    for (const auto& pc : pcs) {
        auto x = torch::randn({pc.N, pc.C, pc.H, pc.H}, o).contiguous(at::MemoryFormat::ChannelsLast);
        auto b = torch::randn({pc.C}, o) * 0.5;
        const int64_t OH = (pc.H + 2 * pc.p - pc.k) / pc.s + 1;
        auto gy = torch::randn({pc.N, pc.C, OH, OH}, o).contiguous(at::MemoryFormat::ChannelsLast);
        char tag[96];
        std::snprintf(tag, sizeof tag, "pool %ldx%ldx%ld k%ds%dp%d", (long)pc.N, (long)pc.C, (long)pc.H, pc.k, pc.s, pc.p);
        cmp(tag, run_pool(true, x, at::Tensor(), pc.k, pc.s, pc.p, gy, tag),
                 run_pool(false, x, at::Tensor(), pc.k, pc.s, pc.p, gy, tag), pool_names);
        std::snprintf(tag, sizeof tag, "biasrelupool %ldx%ldx%ld k%ds%dp%d", (long)pc.N, (long)pc.C, (long)pc.H, pc.k, pc.s, pc.p);
        cmp(tag, run_pool(true, x, b, pc.k, pc.s, pc.p, gy, tag), run_pool(false, x, b, pc.k, pc.s, pc.p, gy, tag), pool_names);
    }

    std::printf("\n== parity: linear + ReLU ==\n");
    const char* lin_names[] = {"y", "dx", "dw", "db"};
    for (auto dims : {std::array<int64_t, 3>{128, 9216, 4096}, std::array<int64_t, 3>{16, 37, 10}}) {
        auto x = torch::randn({dims[0], dims[1]}, o), w = torch::randn({dims[2], dims[1]}, o) / std::sqrt((double)dims[1]);
        auto b = torch::randn({dims[2]}, o) * 0.1, gy = torch::randn({dims[0], dims[2]}, o);
        char tag[96];
        std::snprintf(tag, sizeof tag, "linrelu %ldx%ld->%ld", (long)dims[0], (long)dims[1], (long)dims[2]);
        cmp(tag, run_linrelu(true, x, w, b, gy, tag), run_linrelu(false, x, w, b, gy, tag), lin_names, 1e-4);
    }
    // 3-D input (transformer FFN: [B, L, D] -> [B, L, F]); TF32 off: both paths
    // must use the same GEMM precision for a 1e-4 comparison.
    at::globalContext().setAllowTF32CuBLAS(false);
    for (auto dims : {std::array<int64_t, 4>{16, 256, 512, 2048}, std::array<int64_t, 4>{3, 7, 36, 20}}) {
        auto x = torch::randn({dims[0], dims[1], dims[2]}, o), w = torch::randn({dims[3], dims[2]}, o) / std::sqrt((double)dims[2]);
        auto b = torch::randn({dims[3]}, o) * 0.1, gy = torch::randn({dims[0], dims[1], dims[3]}, o);
        char tag[96];
        std::snprintf(tag, sizeof tag, "linrelu3d %ldx%ldx%ld->%ld", (long)dims[0], (long)dims[1], (long)dims[2], (long)dims[3]);
        cmp(tag, run_linrelu(true, x, w, b, gy, tag), run_linrelu(false, x, w, b, gy, tag), lin_names, 1e-4);
    }

    std::printf("\n== parity: residual add + LayerNorm ==\n");
    const char* ln_names[] = {"s", "y", "dx", "dd", "dbias", "dgamma", "dbeta"};
    struct LnCase { int64_t R, D; bool bias, gs, affine; };
    for (const LnCase& c : {LnCase{4096, 512, true, true, true}, LnCase{4096, 256, true, false, true},
                            LnCase{4096, 256, false, true, true}, LnCase{300, 96, true, true, true},
                            LnCase{257, 1024, true, true, true}, LnCase{33, 36, true, true, false},
                            LnCase{5, 4, false, false, true}}) {
        auto x = torch::randn({c.R, c.D}, o);
        auto d = torch::randn_like(x) * 0.5, gy = torch::randn_like(x);
        auto gs = c.gs ? torch::randn_like(x) : at::Tensor();
        auto b = c.bias ? torch::randn({c.D}, o) * 0.1 : at::Tensor();
        auto g = c.affine ? 1.0 + 0.1 * torch::randn({c.D}, o) : at::Tensor();
        auto be = c.affine ? 0.1 * torch::randn({c.D}, o) : at::Tensor();
        char tag[96];
        std::snprintf(tag, sizeof tag, "addln %ldx%ld%s%s%s", (long)c.R, (long)c.D, c.bias ? " +b" : "",
                      c.gs ? " +gs" : "", c.affine ? "" : " noaff");
        cmp(tag, run_addln(true, x, d, b, g, be, gy, gs, tag), run_addln(false, x, d, b, g, be, gy, gs, tag), ln_names, 1e-4);
    }
    const char* qkv_names[] = {"q", "k", "v", "dx", "dWq", "dWk", "dWv", "dbq", "dbk", "dbv"};
    for (auto d : {std::array<int64_t, 3>{16, 256, 512}, std::array<int64_t, 3>{3, 7, 20}}) {
        auto x = torch::randn({d[0], d[1], d[2]}, o);
        std::vector<at::Tensor> W, Bv, gy;
        for (int i = 0; i < 3; ++i) {
            W.push_back(torch::randn({d[2], d[2]}, o) / std::sqrt((double)d[2]));
            Bv.push_back(0.1 * torch::randn({d[2]}, o));
            gy.push_back(torch::randn({d[0], d[1], d[2]}, o));
        }
        char tag[96];
        std::snprintf(tag, sizeof tag, "qkv %ldx%ldx%ld", (long)d[0], (long)d[1], (long)d[2]);
        cmp(tag, run_qkv(true, x, W, Bv, gy, tag), run_qkv(false, x, W, Bv, gy, tag), qkv_names, 1e-4);
    }
    at::globalContext().setAllowTF32CuBLAS(true);

    std::printf("\n== parity: DenseNet layer (BN side input) + 2x2 avg pool (cuDNN TF32 off) ==\n");
    at::globalContext().setAllowTF32CuDNN(false);
    const char* dn_names[] = {"y", "dx", "dW", "dgamma", "dbeta", "run_mean", "run_var"};
    const auto CLf = at::MemoryFormat::ChannelsLast;
    for (auto d : {std::array<int64_t, 4>{8, 96, 32, 16}, std::array<int64_t, 4>{4, 36, 12, 7}}) {
        const int64_t N = d[0], C = d[1], K = d[2], S = d[3];
        auto x = torch::randn({N, C, S, S}, o).contiguous(CLf);
        auto W = (torch::randn({K, C, 3, 3}, o) / std::sqrt(9.0 * C)).contiguous(CLf);
        auto g = 1.0 + 0.1 * torch::randn({C}, o), b = 0.1 * torch::randn({C}, o);
        auto gy = torch::randn({N, C + K, S, S}, o).contiguous(CLf);
        char tag[96];
        std::snprintf(tag, sizeof tag, "dense %ldx%ld+%ld %ldx%ld", (long)N, (long)C, (long)K, (long)S, (long)S);
        cmp(tag, run_dense(true, x, W, g, b, gy, tag), run_dense(false, x, W, g, b, gy, tag), dn_names, 1e-4);
    }
    const char* av_names[] = {"y", "dx"};
    for (auto d : {std::array<int64_t, 3>{128, 128, 32}, std::array<int64_t, 3>{3, 12, 6}}) {
        auto x = torch::randn({d[0], d[1], d[2], d[2]}, o).contiguous(CLf);
        auto gy = torch::randn({d[0], d[1], d[2] / 2, d[2] / 2}, o).contiguous(CLf);
        char tag[96];
        std::snprintf(tag, sizeof tag, "avgpool2 %ldx%ldx%ld", (long)d[0], (long)d[1], (long)d[2]);
        cmp(tag, run_avg2(true, x, gy, tag), run_avg2(false, x, gy, tag), av_names, 1e-6);
    }
    at::globalContext().setAllowTF32CuDNN(true);

    std::printf("\n== parity: fused Inception block (cuDNN TF32 off for this check) ==\n");
    at::globalContext().setAllowTF32CuDNN(false);
    const char* inc_names[] = {"y", "dx", "dW1", "dW2a", "dW2b", "dW3a", "dW3b", "dW4",
                               "dg1", "dg2a", "dg2b", "dg3a", "dg3b", "dg4", "db1", "db2a", "db2b", "db3a", "db3b", "db4",
                               "rm1", "rv1", "rm2a", "rv2a", "rm2b", "rv2b", "rm3a", "rv3a", "rm3b", "rv3b", "rm4", "rv4"};
    {
        const int64_t c3a[6] = {64, 96, 128, 16, 32, 32};   // GoogLeNet inception3a
        const int64_t codd[6] = {6, 5, 7, 3, 9, 10};        // unaligned windows -> scalar paths
        struct IC { int64_t N, Cin, Hs; const int64_t* c; const char* name; };
        const IC ics[] = {{8, 192, 16, c3a, "inception3a 8x192x16"}, {4, 13, 7, codd, "inception-odd 4x13x7"}};
        for (const auto& ic : ics) {
            auto in = make_incep(ic.N, ic.Cin, ic.Hs, ic.c, o);
            const int64_t Ct = ic.c[0] + ic.c[2] + ic.c[4] + ic.c[5];
            auto gy = torch::randn({ic.N, Ct, ic.Hs, ic.Hs}, o).contiguous(at::MemoryFormat::ChannelsLast);
            cmp(ic.name, run_incep(true, in, gy, ic.name), run_incep(false, in, gy, ic.name), inc_names, 1e-3);
        }
    }
    at::globalContext().setAllowTF32CuDNN(true);

    std::printf("\n== parity: residual chain with side gradients (cuDNN TF32 off for this check) ==\n");
    at::globalContext().setAllowTF32CuDNN(false);
    {
        const char* res_names[] = {"y", "dx", "dW1", "dW2", "dWd", "dg0", "db0", "dg1", "db1", "dg2", "db2",
                                   "dg3", "db3", "rm2", "rv2", "rm3", "rv3"};
        struct RC { int64_t N, C, C2, Hs; bool cl; const char* name; };
        const RC rcs[] = {{8, 32, 64, 16, true, "res-chain 8x32->64x16 NHWC"},
                          {4, 6, 10, 9, true, "res-chain-odd 4x6->10x9 NHWC"},
                          {4, 16, 32, 12, false, "res-chain 4x16->32x12 NCHW"}};
        for (const auto& rc : rcs) {
            auto in = make_res(rc.N, rc.C, rc.C2, rc.Hs, rc.cl, o);
            const int64_t Ho = (rc.Hs - 1) / 2 + 1;
            auto gy = torch::randn({rc.N, rc.C2, Ho, Ho}, o)
                          .contiguous(rc.cl ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous);
            double hf = 0, hu = 0;
            cmp(rc.name, run_res(true, in, gy, rc.name, &hf), run_res(false, in, gy, rc.name, &hu), res_names, 1e-3);
            // The fused path must route the conv part around autograd.
            const bool routed = std::fabs(hf - hu) > 1e-3 * hu;
            if (!routed) ++g_fail;
            std::printf("  %s %-26s side path taken (|grad y0| autograd: fused %.4e vs unfused %.4e)\n",
                        routed ? "ok  " : "FAIL", rc.name, hf, hu);
        }
    }
    at::globalContext().setAllowTF32CuDNN(true);

    // Max-pool, linear, LayerNorm, DenseNet, Inception: timing
    std::printf("\n== micro-timing (fwd+bwd, us, unfused -> fused) ==\n");
    auto timed = [&](const char* tag, auto run) {
        double t[2];
        for (int f = 0; f < 2; ++f) { bridge_set_fused_ops_enabled(f); t[f] = time_us(run); }
        std::printf("  %-44s %9.1f -> %9.1f  (%.2fx)\n", tag, t[0], t[1], t[0] / t[1]);
    };
    {
        auto x = torch::randn({128, 480, 16, 16}, o).contiguous(at::MemoryFormat::ChannelsLast).requires_grad_(true);
        auto gy = torch::randn({128, 480, 16, 16}, o).contiguous(at::MemoryFormat::ChannelsLast);
        timed("maxpool 128x480x16x16 k3s1p1", [&] { x.mutable_grad() = at::Tensor();
            auto yb = bridge_max_pool2d_fused(H(x), 3, 1, 1); bridge_to_torch(yb).backward(gy); free_bridge_tensor(yb); });
        auto x2 = torch::randn({128, 192, 32, 32}, o).contiguous(at::MemoryFormat::ChannelsLast).requires_grad_(true);
        auto gy2 = torch::randn({128, 192, 16, 16}, o).contiguous(at::MemoryFormat::ChannelsLast);
        timed("maxpool 128x192x32x32 k3s2p1", [&] { x2.mutable_grad() = at::Tensor();
            auto yb = bridge_max_pool2d_fused(H(x2), 3, 2, 1); bridge_to_torch(yb).backward(gy2); free_bridge_tensor(yb); });
        auto z = torch::randn({128, 64, 55, 55}, o).contiguous(at::MemoryFormat::ChannelsLast).requires_grad_(true);
        auto bz = torch::randn({64}, o).requires_grad_(true);
        auto gz = torch::randn({128, 64, 27, 27}, o).contiguous(at::MemoryFormat::ChannelsLast);
        timed("bias+relu+maxpool 128x64x55x55 k3s2 (AlexNet c1)", [&] { z.mutable_grad() = at::Tensor(); bz.mutable_grad() = at::Tensor();
            auto yb = bridge_bias_relu_max_pool2d(H(z), H(bz), 3, 2, 0); bridge_to_torch(yb).backward(gz); free_bridge_tensor(yb); });
        auto xl = torch::randn({128, 9216}, o).requires_grad_(true);
        auto wl = (torch::randn({4096, 9216}, o) * 0.01).requires_grad_(true), bl = torch::randn({4096}, o).requires_grad_(true);
        auto gl = torch::randn({128, 4096}, o);
        timed("linear+relu 128x9216->4096 (AlexNet fc1)", [&] { for (auto* t : {&xl, &wl, &bl}) t->mutable_grad() = at::Tensor();
            auto yb = bridge_linear_relu(H(xl), H(wl), H(bl)); bridge_to_torch(yb).backward(gl); free_bridge_tensor(yb); });
        auto xt = torch::randn({16, 256, 512}, o).requires_grad_(true);
        auto wt = (torch::randn({2048, 512}, o) * 0.04).requires_grad_(true), bt = torch::randn({2048}, o).requires_grad_(true);
        auto gt = torch::randn({16, 256, 2048}, o);
        timed("linear+relu 16x256x512->2048 (GPT FFN1)", [&] { for (auto* q : {&xt, &wt, &bt}) q->mutable_grad() = at::Tensor();
            auto yb = bridge_linear_relu(H(xt), H(wt), H(bt)); bridge_to_torch(yb).backward(gt); free_bridge_tensor(yb); });
        auto xa = torch::randn({16, 256, 512}, o).requires_grad_(true), da = torch::randn({16, 256, 512}, o).requires_grad_(true);
        auto ba = torch::randn({512}, o).requires_grad_(true), ga = torch::ones({512}, o).requires_grad_(true);
        auto bea = torch::zeros({512}, o).requires_grad_(true);
        auto gya = torch::randn({16, 256, 512}, o), gsa = torch::randn({16, 256, 512}, o);
        timed("add+bias+LN 4096x512, grad on s and y (GPT)", [&] {
            for (auto* q : {&xa, &da, &ba, &ga, &bea}) q->mutable_grad() = at::Tensor();
            bridge_tensor_t sh;
            auto yb = bridge_add_layer_norm(H(xa), H(da), H(ba), H(ga), H(bea), 1e-5, &sh);
            torch::autograd::backward({bridge_to_torch(yb), bridge_to_torch(sh)}, {gya, gsa});
            free_bridge_tensor(yb); free_bridge_tensor(sh); });
        auto xq = torch::randn({16, 256, 512}, o).requires_grad_(true);
        std::vector<at::Tensor> Wq3, Bq3, Gq3;
        for (int i = 0; i < 3; ++i) { Wq3.push_back((torch::randn({512, 512}, o) * 0.04).requires_grad_(true));
                                      Bq3.push_back(torch::zeros({512}, o).requires_grad_(true));
                                      Gq3.push_back(torch::randn({16, 256, 512}, o)); }
        timed("q/k/v projections 4096x512 (GPT layer)", [&] {
            xq.mutable_grad() = at::Tensor();
            for (int i = 0; i < 3; ++i) { Wq3[i].mutable_grad() = at::Tensor(); Bq3[i].mutable_grad() = at::Tensor(); }
            bridge_tensor_t q3[3];
            bridge_qkv_proj(H(xq), H(Wq3[0]), H(Wq3[1]), H(Wq3[2]), H(Bq3[0]), H(Bq3[1]), H(Bq3[2]), &q3[0], &q3[1], &q3[2]);
            torch::autograd::backward({TT(q3[0]), TT(q3[1]), TT(q3[2])}, Gq3);
            for (auto& h : q3) free_bridge_tensor(h); });
        auto xp = torch::randn({128, 128, 32, 32}, o).contiguous(at::MemoryFormat::ChannelsLast).requires_grad_(true);
        auto gp = torch::randn({128, 128, 16, 16}, o).contiguous(at::MemoryFormat::ChannelsLast);
        timed("avgpool 2x2 128x128x32x32 (DenseNet transition 1)", [&] { xp.mutable_grad() = at::Tensor();
            auto yb = bridge_avg_pool2x2(H(xp)); bridge_to_torch(yb).backward(gp); free_bridge_tensor(yb); });
        const int64_t c3a[6] = {64, 96, 128, 16, 32, 32};
        auto in = make_incep(128, 192, 16, c3a, o);
        for (auto* t : {&in.x}) t->requires_grad_(true);
        for (int k = 0; k < 6; ++k) { in.W[k].requires_grad_(true); in.Gm[k].requires_grad_(true); in.Bt[k].requires_grad_(true); }
        auto gi = torch::randn({128, 256, 16, 16}, o).contiguous(at::MemoryFormat::ChannelsLast);
        std::vector<bridge_tensor_t> hw, hg, hb, hm, hv;
        for (int k = 0; k < 6; ++k) { hw.push_back(H(in.W[k])); hg.push_back(H(in.Gm[k])); hb.push_back(H(in.Bt[k]));
                                      hm.push_back(H(in.RM[k])); hv.push_back(H(in.RV[k])); }
        timed("inception3a block 128x192x16x16", [&] {
            in.x.mutable_grad() = at::Tensor();
            for (int k = 0; k < 6; ++k) { in.W[k].mutable_grad() = at::Tensor(); in.Gm[k].mutable_grad() = at::Tensor(); in.Bt[k].mutable_grad() = at::Tensor(); }
            auto yb = bridge_inception_fused(H(in.x), hw.data(), hg.data(), hb.data(), hm.data(), hv.data(), true, 0.1, 1e-5);
            bridge_to_torch(yb).backward(gi); free_bridge_tensor(yb); });
    }

    {   // ResNet-50 layer1-sized chain (CIFAR, b128): stem + 2 blocks
        auto in = make_res(128, 256, 512, 32, true, o);
        for (auto* t : {&in.x, &in.W1, &in.W2, &in.Wd}) t->requires_grad_(true);
        for (int k = 0; k < 4; ++k) { in.Gm[k].requires_grad_(true); in.Bt[k].requires_grad_(true); }
        auto gy = torch::randn({128, 512, 16, 16}, o).contiguous(at::MemoryFormat::ChannelsLast);
        std::vector<at::Tensor> rm, rv;
        for (int k = 0; k < 4; ++k) { rm.push_back(torch::zeros_like(in.Gm[k])); rv.push_back(torch::ones_like(in.Gm[k])); }
        timed("res chain 128x256x32 (stem + 2 blocks)", [&] {
            for (auto* t : {&in.x, &in.W1, &in.W2, &in.Wd}) t->mutable_grad() = at::Tensor();
            for (int k = 0; k < 4; ++k) { in.Gm[k].mutable_grad() = at::Tensor(); in.Bt[k].mutable_grad() = at::Tensor(); }
            std::vector<bridge_tensor_t> hs;   // freed below: handles pin activations
            auto h = [&](const at::Tensor& t) { hs.push_back(H(t)); return hs.back(); };
            auto out = [&](bridge_tensor_t bt) { hs.push_back(bt); return at::Tensor(bridge_to_torch(bt)); };
            auto bn = [&](const at::Tensor& z, const at::Tensor& r, int k) {
                return out(bridge_fused_bn_relu(h(z), h(r), h(in.Gm[k]), h(in.Bt[k]), h(rm[k]), h(rv[k]), true, 0.1, 1e-5)); };
            at::Tensor y0 = bn(in.x, at::Tensor(), 0);
            at::Tensor y1 = bn(out(bridge_conv2d_side(h(y0), h(in.W1), 1, 1)), y0, 1);
            at::Tensor z2 = out(bridge_conv2d_side(h(y1), h(in.W2), 2, 1));
            at::Tensor d = at::convolution(y1, in.Wd, c10::nullopt, {2, 2}, {0, 0}, {1, 1}, false, {0, 0}, 1);
            at::Tensor y2 = out(bridge_fused_bn2_add_relu(h(z2), h(in.Gm[2]), h(in.Bt[2]), h(rm[2]), h(rv[2]),
                                h(d), h(in.Gm[3]), h(in.Bt[3]), h(rm[3]), h(rv[3]), true, 0.1, 1e-5));
            y2.backward(gy);
            for (auto& bt : hs) if (bt.impl) free_bridge_tensor(bt); });
    }

    std::printf("\n%s (%d failures)\n", g_fail ? "PARITY FAILED" : "PARITY PASSED", g_fail);
    return g_fail ? 1 : 0;
}
