"""ptssl_obj.py - self-supervised learning on LiDAR object crops, first-pass check (S-train).

    python p4/ptssl_obj.py --model point_bert    # point_bert pointgpt point_m2ae point_jepa strl
Pre-training: KITTI object crops of the train list (data/p4_obj.npz, 1024 points, unit sphere, labels unused).
Probe: frozen features -> linear classifier (class-balanced loss) on Car / Van / Truck / Pedestrian / Cyclist, balanced
accuracy on the val list. Reference: the same probe on the same architecture with random weights.
Pass: pre-training loss decreased and probe above the reference.
Backbone: 64 patches of 32 points (farthest point sampling + k nearest neighbours in plain PyTorch, no CUDA
extension), mini-PointNet patch embedding, Transformer dim 384, depth 12, 6 heads (the papers' ViT-S size).
Compact re-implementations from the papers, not the authors' code.
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed

NOTES = {
    "point_bert": "Point-BERT (Yu et al. 2022): discrete VAE tokeniser (first 20 % of the steps, 1024 codes; paper 8192), "
                  "then masked patches (25-45 %) predict the codes. Workshop: no point-patch mixing, no MoCo term",
    "pointgpt": "PointGPT-S (Chen et al. 2023): patches in Morton order, causal Transformer with dual masking (70 % of "
                "the preceding patches hidden at random), next patch predicted (Chamfer L2)",
    "point_m2ae": "Point-M2AE (Zhang et al. 2022): three scales (256 / 128 / 64 centres), mask of the coarsest scale (80 %) "
                  "back-projected to the finer ones, U-shaped decoder with skips. Workshop: dims 96 / 192 / 384, masked "
                  "tokens excluded by attention masks",
    "point_jepa": "Point-JEPA (Saito et al. 2024): greedy nearest-neighbour patch order, EMA target encoder (0.995 -> 1), "
                  "a narrow predictor regresses 4 target blocks from the context (smooth L1)",
    "strl": "STRL (Huang et al. 2021): BYOL between two views of one object. Workshop: synthetic views only (rotation, "
            "scale, jitter, crop, cut-out); the paper's temporal pairs are not available for these crops",
}
D, DEPTH, HEADS, G, K = 384, 12, 6, 64, 32


def gather(x, i):
    """x [B, N, C], i [B, ...] -> [B, ..., C]"""
    b = torch.arange(len(x), device=x.device).view(-1, *[1] * (i.dim() - 1))
    return x[b, i]


@torch.no_grad()
def fps(x, k):
    B, N, _ = x.shape
    idx = torch.zeros(B, k, dtype=torch.long, device=x.device)
    far = torch.randint(N, (B,), device=x.device)
    dist = torch.full((B, N), 1e9, device=x.device)
    b = torch.arange(B, device=x.device)
    for j in range(k):
        idx[:, j] = far
        dist = torch.minimum(dist, ((x - x[b, far][:, None]) ** 2).sum(-1))
        far = dist.argmax(1)
    return idx


def group(x, g=G, k=K):
    c = gather(x, fps(x, g))
    i = torch.cdist(c, x).topk(k, largest=False).indices
    return c, gather(x, i) - c[:, :, None]                                    # centres [B G 3], patches [B G K 3]


def chamfer(a, b):
    d = torch.cdist(a.float(), b.float()) ** 2
    return d.min(-1).values.mean(-1) + d.min(-2).values.mean(-1)


class Embed(nn.Module):
    def __init__(self, d=D, i=3):
        super().__init__()
        self.a = nn.Sequential(nn.Linear(i, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 256))
        self.b = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, d))

    def forward(self, p):
        h = self.a(p)
        return self.b(torch.cat([h, h.max(-2, keepdim=True).values.expand_as(h)], -1)).max(-2).values


def posmlp(d):
    return nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, d))


def blocks(n, d=D, h=HEADS):
    return nn.ModuleList([nn.TransformerEncoderLayer(d, h, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True)
                          for _ in range(n)])


class Enc(nn.Module):
    """single-scale encoder"""

    def __init__(self):
        super().__init__()
        self.embed, self.pos, self.blocks, self.norm = Embed(), posmlp(D), blocks(DEPTH), nn.LayerNorm(D)
        self.mask = nn.Parameter(torch.zeros(1, 1, D))

    def run(self, t, c, attn=None):
        p = self.pos(c)
        for b in self.blocks:
            t = b(t + p, src_mask=attn)
        return self.norm(t)

    def forward(self, x):
        c, p = group(x)
        return self.run(self.embed(p), c)

    def features(self, x):
        t = self(x)
        return torch.cat([t.mean(1), t.max(1).values], 1)


def morton(c):
    q = ((c - c.amin(1, keepdim=True)) / (c.amax(1, keepdim=True) - c.amin(1, keepdim=True) + 1e-6) * 1023).long()
    code = torch.zeros(q.shape[:2], dtype=torch.long, device=c.device)
    for b in range(10):
        for d in range(3):
            code |= ((q[..., d] >> b) & 1) << (3 * b + d)
    return code.argsort(1)


@torch.no_grad()
def greedy(c):
    """order: start at the point with the smallest coordinate sum, then always the nearest unused centre."""
    B, N, _ = c.shape
    d = torch.cdist(c, c)
    b, cur = torch.arange(B, device=c.device), c.sum(-1).argmin(1)
    used = torch.zeros(B, N, dtype=torch.bool, device=c.device)
    o = []
    for _ in range(N):
        o.append(cur)
        used[b, cur] = True
        cur = d[b, cur].masked_fill(used, 1e9).argmin(1)
    return torch.stack(o, 1)


def augment(x):
    """rotation about the vertical axis, scale, small shift"""
    a = torch.rand(len(x), device=x.device) * 2 * np.pi
    c, s, o, u = a.cos(), a.sin(), torch.zeros_like(a), torch.ones_like(a)
    R = torch.stack([c, -s, o, s, c, o, o, o, u], 1).view(-1, 3, 3)
    return x @ R * (0.8 + 0.4 * torch.rand(len(x), 1, 1, device=x.device)) + 0.1 * (torch.rand(len(x), 1, 3, device=x.device) - 0.5)


class PointBERT(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.enc, self.stage1, self.steps = Enc(), int(0.2 * steps), steps
        self.tok, self.code = nn.Sequential(Embed(256), nn.Linear(256, 1024)), nn.Embedding(1024, 256)
        self.dec = nn.Sequential(nn.Linear(256 + 3, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, K * 3))
        self.head = nn.Linear(D, 1024)

    def loss(self, x, step):
        c, p = group(x)
        if step < self.stage1:
            lo = self.tok(p)
            tau = max(0.0625, 1 - step / max(1, self.stage1))
            z = F.gumbel_softmax(lo.float(), tau) @ self.code.weight
            r = self.dec(torch.cat([z, c], -1)).view(*p.shape)
            q = lo.softmax(-1).mean((0, 1))
            kl = (q * (q * 1024 + 1e-8).log()).sum()
            return chamfer(r, p).mean() * 100 + 0.1 * kl, "loss_dvae"
        with torch.no_grad():
            y = self.tok(p).argmax(-1)
        m = torch.rand(len(x), G, device=x.device).argsort(1) < int(G * np.random.uniform(0.25, 0.45))
        t = torch.where(m[..., None], self.enc.mask, self.enc.embed(p))
        return F.cross_entropy(self.head(self.enc.run(t, c)[m]).float(), y[m]), "loss"


class PointGPT(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.enc, self.gen, self.dpos = Enc(), blocks(4), posmlp(D)
        self.sos, self.head = nn.Parameter(torch.zeros(1, 1, D)), nn.Linear(D, K * 3)

    def loss(self, x, step):
        c, p = group(x)
        o = morton(c)
        c, p = gather(c, o), gather(p, o)
        t = torch.cat([self.sos.expand(len(x), -1, -1), self.enc.embed(p)[:, :-1]], 1)
        cp = torch.cat([torch.zeros_like(c[:, :1]), c[:, :-1]], 1)
        causal = torch.ones(G, G, dtype=torch.bool, device=x.device).triu(1)
        dual = causal | ((torch.rand(G, G, device=x.device) < 0.7) & ~torch.eye(G, dtype=torch.bool, device=x.device))
        h = self.enc.run(t, cp, dual)
        d = torch.cat([c[:, :1], c[:, 1:] - c[:, :-1]], 1)                        # relative direction to the next patch
        for b in self.gen:
            h = b(h + self.dpos(d), src_mask=causal)
        return chamfer(self.head(h).view(*p.shape), p).mean() * 100, "loss"


class PointM2AE(nn.Module):
    DIMS, N, KS = (96, 192, 384), (256, 128, 64), (16, 8, 8)

    def __init__(self, steps):
        super().__init__()
        dm = self.DIMS
        self.embed = Embed(dm[0])
        self.merge = nn.ModuleList([Embed(dm[1], dm[0] + 3), Embed(dm[2], dm[1] + 3)])
        self.pos = nn.ModuleList([posmlp(d) for d in dm])
        self.enc_b = nn.ModuleList([blocks(5, d) for d in dm])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for d in dm])
        self.mask = nn.Parameter(torch.zeros(1, 1, dm[2]))
        self.dpos = nn.ModuleList([posmlp(dm[2]), posmlp(dm[1])])
        self.dec_b = nn.ModuleList([blocks(1, dm[2]), blocks(1, dm[1])])
        self.up = nn.Linear(dm[2], dm[1])
        self.skip = nn.Linear(dm[1], dm[1])
        self.head = nn.Linear(dm[1], self.KS[1] * 3)

    def pyramid(self, x):
        cs, pts, idx = [], x, []
        for n, k in zip(self.N, self.KS):
            c = gather(pts, fps(pts, n))
            i = torch.cdist(c, pts).topk(k, largest=False).indices
            cs.append(c)
            idx.append(i)
            pts = c
        return cs, idx

    def encode(self, x, cs, idx, vis=None):
        """vis: visibility of the coarsest centres; finer tokens are visible when their nearest coarse centre is."""
        v = [None] * 3
        if vis is not None:
            v[2] = vis
            v[1] = vis.gather(1, torch.cdist(cs[1], cs[2]).argmin(-1))
            v[0] = v[1].gather(1, torch.cdist(cs[0], cs[1]).argmin(-1))
        t = self.embed(gather(x, idx[0]) - cs[0][:, :, None])
        outs = []
        for s in range(3):
            if s:
                f = gather(t, idx[s]) if v[s - 1] is None else gather(t * v[s - 1][..., None], idx[s])
                t = self.merge[s - 1](torch.cat([f, gather(cs[s - 1], idx[s]) - cs[s][:, :, None]], -1))
            pad = None
            if v[s] is not None:
                pad = ~v[s]
                pad = pad & ~pad.all(1, keepdim=True)                                 # never mask a whole sample
            for b in self.enc_b[s]:
                t = b(t + self.pos[s](cs[s]), src_key_padding_mask=pad)
            outs.append(self.norm[s](t))
        return outs, v

    def loss(self, x, step):
        cs, idx = self.pyramid(x)
        vis = torch.rand(len(x), self.N[2], device=x.device).argsort(1) >= int(0.8 * self.N[2])
        o, v = self.encode(x, cs, idx, vis)
        t = torch.where(vis[..., None], o[2], self.mask)
        for b in self.dec_b[0]:
            t = b(t + self.dpos[0](cs[2]))
        d, i = torch.cdist(cs[1], cs[2]).topk(3, largest=False)
        w = 1 / (d + 1e-4)
        t = (gather(self.up(t), i) * (w / w.sum(-1, keepdim=True))[..., None]).sum(2)
        t = t + self.skip(o[1]) * v[1][..., None]
        for b in self.dec_b[1]:
            t = b(t + self.dpos[1](cs[1]))
        tgt = gather(cs[0], idx[1]) - cs[1][:, :, None]
        return (chamfer(self.head(t).view(*tgt.shape), tgt)[~v[1]]).mean() * 100, "loss"

    def features(self, x):
        o, _ = self.encode(x, *self.pyramid(x))
        return torch.cat([o[2].mean(1), o[2].max(1).values], 1)


class PointJEPA(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.enc, self.steps, P = Enc(), steps, 192
        self.tgt = copy.deepcopy(self.enc).requires_grad_(False)
        self.i, self.o = nn.Linear(D, P), nn.Linear(P, D)
        self.pos, self.pred, self.mask = posmlp(P), blocks(6, P, 6), nn.Parameter(torch.zeros(1, 1, P))

    def loss(self, x, step):
        c, p = group(x)
        o = greedy(c)
        c, p = gather(c, o), gather(p, o)
        with torch.no_grad():
            y = F.layer_norm(self.tgt.run(self.tgt.embed(p), c), (D,))
        n = int(G * np.random.uniform(0.15, 0.2))
        st = np.random.randint(0, G - n + 1, 4)
        used = np.zeros(G, bool)
        for s in st:
            used[s:s + n] = True
        ctx = np.where(~used)[0]
        ctx = torch.as_tensor(np.sort(np.random.choice(ctx, max(4, min(len(ctx), int(G * np.random.uniform(0.4, 0.75)))),
                                                       replace=len(ctx) < 4)), device=x.device)
        h = self.i(self.enc.run(self.enc.embed(p[:, ctx]), c[:, ctx]))
        loss = 0
        for s in st:
            z = torch.cat([h + self.pos(c[:, ctx]), self.mask + self.pos(c[:, s:s + n])], 1)
            for b in self.pred:
                z = b(z)
            loss = loss + F.smooth_l1_loss(self.o(z[:, -n:]).float(), y[:, s:s + n].float(), beta=2.0) / 4
        return loss, "loss"

    def after(self, step):
        m = 0.995 + 0.005 * step / self.steps
        with torch.no_grad():
            for t, s in zip(self.tgt.parameters(), self.enc.parameters()):
                t.mul_(m).add_(s, alpha=1 - m)


class STRL(nn.Module):
    def __init__(self, steps):
        super().__init__()
        def mlp(i): return nn.Sequential(nn.Linear(i, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Linear(1024, 256))  # noqa: E704
        self.enc, self.proj, self.pred = Enc(), mlp(2 * D), mlp(256)
        self.te, self.tp = (copy.deepcopy(k).requires_grad_(False) for k in (self.enc, self.proj))

    @staticmethod
    def view(x):
        x = augment(x)
        x = x + (0.01 * torch.randn_like(x)).clamp(-0.03, 0.03)
        b = torch.arange(len(x), device=x.device)
        d = torch.cdist(x[b, torch.randint(x.shape[1], (len(x),), device=x.device)][:, None], x)[:, 0]
        keep = d.topk(768, largest=False).indices                                                    # random crop
        x = gather(x, keep)
        d = torch.cdist(x[b, torch.randint(768, (len(x),), device=x.device)][:, None], x)[:, 0]
        return gather(x, d.topk(640).indices)                                                        # cut-out

    def loss(self, x, step):
        a, b = self.view(x), self.view(x)
        loss = 0
        for u, v in ((a, b), (b, a)):
            with torch.no_grad():
                t = self.tp(self.te.features(v))
            loss = loss + 2 - 2 * F.cosine_similarity(self.pred(self.proj(self.enc.features(u))).float(), t.float()).mean()
        return loss, "loss"

    def after(self, step):
        with torch.no_grad():
            for t, s in ((self.te, self.enc), (self.tp, self.proj)):
                for q, p in zip(t.parameters(), s.parameters()):
                    q.mul_(0.996).add_(p, alpha=0.004)


NETS = {"point_bert": PointBERT, "pointgpt": PointGPT, "point_m2ae": PointM2AE, "point_jepa": PointJEPA, "strl": STRL}


def probe(net, d, dev, amp):
    enc = net if hasattr(net, "features") else net.enc
    enc.eval()
    f = {}
    torch.manual_seed(0)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
        for s in ("train", "val"):
            x = d[f"x_{s}"]
            f[s] = torch.cat([enc.features(x[i:i + 256]).float() for i in range(0, len(x), 256)])
    mu, sd = f["train"].mean(0), f["train"].std(0) + 1e-6
    a, b = (f["train"] - mu) / sd, (f["val"] - mu) / sd
    y, yv = d["y_train"], d["y_val"]
    n = int(max(y.max(), yv.max())) + 1
    w = len(y) / (n * torch.bincount(y, minlength=n).clamp_min(1).float())
    lin = nn.Linear(a.shape[1], n).to(dev)
    opt = torch.optim.Adam(lin.parameters(), 1e-2, weight_decay=1e-4)
    for _ in range(300):
        loss = F.cross_entropy(lin(a), y, weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    p = lin(b).argmax(1)
    net.train()
    return float(np.mean([(p[yv == c] == c).float().mean().item() for c in range(n) if (yv == c).any()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-min", type=float, default=240)
    a = ap.parse_args()
    run = make_run(f"pt4_{a.model}", "P4_SSL3D", "S-train", a.max_min)

    def go():
        s = seed()
        rng = np.random.default_rng(s)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp = dev.type == "cuda"
        z = np.load(DATA / "p4_obj.npz")
        d = {k: torch.from_numpy(z[k]).to(dev) for k in z.files}
        d["y_train"], d["y_val"] = d["y_train"].long(), d["y_val"].long()
        net = NETS[a.model](a.steps).to(dev)
        ref = probe(net, d, dev, amp)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], 5e-4, weight_decay=0.05)
        warm = max(1, a.steps // 20)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / warm, 0.5 * (1 + np.cos(np.pi * i / a.steps)) + 1e-3))
        for step in range(a.steps):
            x = d["x_train"][torch.from_numpy(rng.integers(len(d["x_train"]), size=a.bs)).to(dev)]
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                loss, key = net.loss(x if a.model == "strl" else augment(x), step)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10)
            opt.step()
            sch.step()
            if hasattr(net, "after"):
                net.after(step)
            if step % 50 == 0:
                run.log(step, **{key: loss.item()})
            if run.out_of_time():
                run.log(step, stopped="time cap")
                break
        val = probe(net, d, dev, amp)
        conv = loss_decreased(run)
        ok = conv and val > ref
        return finish(run, "pass" if ok else "fail", "converged, above the random-weight reference" if ok else
                      ("no loss decrease" if not conv else "not above the random-weight reference"),
                      "linear probe balanced accuracy (5 KITTI object classes)", round(val, 4), round(ref, 4),
                      f"{NOTES[a.model]}; {step + 1} steps, batch {a.bs}, {len(d['x_train'])} train objects{gpu_note()}")
    guarded(run, NOTES[a.model], go)


if __name__ == "__main__":
    main()
