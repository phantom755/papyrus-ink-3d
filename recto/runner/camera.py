"""Numerical lift primitives, adapted under MIT from Yupeng Tang, 2026.
See ../licenses/LICENCE-Tang. Height solver, robust scaling and normal estimation
extracted from ink3d_lift.py at ed4f05e5336252f7810efc821ca03fab2d207175.
Batched CUDA eigensolves split large matrices into smaller groups.
"""
import math
import torch
import torch.nn.functional as F

def gauss1d(s, dev):
    r = max(1, int(3 * s + 0.5)); x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / s) ** 2); return k / k.sum()

def blur(v, s):                                                        # v (N,1,D,H,W)
    k = gauss1d(s, v.device); r = len(k) // 2
    for ax in (2, 3, 4):
        sh = [1, 1, 1, 1, 1]; sh[ax] = len(k); pad = [0] * 6; pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(sh))
    return v

def tensor_field(x, sig_grad, sig_int, ref=None):
    ref = x if ref is None else ref
    v = F.avg_pool3d(blur(x[None, None], sig_grad), 2)
    inside = (F.avg_pool3d((ref[None, None] > 0).float(), 2) > 0.99).float()
    inside = -F.max_pool3d(-inside, 5, 1, 2)                           # gradients at the masked border are not sheets
    g = []
    for ax in (2, 3, 4):
        pad = [0] * 6; pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = 1
        p = F.pad(v, pad, mode="replicate"); n = p.shape[ax]
        g.append((p.narrow(ax, 2, n - 2) - p.narrow(ax, 0, n - 2)) * inside)
    J = [F.avg_pool3d(g[a] * g[b], 2) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    J = [blur(j, sig_int / 4)[0, 0] for j in J]
    return torch.stack([torch.stack([J[0], J[3], J[4]], -1), torch.stack([J[3], J[1], J[5]], -1), torch.stack([J[4], J[5], J[2]], -1)], -2)

def sheet_normals(x, sig_grad=1.0, sig_int=4.0, m7=None, mix=0.5):
    """x (D,H,W) float, returns normals (3,d,h,w) in zyx and confidence (d,h,w) on the grid of 4-voxel cells. With a surface
    probability map m7 its structure tensor is mixed in (both trace-normalised by their crop median)."""
    if m7 is not None:
        A = tensor_field(x, sig_grad, sig_int); B = tensor_field(m7 * 255, sig_grad, sig_int, x)
        nrm = lambda T: T / T.diagonal(dim1=-2, dim2=-1).sum(-1).flatten()[::7].float().quantile(0.75).clamp_min(1e-6)
        M = (1 - mix) * nrm(A) + mix * nrm(B)
    else:
        M = tensor_field(x, sig_grad, sig_int)
    tr = M.diagonal(dim1=-2, dim2=-1).sum(-1); M = M / (tr[..., None, None] + 1e-6)
    if x.device.type == "cpu":
        ev, vec = torch.linalg.eigh(M.double().cpu())
    else:
        if not torch.isfinite(M).all():raise ValueError('non-finite tensor')
        try:
            vals, vecs = zip(*(torch.linalg.eigh(A) for A in M.reshape(-1,3,3).split(8192)))
            ev,vec = torch.cat(vals).reshape(M.shape[:-1]),torch.cat(vecs).reshape(M.shape)
        except RuntimeError:
            ev,vec = torch.linalg.eigh(M.cpu().double())
    n = vec[..., 2].float().to(x.device); ev = ev.float().to(x.device)
    conf = (ev[..., 2] - ev[..., 1]) * (tr > 0.02 * tr[tr > 0].median() if (tr > 0).any() else tr > 0)
    return n.permute(3, 0, 1, 2), conf

def fast_mad(x, valid, nb=2048):
    """robust_mad for the whole batch from one histogram (bins of 1/8 grey level)"""
    N = x.shape[0]; bw = 256 / nb; dev = x.device; idx = (x / bw).long().clamp(0, nb - 1) + nb * torch.arange(N, device=dev).view(-1, 1, 1, 1)
    h = torch.bincount(idx.flatten()[valid.flatten()], minlength=N * nb).view(N, nb).double(); n = h.sum(1, keepdim=True); c = h.cumsum(1)

    def qt(f):
        t = f * n; i = torch.searchsorted(c, t).clamp(max=nb - 1); p = c.gather(1, i) - h.gather(1, i); return (i + ((t - p) / h.gather(1, i).clamp_min(1)).clamp(0, 1)) * bw
    lo, hi, med = qt(.01), qt(.99), qt(.5); d = (((torch.arange(nb, device=dev) + .5) * bw)[None] - med).abs(); o = d.argsort(1)
    i = torch.searchsorted(h.gather(1, o).cumsum(1), .5 * n).clamp(max=nb - 1); mad = 1.4826 * d.gather(1, o).gather(1, i)
    lo, hi, med, mad = (t.float().view(N, 1, 1, 1) for t in (lo, hi, med, mad))
    y = torch.where(valid, (torch.minimum(torch.maximum(x, lo), hi) - med) / mad.clamp_min(1e-3), torch.zeros_like(x)); return y * (n.view(N, 1, 1, 1) >= 2000)

class Lift:
    @torch.no_grad()
    def heights(self, n, conf, u, v, w, size, m7=None, snap=1.0, reach=6):
        """height fields on a (v,u) grid of pitch `grid`; returns h (S,G,G) and the local normals' tilt at them."""
        G = self.tile // self.grid; a = (torch.arange(G, device=self.dev) + 0.5) * self.grid - self.tile / 2
        R = 0.5 * size * math.sqrt(3); s = torch.arange(-R, R, self.step, device=self.dev)
        half = size / 2 - 0.5
        ext = half * w.abs().sum(); s = s[(s >= -ext) & (s <= ext) & (s.abs() <= self.smax)]; S = len(s)
        nw = torch.einsum("azyx,a->zyx", n, w); sg = torch.where(nw < 0, -1.0, 1.0); nw = (nw * sg).clamp_min(0.25)
        slope = torch.stack([-torch.einsum("azyx,a->zyx", n, u) * sg / nw, -torch.einsum("azyx,a->zyx", n, v) * sg / nw, torch.ones_like(nw)])
        fld = torch.cat([slope * conf, ])[None]                         # confidence-weighted slopes, weight in channel 2
        fld = blur(fld.transpose(0, 1), self.smooth / 4).transpose(0, 1)
        V, U = torch.meshgrid(a, a, indexing="ij"); base = U[..., None] * u + V[..., None] * v                       # (G,G,3)

        def at(h):                                                      # (3,S,G,G) slope_u, slope_v, weight at the surfaces
            P = base[None] + h[..., None] * w; q = P / (size / 2)
            f = F.grid_sample(fld, q.flip(-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            return f[0] / f[2].clamp_min(1e-4), f[1] / f[2].clamp_min(1e-4), f[2]
        h = s[:, None, None].expand(S, G, G).clone(); c = G // 2; r2 = (U ** 2 + V ** 2); anchor = self.anch * torch.exp(-r2 / (2 * (2 * self.grid) ** 2))   # weak: it only fixes the free constant
        for it in range(self.iters):
            gu, gv, cw = at(h); cw = cw + 1e-3
            wu = 0.5 * (cw[:, :, 1:] + cw[:, :, :-1]); wv = 0.5 * (cw[:, 1:] + cw[:, :-1])
            bu = 0.5 * (gu[:, :, 1:] + gu[:, :, :-1]) * self.grid; bv = 0.5 * (gv[:, 1:] + gv[:, :-1]) * self.grid

            def A(t):
                du = wu * (t[:, :, 1:] - t[:, :, :-1]); dv = wv * (t[:, 1:] - t[:, :-1]); o = (anchor + data) * t
                o = o - F.pad(du, (0, 1)) + F.pad(du, (1, 0)) - F.pad(dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))
                # thin-plate term: keeps flat where the normals are missing
                for d in (1, 2):
                    k = t.narrow(d, 2, G - 2) - 2 * t.narrow(d, 1, G - 2) + t.narrow(d, 0, G - 2)
                    p = [0, 0, 0, 0]; i = 2 * (2 - d)
                    for off, m in ((0, 1.0), (1, -2.0), (2, 1.0)):
                        pp = list(p); pp[i] = off; pp[i + 1] = 2 - off; o = o + self.lam * m * F.pad(k, pp)
                return o
            data = torch.zeros_like(h); tgt = h
            if m7 is not None and it >= 2:                              # pull to the m7 ridge at the same phase as under the centre
                ds = torch.arange(-reach, reach + 1, device=self.dev).float(); P = base[None, None] + (h[None] + ds[:, None, None, None])[..., None] * w
                pr = F.grid_sample(m7[None, None], (P / (size / 2)).flip(-1).reshape(1, len(ds), S * G, G, 3), mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0].view(len(ds), S, G, G)
                q = pr.clamp_min(0) ** 2; m = q.sum(0); off = (q * ds[:, None, None, None]).sum(0) / m.clamp_min(1e-3); have = (m > 0.3).float()
                c0 = slice(c - 1, c + 1); a0 = (off * have)[:, c0, c0].sum((1, 2)) / have[:, c0, c0].sum((1, 2)).clamp_min(1); ok = (have[:, c0, c0].sum((1, 2)) >= 2) & (a0.abs() < reach - 2)
                data = snap * 0.05 * have * ok[:, None, None].float() * ((off - a0[:, None, None]).abs() < 4); tgt = h + off - a0[:, None, None]
            b = anchor * s[:, None, None] + data * tgt; tu, tv = wu * bu, wv * bv
            b = b - F.pad(tu, (0, 1)) + F.pad(tu, (1, 0)) - F.pad(tv, (0, 0, 0, 1)) + F.pad(tv, (0, 0, 1, 0))
            x = h.clone(); r = b - A(x); p = r.clone(); rs = (r * r).sum((1, 2), keepdim=True)
            for _ in range(self.cg):
                Ap = A(p); al = rs / (p * Ap).sum((1, 2), keepdim=True).clamp_min(1e-12); x = x + al * p; r = r - al * Ap
                rn = (r * r).sum((1, 2), keepdim=True); p = r + rn / rs.clamp_min(1e-12) * p; rs = rn
            h = 0.3 * h + 0.7 * x if it < self.iters - 1 else x
        h = torch.cummax(h, 0)[0] + 1e-3 * torch.arange(S, device=self.dev)[:, None, None]      # surfaces may touch, never cross
        return s, h
