import torch
import torch.nn as nn
import math

# This module actully not been used.
class FeatureAdaptor(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = None):
        super().__init__()
        if out_dim is None:
            out_dim = in_dim
        self.ln = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
# In the paper, it names Subspace Interaction-base anomaly detector!
class IntraTokenAttentionDiscriminator(nn.Module):
    def __init__(
        self,
        in_dim: int = 768,
        num_subspaces: int = 12,
        hidden_dim: int = None,
        negative_slope: float = 0.2
    ):
        super().__init__()
        assert in_dim % num_subspaces == 0, f"in_dim ({in_dim}) must be divisible by num_subspaces ({num_subspaces})"
        self.in_dim = in_dim
        self.num_subspaces = num_subspaces
        self.subspace_dim = in_dim // num_subspaces
        self.attn_dim = self.subspace_dim
        self.W_q = nn.Linear(self.subspace_dim, self.attn_dim, bias=False)
        self.W_k = nn.Linear(self.subspace_dim, self.attn_dim, bias=False)
        self.W_v = nn.Linear(self.subspace_dim, self.attn_dim, bias=False)
        if hidden_dim is None:
            hidden_dim = num_subspaces * self.attn_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=negative_slope),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D = x.shape
        if self.num_subspaces == 1:
            return self.mlp(x).squeeze(-1)
        x_reshaped = x.view(B, self.num_subspaces, self.subspace_dim)
        Q = self.W_q(x_reshaped)
        K = self.W_k(x_reshaped)
        V = self.W_v(x_reshaped)
        scale = math.sqrt(self.attn_dim)
        attn_scores = torch.bmm(Q, K.transpose(1, 2)) / scale
        attn_weights = torch.softmax(attn_scores, dim=-1)
        H = torch.bmm(attn_weights, V)
        H_flattened = H.view(B, self.num_subspaces * self.attn_dim)
        score = self.mlp(H_flattened)
        return score.squeeze(-1)
class SimpleTokenModel(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        adaptor_out_dim: int = None,
        d_hidden: int = None,
        num_subspaces: int = 12
    ):
        super().__init__()
        self.adaptor = FeatureAdaptor(emb_dim, adaptor_out_dim)
        d_in = adaptor_out_dim if adaptor_out_dim is not None else emb_dim
        self.discriminator = IntraTokenAttentionDiscriminator(
            in_dim=d_in,
            num_subspaces=num_subspaces,
            hidden_dim=d_hidden
        )
    def forward(self, q: torch.Tensor) -> torch.Tensor:
        q = self.adaptor(q)
        s = self.discriminator(q)
        return s
    def score(self, q: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            q = self.adaptor(q)
            s = self.discriminator(q)
            return s
    # In the paper, it names Hard Pseudo-Anomaly Generation!
    def generate_anomaly_features(
        self,
        z: torch.Tensor,
        repulsion_scale: float,
        anomaly_ratio: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, D = z.size()
        if B <= 1:
            return z, torch.empty(0, dtype=torch.long, device=z.device)
        device = z.device
        center = z.mean(dim=0, keepdim=True)
        num_anomaly = max(1, int(B * anomaly_ratio))
        anomaly_idx = torch.randperm(B, device=device)[:num_anomaly]
        z_final = z.clone()
        diffs = z.unsqueeze(1) - z.unsqueeze(0)
        d2 = (diffs * diffs).sum(dim=-1) + 1e-12
        eye = torch.eye(B, device=device)
        d2 = d2 + eye * 1e12
        k = int(min(5, max(1, B - 1)))
        nn_idx = torch.topk(d2, k=k, dim=1, largest=False).indices
        nn_vecs = z[nn_idx]
        rep_vec = (z.unsqueeze(1) - nn_vecs).sum(dim=1)
        rep_dir = rep_vec / (rep_vec.norm(dim=1, keepdim=True) + 1e-8)
        mean_nn_dist = torch.sqrt(torch.gather(d2, 1, nn_idx).mean(dim=1, keepdim=True))
        step = repulsion_scale * mean_nn_dist[anomaly_idx]
        z_pushed = z[anomaly_idx] + rep_dir[anomaly_idx] * step
        orig_center_dist = (z[anomaly_idx] - center).norm(dim=1, keepdim=True)
        zp_centered = z_pushed - center
        zp_unit = zp_centered / (zp_centered.norm(dim=1, keepdim=True) + 1e-8)
        z_proj = center + zp_unit * orig_center_dist
        mean_center_dist = (z - center).norm(dim=1, keepdim=True).mean(dim=0, keepdim=True)
        target_scale = mean_center_dist / (orig_center_dist.mean(dim=0, keepdim=True) + 1e-8)
        cur = (z_proj - center).norm(dim=1, keepdim=True)
        target = orig_center_dist * target_scale
        z_final[anomaly_idx] = center + (z_proj - center) * (target / (cur + 1e-8))
        return z_final, anomaly_idx
    # In the paper, it names Probabilistic Boundary Loss!
    def compute_deviation_loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
        ref_size: int,
        mu: float,
        sigma: float,
        conf_margin: float,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        device = scores.device
        dtype = scores.dtype
        ref_size = max(1, int(ref_size))
        ref = torch.randn(ref_size, device=device, dtype=dtype)
        ref = ref * float(sigma) + float(mu)
        ref_mean = ref.mean()
        ref_std = ref.std(unbiased=False).clamp_min(eps)
        dev = (scores - ref_mean) / (ref_std + eps)
        labels = labels.float()
        margin = torch.as_tensor(conf_margin, device=device, dtype=dtype)
        inlier_loss = torch.abs(dev)
        outlier_loss = torch.relu(margin - dev)
        return ((1 - labels) * inlier_loss + labels * outlier_loss).mean()
    def train_step(
        self,
        q: torch.Tensor,
        repulsion_scale: float,
        anomaly_ratio: float,
        optimizer: torch.optim.Optimizer,
        dev_ref_size: int,
        dev_conf_margin: float,
        dev_ref_mu: float,
        dev_ref_sigma: float,
    ) -> torch.Tensor:
        z = self.adaptor(q)
        z_neg, anomaly_idx = self.generate_anomaly_features(z, repulsion_scale, anomaly_ratio)
        s_pos = self.discriminator(z)
        scores = s_pos
        labels = torch.zeros_like(s_pos)
        if anomaly_idx.numel() > 0:
            s_neg = self.discriminator(z_neg[anomaly_idx])
            scores = torch.cat([scores, s_neg], dim=0)
            labels = torch.cat([labels, torch.ones_like(s_neg)], dim=0)
        loss = self.compute_deviation_loss(
            scores,
            labels,
            ref_size=dev_ref_size,
            mu=dev_ref_mu,
            sigma=dev_ref_sigma,
            conf_margin=dev_conf_margin,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.detach()