import json
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from models.encdec import Decoder, Encoder


def load_partition_from_file(path: str) -> List[List[int]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["partSeg"]


def default_t2m_part_seg() -> List[List[int]]:
    def values_term(i):
        i -= 1
        return [4 + i * 3, 4 + i * 3 + 1, 4 + i * 3 + 2] \
            + [4 + 63 + i * 6 + k for k in range(6)] \
            + [4 + 63 + 126 + (i + 1) * 3 + k for k in range(3)]

    return [
        [0, 1, 2, 3, 4 + 63 + 126, 4 + 63 + 126 + 1, 4 + 63 + 126 + 2],
        [x for i in [3, 6, 9, 12, 15] for x in values_term(i)],
        [x for i in [13, 16, 18, 20] for x in values_term(i)],
        [x for i in [14, 17, 19, 21] for x in values_term(i)],
        [x for i in [1, 4, 7, 10] for x in values_term(i)] + [259, 260],
        [x for i in [2, 5, 8, 11] for x in values_term(i)] + [261, 262],
    ]


class PartVAE_263(nn.Module):
    """
    Part-aware continuous VAE for HumanML3D-style motion features.

    Input/Output:
      - x: (B, T, C)
      - x_out: (B, T, C)

    Architecture:
      - one temporal encoder per body part
      - Gaussian posterior heads per part: mu/logvar
      - one full-body decoder over concatenated part latents
    """

    def __init__(
        self,
        args,
        latent_dim: int = 128,
        encoder_emb_width: int = 128,
        down_t: int = 2,
        stride_t: int = 2,
        width: int = 512,
        depth: int = 3,
        dilation_growth_rate: int = 3,
        activation: str = "relu",
        norm: Optional[str] = None,
        kl_reduction: str = "sum",
    ):
        super().__init__()
        self.dataname = args.dataname
        self.output_dim = 251 if args.dataname == "kit" else 263
        self.latent_dim = latent_dim
        self.encoder_emb_width = encoder_emb_width
        self.kl_reduction = kl_reduction

        partition_file = getattr(args, "partition_file", None)
        if partition_file:
            self.partSeg = load_partition_from_file(partition_file)
        else:
            if self.output_dim != 263:
                raise ValueError("Default PartVAE partition is defined for t2m/HumanML3D only; pass --partition-file for other feature layouts.")
            self.partSeg = default_t2m_part_seg()
        self.num_parts = len(self.partSeg)
        self._validate_part_seg(self.partSeg, self.output_dim)

        self.limb_encoders = nn.ModuleList([
            Encoder(
                len(part),
                encoder_emb_width,
                down_t,
                stride_t,
                width,
                depth,
                dilation_growth_rate,
                activation=activation,
                norm=norm,
            )
            for part in self.partSeg
        ])
        self.mu_heads = nn.ModuleList([nn.Conv1d(encoder_emb_width, latent_dim, 1) for _ in self.partSeg])
        self.logvar_heads = nn.ModuleList([nn.Conv1d(encoder_emb_width, latent_dim, 1) for _ in self.partSeg])

        self.decoder = Decoder(
            self.output_dim,
            latent_dim * self.num_parts,
            down_t,
            stride_t,
            width,
            depth,
            dilation_growth_rate,
            activation=activation,
            norm=norm,
        )

    @staticmethod
    def _validate_part_seg(part_seg: Sequence[Sequence[int]], output_dim: int) -> None:
        if not part_seg:
            raise ValueError("partSeg must contain at least one part")
        for part_id, part in enumerate(part_seg):
            if not part:
                raise ValueError(f"partSeg[{part_id}] is empty")
            bad = [idx for idx in part if idx < 0 or idx >= output_dim]
            if bad:
                raise ValueError(f"partSeg[{part_id}] has indices outside [0, {output_dim}): {bad[:8]}")

    @staticmethod
    def preprocess(x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 1).float()

    @staticmethod
    def postprocess(x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 1)

    @staticmethod
    def _match_time(x: torch.Tensor, target_t: int) -> torch.Tensor:
        if x.shape[1] == target_t:
            return x
        if x.shape[1] > target_t:
            return x[:, :target_t]
        pad_t = target_t - x.shape[1]
        tail = x[:, -1:].expand(-1, pad_t, -1)
        return torch.cat([x, tail], dim=1)

    def _encode_stats(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        x_in_t = self.preprocess(x).permute(0, 2, 1).contiguous()
        mus, logvars = [], []
        for part_id, part in enumerate(self.partSeg):
            x_part = x_in_t[:, :, part].permute(0, 2, 1).contiguous()
            h = self.limb_encoders[part_id](x_part)
            mu = self.mu_heads[part_id](h)
            logvar = self.logvar_heads[part_id](h).clamp(min=-30.0, max=20.0)
            mus.append(mu)
            logvars.append(logvar)
        return mus, logvars

    @staticmethod
    def _reparameterize(mu: torch.Tensor, logvar: torch.Tensor, sample: bool) -> torch.Tensor:
        if not sample:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _kl_loss(self, mus: Sequence[torch.Tensor], logvars: Sequence[torch.Tensor]) -> torch.Tensor:
        kl_terms = []
        for mu, logvar in zip(mus, logvars):
            kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
            if self.kl_reduction == "mean":
                kl_terms.append(kl.mean())
            elif self.kl_reduction == "sum":
                kl_terms.append(kl.sum(dim=1).mean())
            else:
                raise ValueError(f"Unknown kl_reduction: {self.kl_reduction}")
        return torch.stack(kl_terms).mean()

    def _latent_std(self, logvars: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.stack([torch.exp(0.5 * logvar).mean() for logvar in logvars]).mean()

    def encode(self, x: torch.Tensor, sample: bool = False, return_stats: bool = False):
        mus, logvars = self._encode_stats(x)
        zs = [self._reparameterize(mu, logvar, sample=sample) for mu, logvar in zip(mus, logvars)]
        z = torch.stack([part_z.permute(0, 2, 1).contiguous() for part_z in zs], dim=2)
        if not return_stats:
            return z
        mu = torch.stack([part_mu.permute(0, 2, 1).contiguous() for part_mu in mus], dim=2)
        logvar = torch.stack([part_logvar.permute(0, 2, 1).contiguous() for part_logvar in logvars], dim=2)
        return z, mu, logvar

    def decode(self, z: torch.Tensor, target_t: Optional[int] = None) -> torch.Tensor:
        if z.ndim == 4:
            bsz, t_latent, num_parts, latent_dim = z.shape
            if num_parts != self.num_parts or latent_dim != self.latent_dim:
                raise ValueError(f"Expected latent shape (B,T,{self.num_parts},{self.latent_dim}), got {tuple(z.shape)}")
            z = z.permute(0, 2, 3, 1).contiguous().view(bsz, num_parts * latent_dim, t_latent)
        elif z.ndim != 3:
            raise ValueError(f"Expected latent with 3 or 4 dims, got {tuple(z.shape)}")

        x_decoder = self.decoder(z)
        x_out = self.postprocess(x_decoder)
        if target_t is not None:
            x_out = self._match_time(x_out, target_t)
        return x_out

    def forward(self, x: torch.Tensor):
        mus, logvars = self._encode_stats(x)
        sample = self.training
        zs = [self._reparameterize(mu, logvar, sample=sample) for mu, logvar in zip(mus, logvars)]
        z_all = torch.cat(zs, dim=1)
        x_out = self.decode(z_all, target_t=x.shape[1])
        kl_loss = self._kl_loss(mus, logvars)
        latent_std = self._latent_std(logvars)
        return x_out, kl_loss, latent_std

    def sample_prior(self, batch_size: int, latent_steps: int, device: Optional[torch.device] = None) -> torch.Tensor:
        if device is None:
            device = next(self.parameters()).device
        z = torch.randn(batch_size, latent_steps, self.num_parts, self.latent_dim, device=device)
        return self.decode(z)

    def forward_decoder(self, z: torch.Tensor, target_t: Optional[int] = None) -> torch.Tensor:
        return self.decode(z, target_t=target_t)


class HumanPartVAE(nn.Module):
    def __init__(
        self,
        args,
        latent_dim: int = 128,
        encoder_emb_width: int = 128,
        down_t: int = 2,
        stride_t: int = 2,
        width: int = 512,
        depth: int = 3,
        dilation_growth_rate: int = 3,
        activation: str = "relu",
        norm: Optional[str] = None,
        kl_reduction: str = "sum",
    ):
        super().__init__()
        self.partvae = PartVAE_263(
            args,
            latent_dim=latent_dim,
            encoder_emb_width=encoder_emb_width,
            down_t=down_t,
            stride_t=stride_t,
            width=width,
            depth=depth,
            dilation_growth_rate=dilation_growth_rate,
            activation=activation,
            norm=norm,
            kl_reduction=kl_reduction,
        )

    def forward(self, x: torch.Tensor, type: str = "full", **kwargs):
        if type == "full":
            return self.partvae(x)
        if type == "encode":
            return self.partvae.encode(x, **kwargs)
        if type == "decode":
            return self.partvae.decode(x, **kwargs)
        raise ValueError(f'Unknown "{type}" type')

    def encode(self, x: torch.Tensor, sample: bool = False, return_stats: bool = False):
        return self.partvae.encode(x, sample=sample, return_stats=return_stats)

    def decode(self, z: torch.Tensor, target_t: Optional[int] = None):
        return self.partvae.decode(z, target_t=target_t)

    def sample_prior(self, batch_size: int, latent_steps: int, device: Optional[torch.device] = None):
        return self.partvae.sample_prior(batch_size, latent_steps, device=device)
