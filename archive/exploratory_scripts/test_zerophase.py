import copy
import math
import torch
import torch.nn as nn
from torch import optim

from ts_benchmark.baselines.xPatch.xPatch import xPatch, MODEL_HYPER_PARAMS
from ts_benchmark.baselines.utils import EMA


class ZeroPhaseEMA(nn.Module):
    """
    Bidirectional Zero-Phase Exponential Moving Average (filtfilt style)
    Eliminates phase lag completely (net delay = 0 steps).
    """
    def __init__(self, alpha):
        super().__init__()
        self.ema = EMA(alpha)

    def forward(self, x):
        fwd = self.ema(x)
        rev = torch.flip(fwd, dims=[1])
        rev_filt = self.ema(rev)
        return torch.flip(rev_filt, dims=[1])


class ZeroPhaseDECOMP(nn.Module):
    def __init__(self, alpha):
        super().__init__()
        self.ma = ZeroPhaseEMA(alpha)

    def forward(self, x):
        moving_average = self.ma(x)
        res = x - moving_average
        return res, moving_average


class ZeroPhaseArctanDBLoss(nn.Module):
    def __init__(self, alpha=0.08, beta="auto", horizon=96):
        super().__init__()
        self.decomp = ZeroPhaseDECOMP(alpha)
        self.beta = beta
        self.is_auto = (beta == "auto" or beta is None)
        self.register_buffer("running_beta", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("num_batches", torch.tensor(0, dtype=torch.long))

        # Safe time-decay ratio from 1.0 down to ~0.5
        i = torch.arange(1, horizon + 1, dtype=torch.float32)
        ratio_values = 1.0 - (torch.atan(i) / (math.pi / 2)) * 0.5
        self.register_buffer("ratio", ratio_values.view(1, -1, 1))

    def forward(self, pred, target):
        r = self.ratio.to(device=pred.device, dtype=pred.dtype)

        # Zero-phase decomposition with 0 phase delay
        pred_season, pred_trend = self.decomp(pred)
        target_season, target_trend = self.decomp(target)

        if self.is_auto:
            var_season = torch.var(target_season)
            var_trend = torch.var(target_trend)
            curr_beta = (var_trend / (var_trend + var_season + 1e-8)).detach()
            if self.training:
                if self.num_batches == 0:
                    self.running_beta.copy_(curr_beta)
                else:
                    self.running_beta.copy_(0.95 * self.running_beta + 0.05 * curr_beta)
                self.num_batches += 1
            beta = self.running_beta
        else:
            beta = float(self.beta)

        season_loss = torch.atan(r * (pred_season - target_season) ** 2).mean()
        trend_loss = torch.atan(r * (pred_trend - target_trend) ** 2).mean()

        return beta * season_loss + (1.0 - beta) * trend_loss


class xPatch_ZeroPhase(xPatch):
    """
    xPatch variant using Zero-Phase ArctanDBLoss for standalone validation.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @property
    def model_name(self):
        return "xPatch_ZeroPhase"

    def _init_criterion_and_optimizer(self):
        alpha = getattr(self.config, "alpha", 0.08)
        beta = getattr(self.config, "beta", "auto")
        horizon = getattr(self.config, "horizon", 96)
        criterion = ZeroPhaseArctanDBLoss(alpha=alpha, beta=beta, horizon=horizon)
        optimizer = optim.Adam(self.model.parameters(), lr=self.config.lr)
        print(f"Initialized Zero-Phase Loss: ZeroPhaseArctanDBLoss(alpha={alpha}, beta={beta}, horizon={horizon})")
        return criterion, optimizer
