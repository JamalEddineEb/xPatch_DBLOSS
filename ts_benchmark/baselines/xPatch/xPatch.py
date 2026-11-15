from ts_benchmark.baselines.deep_forecasting_model_base import (
    DeepForecastingModelBase,
)
from ts_benchmark.baselines.xPatch.models.xPatch import Model


MODEL_HYPER_PARAMS = {
    # XPatch architecture parameters
    "patch_len": 16,
    "stride": 8,
    "padding_patch": "end",
    "revin": True,
    "ma_type": "ema",
    "alpha": 0.08,
    "beta": 0.5,
    "aux_weight": 0.2,

    # Training parameters
    "batch_size": 32,
    "lr": 0.0001,
    "num_epochs": 100,
    "patience": 10,
    "num_workers": 0,
}


class xPatch(DeepForecastingModelBase):

    def __init__(self, **kwargs):
        super(xPatch, self).__init__(MODEL_HYPER_PARAMS, **kwargs)

    @property
    def model_name(self):
        return "XPatch"

    def _init_model(self):
        return Model(self.config)

    def _process(self, input, target, input_mark, target_mark):
        output, s_pred, t_pred = self.model(input)
        out_loss = {"output": output}
        loss_type = getattr(self.config, "loss", None)
        if self.model.training and loss_type in ["InternalDecomp", "InternalSeason"]:
            import math
            import torch
            h = self.config.horizon

            # Decompose full series in normalized space using RevIN statistics to eliminate scale bias and filter lag
            full_series = torch.cat([input, target[:, -h:, :]], dim=1)
            if getattr(self.model, "revin", False):
                full_norm = self.model.revin_layer._normalize(full_series)
            else:
                full_norm = full_series

            full_season, full_trend = self.model.decomp(full_norm)
            target_season = full_season[:, -h:, :]

            i = torch.arange(1, h + 1, dtype=torch.float32, device=input.device)
            r = (-torch.atan(i) + math.pi / 4 + 1).view(1, -1, 1)

            loss_season = (r * (s_pred - target_season).abs()).mean()

            aux_w = getattr(self.config, "aux_weight", 0.05)

            if loss_type == "InternalSeason":
                out_loss["additional_loss"] = aux_w * loss_season
            else:
                target_trend = full_trend[:, -h:, :]
                loss_trend = (r * (t_pred - target_trend).abs()).mean()
                beta = getattr(self.config, "beta", "auto")
                if beta == "auto" or beta is None:
                    var_s = torch.var(target_season)
                    var_t = torch.var(target_trend)
                    beta = (var_t / (var_t + var_s + 1e-8)).item()
                else:
                    beta = float(beta)
                out_loss["additional_loss"] = aux_w * (beta * loss_season + (1 - beta) * loss_trend)
        return out_loss