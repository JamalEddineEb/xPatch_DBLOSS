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
        # The model also returns its seasonal and trend predictions; only the
        # combined forecast is used (the losses decompose the target themselves).
        output, _, _ = self.model(input)
        return {"output": output}
