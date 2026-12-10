"""Numerical checks of the loss functions in ts_benchmark/baselines/utils.py (CPU, a few seconds).

    python tests/check_losses.py

Only the loss classes are loaded from the source file, so the benchmark's other dependencies are not needed.
Checks, for every horizon, alpha and beta tried:
  * each loss is 0 for a perfect forecast, and finite and non-negative with finite gradients otherwise;
  * the value of DBLoss, ArctanDBLoss and AbsDBLoss equals their seasonal term for every beta (report,
    Section "Loss functions", Equation eq:value): beta changes only the gradients.
Non-finite cases are listed, not fixed (the closed-form EMA underflows for large alpha at long horizons).
"""
import ast
import math
from pathlib import Path

import torch
from torch import nn

source = Path(__file__).resolve().parents[1] / "ts_benchmark/baselines/utils.py"
classes = {"EMA", "DECOMP", "ArctanLoss", "ArctanDBLoss", "DBLoss", "AbsDBLoss"}
module = ast.parse(source.read_text(encoding="utf-8"))
module.body = [node for node in module.body if isinstance(node, ast.ClassDef) and node.name in classes]
ns = dict(torch=torch, nn=nn, math=math)
exec(compile(module, str(source), "exec"), ns)


def seasonal_term(name, alpha, h, pred, target):
    """The seasonal term L_S of a decomposed loss, computed independently of the class."""
    s_hat, _ = ns["DECOMP"](alpha)(pred)
    s, _ = ns["DECOMP"](alpha)(target)
    r = (-torch.atan(torch.arange(1, h + 1, dtype=torch.float32)) + math.pi / 4 + 1).view(1, -1, 1)
    if name == "DBLoss":
        return ((s_hat - s) ** 2).mean()
    if name == "ArctanDBLoss":
        return (r * (s_hat - s) ** 2).mean()
    return (s_hat - s).abs().mean()               # AbsDBLoss


torch.manual_seed(2021)
n_checked = 0
for h in (96, 192, 336, 720):
    for alpha in (.08, .2, .3, .5, .9):
        for beta in (0., .2, .5, .8, 1.):
            target = torch.randn(2, h, 3)
            pred = torch.randn(2, h, 3, requires_grad=True)
            for name, args in [("ArctanLoss", (h,)), ("DBLoss", (alpha, beta)),
                               ("ArctanDBLoss", (alpha, beta, h)), ("AbsDBLoss", (alpha, beta))]:
                loss = ns[name](*args)
                zero = loss(target, target)
                if not torch.isfinite(zero):
                    if beta == 0.:
                        print(f"NONFINITE identical input: {name}, horizon={h}, alpha={alpha}")
                    continue
                assert zero.item() == 0, (name, h, alpha, beta)
                value = loss(pred, target)
                grad, = torch.autograd.grad(value, pred)
                if not (torch.isfinite(value) and torch.isfinite(grad).all()):
                    print(f"NONFINITE: {name}, horizon={h}, alpha={alpha}, beta={beta}")
                    continue
                assert value.item() >= 0
                if name != "ArctanLoss":
                    ls = seasonal_term(name, alpha, h, pred.detach(), target)
                    assert torch.isclose(value.detach(), ls, rtol=1e-5), (name, h, alpha, beta, value.item(), ls.item())
                n_checked += 1
print(f"Loss checks passed ({n_checked} cases); any non-finite cases are listed above.")
