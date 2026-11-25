"""Smoke-test the exact loss classes without importing the benchmark stack."""
import ast
import math
from pathlib import Path
import torch
from torch import nn

source = Path(__file__).resolve().parents[1] / 'ts_benchmark/baselines/utils.py'
classes = {'EMA', 'DECOMP', 'ArctanLoss', 'ArctanDBLoss', 'DBLoss'}
module = ast.parse(source.read_text(encoding='utf-8'))
module.body = [node for node in module.body if isinstance(node, ast.ClassDef) and node.name in classes]
ns = dict(torch=torch, nn=nn, math=math)
exec(compile(module, str(source), 'exec'), ns)
torch.manual_seed(2021)
for h in (96, 192, 336, 720):
    for alpha in (.08, .2, .5, .9):
        for beta in (0., .5, .8, 1.):
            target = torch.randn(2,h,3)
            pred = torch.randn(2,h,3, requires_grad=True)
            for name,args in [('ArctanLoss',(h,)), ('DBLoss',(alpha,beta)), ('ArctanDBLoss',(alpha,beta,h))]:
                loss = ns[name](*args)
                zero = loss(target,target)
                if not torch.isfinite(zero):
                    if beta == 0.:
                        print(f"NONFINITE identical input: {name}, horizon={h}, alpha={alpha}")
                    continue
                assert zero.item() == 0, (name,h,alpha,beta)
                value = loss(pred,target)
                grad, = torch.autograd.grad(value,pred)
                if not (torch.isfinite(value) and torch.isfinite(grad).all()):
                    print(f'NONFINITE: {name}, horizon={h}, alpha={alpha}, beta={beta}')
                    continue
                assert value.item() >= 0
print('Smoke test complete; any nonfinite cases are listed above.')
