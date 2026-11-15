# -*- coding: utf-8 -*-
"""
Bilevel Hypergradient Optimizer (DARTS-Style One-Step Lookahead)
Parametrizes loss weight beta = sigmoid(phi) and dynamically tunes phi
to minimize pure downstream validation error (plain MSE/MAE, not DBLoss).

Formulation:
  theta' = theta - xi * grad_theta(L_train(theta; beta))
  phi <- phi - eta * grad_phi(L_val(theta'))
"""

import math
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.stateless import functional_call

class BilevelBetaOptimizer:
    def __init__(self, model, phi_lr=0.01, xi=1e-4, init_beta=0.5, val_metric="mse"):
        self.raw_model = model.module if isinstance(model, nn.DataParallel) else model
        self.phi_lr = phi_lr
        self.xi = xi
        self.val_metric = val_metric

        # Parameterize beta = sigmoid(phi)
        init_beta = max(0.01, min(0.99, float(init_beta)))
        init_phi = float(math.log(init_beta / (1.0 - init_beta)))
        self.phi = nn.Parameter(torch.tensor(init_phi, dtype=torch.float32, requires_grad=True))
        self.phi_opt = torch.optim.Adam([self.phi], lr=phi_lr)
        self.history = []

    def to(self, device):
        self.phi = nn.Parameter(self.phi.to(device))
        self.phi_opt = torch.optim.Adam([self.phi], lr=self.phi_lr)
        return self

    @property
    def beta(self):
        return torch.sigmoid(self.phi)

    def step(self, train_loss, val_x, val_y):
        """
        Executes one bilevel hypergradient step:
          1. Computes virtual lookahead theta' = theta - xi * grad_theta(train_loss)
          2. Evaluates downstream validation loss on plain MSE/MAE using theta'
          3. Computes d(L_val)/d(phi) and updates phi
          4. Returns inner grads for the real parameter update
        """
        params = [p for p in self.raw_model.parameters() if p.requires_grad]
        param_names = [name for name, p in self.raw_model.named_parameters() if p.requires_grad]

        # 1. Inner gradient computation with graph retention
        grads = torch.autograd.grad(train_loss, params, create_graph=True)

        params_prime = {name: p - self.xi * g for name, p, g in zip(param_names, params, grads)}
        buffers = {k: v for k, v in self.raw_model.named_buffers()}

        # 2. Virtual validation forward pass
        val_pred = self.raw_model(val_x) if not params_prime else functional_call(self.raw_model, {**params_prime, **buffers}, (val_x,))
        if isinstance(val_pred, tuple):
            val_pred = val_pred[0]

        # Align horizons if needed
        if val_pred.shape[1] != val_y.shape[1]:
            h = min(val_pred.shape[1], val_y.shape[1])
            val_pred = val_pred[:, -h:, :]
            val_y = val_y[:, -h:, :]

        if self.val_metric == "mae":
            val_loss = nn.functional.l1_loss(val_pred, val_y)
        else:
            val_loss = nn.functional.mse_loss(val_pred, val_y)

        # 3. Outer gradient update on phi
        self.phi_opt.zero_grad()
        grad_phi = torch.autograd.grad(val_loss, self.phi)[0]
        self.phi.grad = grad_phi
        self.phi_opt.step()

        curr_beta = torch.sigmoid(self.phi).item()
        self.history.append({
            "beta": curr_beta,
            "grad_phi": grad_phi.item(),
            "val_loss": val_loss.item()
        })

        return grads, curr_beta, val_loss.item()
