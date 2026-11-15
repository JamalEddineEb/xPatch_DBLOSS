# -*- coding: utf-8 -*-
"""
Gradient-Norm Balancing (Influence Equalization) Optimizer for DBLoss
Formulation:
  Objective: L = beta * L_season + (1 - beta) * L_trend
  
  What matters for training is the effective gradient force each term exerts on the shared weights theta:
    g_s = ||grad_theta(L_season)||_2
    g_t = ||grad_theta(L_trend)||_2

  The influence equalizer sets:
    beta* = g_t / (g_s + g_t + eps)
  so that:
    beta * g_s ~= (1 - beta) * g_t
  
  beta is an EMA-smoothed volume compensator that prevents the louder gradient component
  from dominating the shared representation.
"""

import math
import numpy as np
import torch
import torch.nn as nn

class GradNormBalancer:
    def __init__(self, model, ema_decay=0.99, interval=10, eps=1e-8, init_beta=0.5):
        """
        :param model: The PyTorch neural network model
        :param ema_decay: Smoothing factor for beta (default 0.99)
        :param interval: Number of steps between gradient norm recalculations (default 10)
        :param eps: Epsilon for numerical stability
        :param init_beta: Starting beta value (default 0.5)
        """
        self.raw_model = model.module if isinstance(model, nn.DataParallel) else model
        self.ema_decay = ema_decay
        self.interval = interval
        self.eps = eps
        self.beta = float(init_beta)
        self.step_count = 0

        # Diagnostics state
        self.last_gs = 0.0
        self.last_gt = 0.0
        self.last_target_beta = float(init_beta)
        self.step_history = []

    def update(self, loss_s, loss_t):
        """
        Computes component gradient norms if on interval step, updates beta, and returns
        (beta, gs, gt, grads_combined or None)
        """
        should_measure = (self.step_count % self.interval == 0)
        grads_combined = None

        if should_measure:
            params = [p for p in self.raw_model.parameters() if p.requires_grad]

            # 1. Measure seasonal gradient norm
            gs_list = torch.autograd.grad(loss_s, params, retain_graph=True, allow_unused=True)
            gs_norm_sq = sum((g.detach()**2).sum() for g in gs_list if g is not None)
            gs = torch.sqrt(gs_norm_sq).item()

            # 2. Measure trend gradient norm
            gt_list = torch.autograd.grad(loss_t, params, retain_graph=True, allow_unused=True)
            gt_norm_sq = sum((g.detach()**2).sum() for g in gt_list if g is not None)
            gt = torch.sqrt(gt_norm_sq).item()

            # 3. Target volume compensator: beta* = gt / (gs + gt + eps)
            target_beta = gt / (gs + gt + self.eps)

            # 4. EMA smoothing
            if self.step_count == 0:
                self.beta = target_beta
            else:
                self.beta = self.ema_decay * self.beta + (1.0 - self.ema_decay) * target_beta

            self.last_gs = gs
            self.last_gt = gt
            self.last_target_beta = target_beta

            # Pre-combine gradients to save an extra backward pass on measurement steps
            grads_combined = [
                (self.beta * g_s + (1.0 - self.beta) * g_t).detach()
                if (g_s is not None and g_t is not None)
                else (g_s if g_s is not None else g_t)
                for g_s, g_t in zip(gs_list, gt_list)
            ]

        self.step_count += 1
        return self.beta, self.last_gs, self.last_gt, grads_combined
