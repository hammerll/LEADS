from typing import List

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class _PolyLRSchedulerGrouped:
    """Poly LR scheduler that preserves per-group LR ratios."""

    def __init__(self, optimizer, initial_lr: float, max_steps: int, multipliers: List[float], exponent: float = 0.9):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.max_steps = max_steps
        self.exponent = exponent
        self.multipliers = multipliers
        self.ctr = 0

    def step(self, current_step=None):
        if current_step is None or current_step == -1:
            current_step = self.ctr
            self.ctr += 1

        base_lr = self.initial_lr * (1 - current_step / self.max_steps) ** self.exponent
        for pg, m in zip(self.optimizer.param_groups, self.multipliers):
            pg['lr'] = base_lr * m


class nnUNetTrainer_groupLR(nnUNetTrainer):
    """
    Keep visual branch LR high while reducing text-related LR.

    Grouping rule by parameter name:
    - text group (low LR): contexts, txt2vis, attn_transformer, token_embedding/embed_tokens
    - visual group (base LR): everything else trainable
    """

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        unpack_dataset: bool = True,
        device: torch.device = torch.device('cuda')
    ):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.visual_branch_lr = self.initial_lr  # keep default visual LR from base trainer
        self.text_branch_lr = 3e-4               # lower LR for text-related params

    def configure_optimizers(self):
        text_name_keys = (
            'contexts',
            'txt2vis',
            'attn_transformer',
            'text_encoder.token_embedding',
            'text_encoder.transformer.embed_tokens',
            'token_embedding',
            'embed_tokens',
        )

        visual_params = []
        text_params = []
        seen = set()

        for name, p in self.network.named_parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)

            if any(k in name for k in text_name_keys):
                text_params.append(p)
            else:
                visual_params.append(p)

        # Fallback safety: if grouping fails, keep baseline behavior
        if len(visual_params) == 0 and len(text_params) == 0:
            optimizer = torch.optim.SGD(
                self.network.parameters(),
                self.initial_lr,
                weight_decay=self.weight_decay,
                momentum=0.99,
                nesterov=True,
            )
            from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
            lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
            return optimizer, lr_scheduler

        param_groups = []
        multipliers = []

        if len(visual_params) > 0:
            param_groups.append({'params': visual_params, 'lr': self.visual_branch_lr})
            multipliers.append(1.0)

        if len(text_params) > 0:
            ratio = self.text_branch_lr / self.visual_branch_lr if self.visual_branch_lr > 0 else 1.0
            param_groups.append({'params': text_params, 'lr': self.text_branch_lr})
            multipliers.append(ratio)

        optimizer = torch.optim.SGD(
            param_groups,
            weight_decay=self.weight_decay,
            momentum=0.99,
            nesterov=True,
        )
        lr_scheduler = _PolyLRSchedulerGrouped(
            optimizer=optimizer,
            initial_lr=self.visual_branch_lr,
            max_steps=self.num_epochs,
            multipliers=multipliers,
            exponent=0.9,
        )

        self.print_to_log_file(
            f"Grouped LR enabled: visual_lr={self.visual_branch_lr}, text_lr={self.text_branch_lr}, "
            f"visual_params={len(visual_params)}, text_params={len(text_params)}"
        )

        return optimizer, lr_scheduler
