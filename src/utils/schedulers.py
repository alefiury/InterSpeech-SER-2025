import math

from torch.optim import lr_scheduler


class CosineWarmupLR(lr_scheduler._LRScheduler):
    def __init__(self, optimizer, lr_min, lr_max, warmup=0, T_max=10, last_epoch=-1):
        """ Description: linear warmup followed by cosine decay, stepped once per optimizer step.

        - steps [0, warmup): linear from lr_min to lr_max
        - steps [warmup, T_max]: cosine from lr_max down to lr_min
        - steps after T_max: held at lr_min (the cosine does not wrap back up)

        The learning rate is a pure function of the step index (`last_epoch`), so it
        stays correct if `get_lr` is called more than once per step and when the
        scheduler state is restored from a checkpoint.

        :param optimizer: (torch.optim.*), torch optimizer
        :param lr_min: (float or list of floats), minimum learning rate; a list gives
            one value per optimizer param group
        :param lr_max: (float or list of floats), maximum learning rate; same rule as lr_min
        :param warmup: (int), warm up iterations
        :param T_max: (int), maximum number of steps
        Example:
        <<< steps = 100
        <<< warm_up = 5
        <<< cosine_lr = CosineWarmupLR(optimizer, 1e-9, 1e-3, warm_up, steps)
        <<< lrs = []
        <<< for step in range(steps):
        <<<     optimizer.step()
        <<<     lrs.append(optimizer.param_groups[0]['lr'])
        <<<     cosine_lr.step()
        <<< plt.plot(lrs, color='r')
        <<< plt.show() """

        # lr_min / lr_max may be a single value (shared by every param group) or a
        # list with one value per param group (e.g. a smaller one for the backbone)
        num_groups = len(optimizer.param_groups)
        self.lr_min = self._per_group(lr_min, num_groups, "lr_min")
        self.lr_max = self._per_group(lr_max, num_groups, "lr_max")
        self.warmup = max(0, int(warmup))
        self.T_max = max(1, int(T_max))

        super().__init__(optimizer, last_epoch)

    @staticmethod
    def _per_group(value, num_groups: int, name: str):
        """Expands a scalar to one value per param group, or checks a list's length."""
        if isinstance(value, (list, tuple)):
            if len(value) != num_groups:
                raise ValueError(
                    f"{name} has {len(value)} values but the optimizer has {num_groups} param groups."
                )
            return [float(v) for v in value]
        return [float(value)] * num_groups

    def _lr_at(self, step: int, lr_min: float, lr_max: float) -> float:
        if self.warmup > 0 and step < self.warmup:
            return lr_min + (lr_max - lr_min) * step / self.warmup
        # Guard against T_max <= warmup (no room for the cosine phase)
        decay_steps = max(1, self.T_max - self.warmup)
        progress = min(1.0, max(0.0, (step - self.warmup) / decay_steps))
        return lr_min + (lr_max - lr_min) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def get_lr(self):
        return [
            self._lr_at(self.last_epoch, lr_min, lr_max)
            for lr_min, lr_max in zip(self.lr_min, self.lr_max)
        ]


class LinearLR(lr_scheduler._LRScheduler):
    def __init__(
        self,
        optimizer,
        start_factor=1.0 / 3,
        end_factor=1.0,
        total_iters=5,
        last_epoch=-1,
        verbose=False
    ):
        """Scales the learning rate of each parameter group by a factor that changes
        linearly from start_factor to end_factor over total_iters steps, then stays at
        end_factor. Each group keeps its own base learning rate.

        Args:
            optimizer (Optimizer): Wrapped optimizer.
            start_factor (float): The number we multiply learning rate in the first epoch.
                The multiplication factor changes towards end_factor in the following epochs.
                Default: 1./3.
            end_factor (float): The number we multiply learning rate at the end of linear changing
                process. Default: 1.0.
            total_iters (int): The number of iterations that multiplicative factor reaches to 1.
                Default: 5.
            last_epoch (int): The index of the last epoch. Default: -1.
            verbose (bool): Kept for config compatibility; ignored (recent PyTorch
                versions no longer accept it). Default: ``False``.

        Example:
            # xdoctest: +SKIP
            # Assuming optimizer uses lr = 0.05 for all groups
            # lr = 0.025    if epoch == 0
            # lr = 0.03125  if epoch == 1
            # lr = 0.0375   if epoch == 2
            # lr = 0.04375  if epoch == 3
            # lr = 0.05    if epoch >= 4
            scheduler = LinearLR(self.opt, start_factor=0.5, total_iters=4)
            for epoch in range(100):
                train(...)
                validate(...)
                scheduler.step()
        """
        if not 0.0 < start_factor <= 1.0 or not 0.0 <= end_factor <= 1.0:
            raise ValueError("start_factor must be in (0, 1] and end_factor in [0, 1].")

        self.start_factor = float(start_factor)
        self.end_factor = float(end_factor)
        self.total_iters = max(1, int(total_iters))
        super().__init__(optimizer, last_epoch)

    def _factor_at(self, step: int) -> float:
        progress = min(step, self.total_iters) / self.total_iters
        return self.start_factor + (self.end_factor - self.start_factor) * progress

    def get_lr(self):
        factor = self._factor_at(self.last_epoch)
        return [base_lr * factor for base_lr in self.base_lrs]
