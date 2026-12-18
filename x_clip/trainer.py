from __future__ import annotations

import math
from functools import partial
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn import Module
from torch.optim import AdamW, Optimizer
from torch.utils.data import Dataset, DataLoader

from beartype import beartype
from beartype.typing import Callable, Mapping, Optional

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs

from einops import rearrange, reduce
from torch_einops_utils.torch_einops_utils import default, exists

from x_clip.x_clip import CLIP

# constants

DEFAULT_DDP_KWARGS = DistributedDataParallelKwargs(
    find_unused_parameters = True
)

# helpers

def cycle(dl):
    while True:
        for batch in dl:
            yield batch

def divisible_by(num, den):
    return (num % den) == 0

def unpack_latents(out, names):
    if isinstance(out, dict):
        return out

    if isinstance(out, tuple) and isinstance(out[0], dict):
        return out[0]

    return dict(zip(names, out[:len(names)]))

def cosine_lr(step, *, max_lr, warmup_steps, total_steps, min_ratio = 0.05):
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps

    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1., max(0., (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1. + math.cos(math.pi * progress))
    return max_lr * (min_ratio + (1. - min_ratio) * cosine)

def delayed_ramp_lr(
    step,
    *,
    min_lr,
    max_lr,
    delay_steps,
    ramp_steps,
    total_steps,
    min_ratio = 0.05
):
    if step < delay_steps:
        return min_lr

    if ramp_steps > 0 and step < delay_steps + ramp_steps:
        alpha = (step - delay_steps + 1) / ramp_steps
        return min_lr + alpha * (max_lr - min_lr)

    decay_start = delay_steps + ramp_steps
    decayed = cosine_lr(
        step - decay_start,
        max_lr = max_lr,
        warmup_steps = 0,
        total_steps = max(1, total_steps - decay_start),
        min_ratio = min_ratio
    )
    return max(min_lr, decayed)

# adaptive encoder lr scheduler

class AdaptiveAlignmentLRScheduler:
    def __init__(
        self,
        optimizer,
        *,
        encoder_group_name = 'encoders',
        min_encoder_lr = 1e-5,
        max_encoder_lr = 1e-3,
        loss_threshold = 0.5,
        warmup_steps = 20,
        patience = 10,
        min_rel_improvement = 0.02,
        growth_factor = 3.0,
        ema_decay = 0.85
    ):
        assert 0. <= min_encoder_lr <= max_encoder_lr
        assert growth_factor > 1.
        assert 0. <= ema_decay < 1.

        self.min_encoder_lr = float(min_encoder_lr)
        self.max_encoder_lr = float(max_encoder_lr)
        self.loss_threshold = float(loss_threshold)
        self.warmup_steps = warmup_steps
        self.patience = patience
        self.min_rel_improvement = min_rel_improvement
        self.growth_factor = growth_factor
        self.ema_decay = ema_decay

        self.encoder_groups = [
            group for group in optimizer.param_groups
            if group.get('name') == encoder_group_name
        ]
        assert len(self.encoder_groups) > 0, f'no optimizer param group named {encoder_group_name!r}'

        self.step_count = 0
        self.ema_loss = None
        self.best_loss = math.inf
        self.stall_steps = 0
        self.unaligned_detected = False

        self._set_encoder_lr(self.min_encoder_lr)

    def _set_encoder_lr(self, lr):
        self.encoder_lr = lr

        for group in self.encoder_groups:
            group['lr'] = lr

    def state_dict(self):
        return {
            'step_count': self.step_count,
            'ema_loss': self.ema_loss,
            'best_loss': self.best_loss,
            'stall_steps': self.stall_steps,
            'unaligned_detected': self.unaligned_detected,
            'encoder_lr': self.encoder_lr,
        }

    def load_state_dict(self, state):
        self.step_count = state['step_count']
        self.ema_loss = state['ema_loss']
        self.best_loss = state['best_loss']
        self.stall_steps = state['stall_steps']
        self.unaligned_detected = state['unaligned_detected']
        self._set_encoder_lr(state['encoder_lr'])

    def step(self, loss):
        loss = loss.item() if isinstance(loss, torch.Tensor) else float(loss)
        self.step_count += 1

        self.ema_loss = loss if not exists(self.ema_loss) else self.ema_decay * self.ema_loss + (1. - self.ema_decay) * loss
        rel_gain = 1. if self.best_loss == math.inf else (self.best_loss - self.ema_loss) / max(abs(self.best_loss), 1e-8)

        if rel_gain >= self.min_rel_improvement:
            self.best_loss = self.ema_loss
            self.stall_steps = 0
        else:
            self.stall_steps += 1

        if self.ema_loss <= self.loss_threshold:
            self.stall_steps = 0
            return self.encoder_lr

        if self.step_count <= self.warmup_steps:
            return self.encoder_lr

        if self.stall_steps >= self.patience:
            self.unaligned_detected = True
            next_lr = self.max_encoder_lr * 0.1 if self.encoder_lr == 0. else self.encoder_lr * self.growth_factor
            self._set_encoder_lr(min(self.max_encoder_lr, next_lr))
            self.stall_steps = 0
            self.best_loss = self.ema_loss

        return self.encoder_lr

# trainer

class CLIPTrainer(Module):
    @beartype
    def __init__(
        self,
        clip: CLIP,
        *,
        dataset: Dataset,
        valid_dataset: Optional[Dataset] = None,
        num_train_steps: int = 1000,
        batch_size: int = 32,
        grad_accum_every: int = 1,
        learning_rate: float = 3e-4,
        plato_learning_rate: float = 1e-2,
        encoder_learning_rate: float = 1e-5,
        max_encoder_learning_rate: Optional[float] = None,
        weight_decay: float = 1e-4,
        max_grad_norm: Optional[float] = 1.0,
        warmup_steps: int = 100,
        plato_warmup_steps: int = 10,
        adaptive_encoder_lr: bool = True,
        adaptive_lr_kwargs: dict = dict(),
        encoder_delay_steps: int = 50,
        encoder_ramp_steps: int = 50,
        freeze_anchor: bool = True,
        freeze_encoders: Optional[Mapping[str, bool]] = None,
        procrustes_init: bool = False,
        optim_klass: Callable = AdamW,
        optimizer: Optional[Optimizer] = None,
        optimizer_kwargs: dict = dict(),
        dataloader_kwargs: dict = dict(),
        accelerate_kwargs: dict = dict(),
        cpu: bool = False,
        log_every: int = 10,
        eval_every: Optional[int] = None,
        checkpoint_every: Optional[int] = None,
        checkpoint_folder: str = './checkpoints'
    ):
        super().__init__()

        # accelerator

        accel_kwargs = dict(accelerate_kwargs)
        accel_kwargs.setdefault('kwargs_handlers', [DEFAULT_DDP_KWARGS])

        self.accelerator = Accelerator(
            gradient_accumulation_steps = grad_accum_every,
            cpu = cpu,
            **accel_kwargs
        )

        self.clip = clip
        self.num_train_steps = num_train_steps
        self.grad_accum_every = grad_accum_every
        self.max_grad_norm = max_grad_norm

        self.log_every = log_every
        self.eval_every = eval_every
        self.checkpoint_every = checkpoint_every
        self.checkpoint_folder = Path(checkpoint_folder)

        if exists(checkpoint_every) and self.is_main:
            self.checkpoint_folder.mkdir(exist_ok = True, parents = True)

        # plato's key detection

        self.has_plato_rotation = len(list(clip.rotation_scale_parameters())) > 0
        self.procrustes_init = procrustes_init

        self.freeze_encoders = dict(default(freeze_encoders, {}))

        if freeze_anchor and self.has_plato_rotation and exists(clip.rotation_scale_anchor):
            self.freeze_encoders.setdefault(clip.rotation_scale_anchor, True)

        # optimizer

        if exists(optimizer):
            self.optimizer = optimizer
        elif self.has_plato_rotation:
            frozen = tuple(name for name, is_frozen in self.freeze_encoders.items() if is_frozen)

            groups = clip.parameter_groups(
                alignment_lr = plato_learning_rate,
                encoder_lr = encoder_learning_rate,
                other_lr = learning_rate,
                freeze_anchor = freeze_anchor,
                exclude_encoders = frozen,
                weight_decay = weight_decay
            )

            self.optimizer = optim_klass(groups, **optimizer_kwargs)
        else:
            params = [p for p in clip.parameters() if p.requires_grad]

            self.optimizer = optim_klass(
                [{'name': 'all', 'params': params, 'lr': learning_rate, 'weight_decay': weight_decay}],
                **optimizer_kwargs
            )

        # dataloaders

        train_dl_kwargs = dict(shuffle = True, drop_last = len(dataset) >= batch_size)
        train_dl_kwargs.update(dataloader_kwargs)
        self.dataloader = DataLoader(dataset, batch_size = batch_size, **train_dl_kwargs)

        self.valid_dataloader = None

        if exists(valid_dataset):
            valid_dl_kwargs = dict(dataloader_kwargs)
            valid_dl_kwargs['shuffle'] = False
            valid_dl_kwargs['drop_last'] = False
            self.valid_dataloader = DataLoader(valid_dataset, batch_size = batch_size, **valid_dl_kwargs)

        # prepare with accelerate

        (
            self.clip,
            self.optimizer,
            self.dataloader
        ) = self.accelerator.prepare(
            self.clip,
            self.optimizer,
            self.dataloader
        )

        if exists(self.valid_dataloader):
            self.valid_dataloader = self.accelerator.prepare(self.valid_dataloader)

        # per-group lr schedules (attached post-prepare)

        max_enc_lr = default(max_encoder_learning_rate, learning_rate)
        has_encoders = any(group.get('name') == 'encoders' for group in self.optimizer.param_groups)
        use_adaptive = self.has_plato_rotation and adaptive_encoder_lr and has_encoders

        self.adaptive_scheduler = None
        self.lr_schedules: dict[str, Callable] = {}

        for i, group in enumerate(self.optimizer.param_groups):
            name = group.get('name', f'group_{i}')

            if self.has_plato_rotation and name == 'alignment':
                self.lr_schedules[name] = partial(
                    cosine_lr,
                    max_lr = plato_learning_rate,
                    warmup_steps = plato_warmup_steps,
                    total_steps = num_train_steps
                )
            elif self.has_plato_rotation and name == 'encoders':
                if not use_adaptive:
                    self.lr_schedules[name] = partial(
                        delayed_ramp_lr,
                        min_lr = encoder_learning_rate,
                        max_lr = max_enc_lr,
                        delay_steps = encoder_delay_steps,
                        ramp_steps = encoder_ramp_steps,
                        total_steps = num_train_steps
                    )
            else:
                self.lr_schedules[name] = partial(
                    cosine_lr,
                    max_lr = group['lr'],
                    warmup_steps = warmup_steps,
                    total_steps = num_train_steps
                )

        if use_adaptive:
            sched_kwargs = dict(
                min_encoder_lr = encoder_learning_rate,
                max_encoder_lr = max_enc_lr,
                loss_threshold = 0.2 * math.log(max(batch_size, 2))
            )
            sched_kwargs.update(adaptive_lr_kwargs)
            self.adaptive_scheduler = AdaptiveAlignmentLRScheduler(self.optimizer, **sched_kwargs)

        self.register_buffer('step', torch.tensor(0))
        self._apply_lr_schedule(0)

        if self.has_plato_rotation:
            anchor = self.unwrapped_clip.rotation_scale_anchor
            modalities = self.unwrapped_clip.rotation_scale_modalities
            anchor_str = f', anchor={anchor!r}' if exists(anchor) else ''

            if use_adaptive:
                mode = 'adaptive'
            elif not has_encoders:
                mode = 'frozen'
            else:
                mode = 'delayed-ramp'

            self.print(
                f"Plato's Key on {modalities}{anchor_str} | "
                f"alignment_lr={plato_learning_rate:.1e}, encoder_lr={encoder_learning_rate:.1e} ({mode})"
            )

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    @property
    def device(self):
        return self.accelerator.device

    @property
    def unwrapped_clip(self) -> CLIP:
        return self.accelerator.unwrap_model(self.clip)

    def wait(self):
        return self.accelerator.wait_for_everyone()

    def print(self, msg):
        return self.accelerator.print(msg)

    def current_lrs(self):
        return {
            group.get('name', f'group_{i}'): group['lr']
            for i, group in enumerate(self.optimizer.param_groups)
        }

    def _to_modalities(self, batch):
        if isinstance(batch, Mapping):
            return dict(batch)

        names = tuple(self.unwrapped_clip.modalities.keys())
        assert isinstance(batch, (tuple, list)) and len(batch) == len(names), (
            f'expected mapping or {len(names)}-tuple for {names}'
        )
        return dict(zip(names, batch))

    def _apply_lr_schedule(self, step):
        for i, group in enumerate(self.optimizer.param_groups):
            schedule = self.lr_schedules.get(group.get('name', f'group_{i}'))

            if exists(schedule):
                group['lr'] = schedule(step)

    def save(self, path):
        if not self.is_main:
            return

        path = Path(path)
        path.parent.mkdir(exist_ok = True, parents = True)

        state = {
            'step': self.step.item(),
            'clip': self.unwrapped_clip.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }

        if exists(self.adaptive_scheduler):
            state['adaptive_scheduler'] = self.adaptive_scheduler.state_dict()

        torch.save(state, str(path))

    def load(self, path):
        state = torch.load(str(path), map_location = self.device, weights_only = False)
        self.unwrapped_clip.load_state_dict(state['clip'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.step.fill_(state['step'])

        if exists(self.adaptive_scheduler) and 'adaptive_scheduler' in state:
            self.adaptive_scheduler.load_state_dict(state['adaptive_scheduler'])

        return self

    @torch.no_grad()
    def evaluate(self):
        if not exists(self.valid_dataloader):
            return None

        was_training = self.clip.training
        self.clip.eval()

        clip = self.unwrapped_clip
        temp = clip.temperature.exp()
        total_loss = 0.
        num_batches = 0

        for batch in self.valid_dataloader:
            modalities = self._to_modalities(batch)
            active = tuple(name for name in clip.modalities if name in modalities)
            latents = unpack_latents(clip(modalities = modalities, return_latents = True), active)

            pair_losses = []

            for a, b in combinations(latents.keys(), 2):
                la, lb = latents[a], latents[b]

                if la.ndim == 3:
                    sim = clip.calc_similarity(
                        rearrange(la, 'x t d -> x 1 t d'),
                        rearrange(lb, 'y i d -> 1 y i d'),
                        all_pairs = True
                    )
                    sim = reduce(sim, 'x y t i -> x y t', 'max').mean(dim = -1) * temp
                else:
                    sim = clip.calc_similarity(la, lb, all_pairs = True) * temp

                labels = torch.arange(la.shape[0], device = la.device)
                pair_loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
                pair_losses.append(pair_loss)

            total_loss += torch.stack(pair_losses).mean().item()
            num_batches += 1

        if was_training:
            self.clip.train()

        return total_loss / max(1, num_batches)

    def train_step(self, data_iter):
        self.clip.train()
        accum_loss = 0.
        freeze = self.freeze_encoders or None

        for _ in range(self.grad_accum_every):
            modalities = self._to_modalities(next(data_iter))

            if self.procrustes_init:
                if self.has_plato_rotation:
                    self.unwrapped_clip.fit_procrustes(modalities = modalities)
                self.procrustes_init = False

            with self.accelerator.accumulate(self.clip):
                with self.accelerator.autocast():
                    loss = self.clip(
                        modalities = modalities,
                        freeze_encoders = freeze,
                        return_loss = True
                    )

                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients and exists(self.max_grad_norm):
                    self.accelerator.clip_grad_norm_(self.clip.parameters(), self.max_grad_norm)

                self.optimizer.step()
                self.optimizer.zero_grad()

            accum_loss += loss.detach().item() / self.grad_accum_every

        self.step += 1

        if exists(self.adaptive_scheduler):
            self.adaptive_scheduler.step(accum_loss)

        self._apply_lr_schedule(self.step.item())

        return accum_loss

    def forward(self):
        data_iter = cycle(self.dataloader)

        while self.step.item() < self.num_train_steps:
            loss = self.train_step(data_iter)
            step = self.step.item()

            if divisible_by(step, self.log_every) or step == 1:
                lrs = ' | '.join(f'{k}_lr: {v:.1e}' for k, v in self.current_lrs().items())
                self.print(f'[{step} / {self.num_train_steps}] loss: {loss:.4f} | {lrs}')

            should_eval = (
                exists(self.eval_every)
                and exists(self.valid_dataloader)
                and divisible_by(step, self.eval_every)
            )

            if should_eval:
                self.print(f'[{step}] valid_loss: {self.evaluate():.4f}')

            if exists(self.checkpoint_every) and divisible_by(step, self.checkpoint_every):
                self.wait()
                self.save(self.checkpoint_folder / f'clip.{step}.pt')
                self.wait()

        self.print('training complete')
