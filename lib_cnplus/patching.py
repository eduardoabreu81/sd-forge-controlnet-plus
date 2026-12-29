"""What the control branches of every model share: the hint, the strength, the steps and the merging of units."""

from dataclasses import dataclass

import torch


@dataclass
class Hint:
    """The latents a union ControlNet reads: control | keep mask (1 where the picture stays) | masked source. blank is
    the latent that stands for a part that is not given; without one it is zeros."""

    control: torch.Tensor | None = None
    keep: torch.Tensor | None = None
    source: torch.Tensor | None = None
    blank: torch.Tensor | None = None
    # the first union ControlNets take the control alone
    inpaint_channels: bool = True

    @property
    def size(self):
        return tuple((self.control if self.control is not None else self.source).shape[-2:])

    def tensor(self) -> torch.Tensor:
        given = self.control if self.control is not None else self.source
        blank = torch.zeros_like(given) if self.blank is None else self.blank.expand_as(given)
        control = blank if self.control is None else self.control
        if not self.inpaint_channels:
            return control
        keep = torch.zeros_like(given[:, :1]) if self.keep is None else self.keep.expand_as(given[:, :1])
        return torch.cat([control, keep, blank if self.source is None else self.source], dim=1)


class ControlRun:
    """One unit's control during a generation. region: [1 or N, 1, h, w], how much of the control each part of the
    picture gets. sigma_range: asked on every step, since Forge sets the shift late."""

    def __init__(self, branch, hint: Hint, strength=1.0, start=0.0, end=1.0, region=None, sigma_range=None,
                 warn=print):
        self.branch = branch
        self.hint = hint
        self.strength = strength
        self.start, self.end = start, end
        self.region = region
        self.sigma_range = sigma_range or (lambda start, end: (float("inf"), 0.0))
        self.warn = warn
        self.active = False
        self._warned = set()

    def merge(self, other: "ControlRun") -> bool:
        """One unit gives the control image and another the inpainting: the model was trained to take both at once."""
        mine, theirs = self.hint, other.hint
        if (self.branch is not other.branch or (self.strength, self.start, self.end) != (
                other.strength, other.start, other.end) or mine.size != theirs.size
                or self.region is not None or other.region is not None):
            return False
        if mine.source is None and theirs.control is None:
            mine.keep, mine.source = theirs.keep, theirs.source
        elif mine.control is None and theirs.source is None:
            mine.control = theirs.control
        else:
            return False
        if mine.control.shape[0] != mine.source.shape[0]:
            count = max(mine.control.shape[0], mine.source.shape[0])
            mine.control = mine.control.expand(count, -1, -1, -1)
        return True

    def in_range(self, transformer_options) -> bool:
        sigma = float(transformer_options["sigmas"].max())
        first, last = self.sigma_range(self.start, self.end)
        return self.strength != 0 and last <= sigma <= first

    def warn_once(self, message):
        if message not in self._warned:
            self._warned.add(message)
            self.warn(message)

    def warn_size(self):
        self.warn_once("the picture is being made in tiles or at another size, which this ControlNet does not support "
                       "yet: it was left out")

    def rows(self, values, batch, like):
        """values for this call's batch: Forge joins the prompt and the negative prompt into one."""
        if values.shape[0] not in (1, batch):
            if batch % values.shape[0] == 0:
                values = values.repeat(batch // values.shape[0], *[1] * (values.ndim - 1))
            else:
                self.warn_once("the batch was split, so the first control image is used for every picture")
                values = values[:1]
        return values.to(device=like.device, dtype=like.dtype)
