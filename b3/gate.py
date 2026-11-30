# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""The self-calibrating trail-spawn gate shared by the Gemma and LLaDA decoders.

Per lead step i, with H the per-position entropy, U@i the unsettled positions and r@i the rightmost
settled one:

  gate@i = max H@i over U@i
  cand@i = max H@(i-1) over U@(i-1) restricted to [0, r@i), kept only on steps where r advanced
  tau    = mean of the candidates collected so far in this generation

The trail spawns once gate@i < tau (or nothing in the lead is unsettled). Everything stays on device;
the caller pays one host sync for the decision.
"""
import torch


def entropy(logits):
    """Per-position entropy in nats. `logits` is (L, V)."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum(dim=-1)


def _masked_max(values, mask):
    count = mask.sum()
    peak = torch.where(mask, values, torch.full_like(values, -float("inf"))).max()
    return torch.where(count > 0, peak, torch.zeros_like(peak)), count


class SpawnGate:
    """One instance per generation, fed once per lead step while no trail is open."""

    def __init__(self):
        self._n = None
        self._sum = None
        self._prev_r = None
        self._prev_ent = None
        self._prev_unsettled = None

    def new_block(self):
        self._prev_ent = None
        self._prev_unsettled = None

    def step(self, ent, unsettled):
        """Fold in one step and return the spawn decision as a 0-dim bool tensor. Both args are (L,)."""
        if self._n is None:
            self._n = torch.zeros((), dtype=torch.long, device=ent.device)
            self._sum = torch.zeros((), dtype=ent.dtype, device=ent.device)
            self._prev_r = torch.full((), -1, dtype=torch.long, device=ent.device)

        pos = torch.arange(ent.shape[0], device=ent.device)
        r = torch.where(~unsettled, pos, torch.full_like(pos, -1)).max()

        if self._prev_ent is not None:
            cand, count = _masked_max(self._prev_ent, self._prev_unsettled & (pos < r))
            valid = (count > 0) & (r > self._prev_r)
            self._n = self._n + valid.long()
            self._sum = self._sum + torch.where(valid, cand, torch.zeros_like(cand))

        gate, n_unsettled = _masked_max(ent, unsettled)
        self._prev_ent = ent
        self._prev_unsettled = unsettled
        self._prev_r = r
        tau = self._sum / self._n.clamp(min=1).to(self._sum.dtype)
        return (n_unsettled == 0) | ((self._n > 0) & (gate < tau))
