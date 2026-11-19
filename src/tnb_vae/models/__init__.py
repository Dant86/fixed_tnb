"""Descriptor-driven backbone and probabilistic model construction."""

from __future__ import annotations

from tnb_vae.models.factory import build_prob_model
from tnb_vae.models.prob_models.base import ProbabilisticModel

__all__ = ["build_prob_model", "ProbabilisticModel"]
