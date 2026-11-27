from abc import ABC, abstractmethod
import numpy as np
import torch
from scipy.stats import norm
import torch.distributed as dist
import argparse


def _maybe_to_dict(x):
    if isinstance(x, dict):
        return x
    if isinstance(x, argparse.Namespace):
        return vars(x)
    return None


def _resolve_master_sigma_bounds(diffusion_params):
    sigma_min = getattr(diffusion_params, "sigma_min")
    sigma_max = getattr(diffusion_params, "sigma_max")

    sigma_min_dict = _maybe_to_dict(sigma_min)
    sigma_max_dict = _maybe_to_dict(sigma_max)

    if sigma_min_dict is None and sigma_max_dict is None:
        return float(sigma_min), float(sigma_max)

    if sigma_min_dict is None or sigma_max_dict is None:
        raise TypeError("sigma_min and sigma_max must be both float or both dict/Namespace.")

    master_sigma_key = getattr(diffusion_params, "master_sigma_key", "lig_coord")
    if master_sigma_key not in sigma_min_dict or master_sigma_key not in sigma_max_dict:
        raise KeyError(f"master_sigma_key={master_sigma_key} not found in sigma_min/sigma_max.")

    return float(sigma_min_dict[master_sigma_key]), float(sigma_max_dict[master_sigma_key])


def create_named_schedule_sampler(training_stage, diffusion_params):
    """
    Create a ScheduleSampler from a library of pre-defined samplers.

    :param name: the name of the sampler.
    :param diffusion_params: the diffusion object to sample for.
    """
    if training_stage == 1:
        return RealUniformSampler(diffusion_params)
    elif training_stage == 2:
        return LogNormalSampler()
    else:
        raise NotImplementedError(f"unknown schedule sampler")


class RealUniformSampler:
    def __init__(self, diffusion_params):
        self.sigma_min, self.sigma_max = _resolve_master_sigma_bounds(diffusion_params)

    def sample(self, batch_size, device):
        t = torch.rand(batch_size, device=device)
        sigma = t * (self.sigma_max - self.sigma_min) + self.sigma_min
        return sigma, torch.ones_like(t)


class LogNormalSampler:
    def __init__(self, p_mean=-1.2, p_std=1.2):
        self.p_mean = p_mean
        self.p_std = p_std

    def sample(self, bs, device):
        log_sigmas = self.p_mean + self.p_std * torch.randn(bs, device=device)
        sigmas = torch.exp(log_sigmas)  # * self.mult
        weights = torch.ones_like(sigmas)
        return sigmas, weights

