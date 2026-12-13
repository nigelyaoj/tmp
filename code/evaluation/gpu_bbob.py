"""Batch FP64 scoring for the noiseless IOH 0.3.22 BBOB suite.

IOH supplies the instance optimum. Rotation and Gallagher parameters follow
its bbob2009 initialization on the host; candidate scoring stays on device.
The port follows include/ioh/problem/bbob/ and include/ioh/common/random.hpp
of IOH 0.3.22. See gpu_bbob_LICENSE.IOH.
"""
from functools import lru_cache
import math

import numpy as np
import torch

from .backends import _ioh


def _uniform(size, seed):
    """The shuffled Park-Miller stream used to construct BBOB instances."""
    state = max(int(seed), 1)
    shuffle = [0] * 32
    for i in range(39, -1, -1):
        state = 16807 * state % 2147483647
        if i < 32:
            shuffle[i] = state
    previous = shuffle[0]
    values = np.empty(size, dtype=np.float64)
    for i in range(size):
        index = previous // 67108865
        state = 16807 * state % 2147483647
        previous, shuffle[index] = shuffle[index], state
        values[i] = previous / 2147483647.0 if previous else 1e-99
    return values


@lru_cache(maxsize=128)
def _rotation(dim, seed):
    size = dim * dim
    u = _uniform(2 * size, seed)
    columns = np.fromiter(
        (math.sqrt(-2 * math.log(a)) * math.cos(2 * math.pi * b) or 1e-99
         for a, b in zip(u[:size], u[size:])), dtype=np.float64, count=size,
    ).reshape(dim, dim)
    for i, v in enumerate(columns):
        # IOH modified Gram-Schmidt, preserving scalar accumulation order.
        for old in columns[:i]:
            v -= np.cumsum(v * old)[-1] * old
        v /= math.sqrt(np.cumsum(v * v)[-1])
    return columns.T.copy()


def _compose(left, scales, right):
    """IOH M1 diag(scales) M2 with the initialization's k ordering."""
    result = np.zeros_like(left)
    for k, scale in enumerate(scales):
        result += (left[:, k:k + 1] * scale) * right[k]
    return result


def _gallagher_parameters(seed, dim, count, rotation):
    ranks = _uniform(count - 1, seed).argsort()
    indices = np.arange(count)
    exponents = np.arange(dim) / (dim - 1.)
    conditions = [math.sqrt(1000) if count == 101 else 1000.]
    conditions.extend(1000. ** (ranks / (count - 2.)))
    scales = np.stack([
        condition ** (exponents[_uniform(dim, seed + 1000 * k).argsort()] - .5)
        for k, condition in enumerate(conditions)
    ])
    values = 1.1 + 8. * (indices - 1) / (count - 2.)
    values[0] = 10.
    centers = _uniform(count * dim, seed).reshape(count, dim)
    extent = 10. if count == 101 else 9.8
    centers = centers * extent - extent * .5
    transformed = np.zeros_like(centers)
    for k in range(dim):
        transformed += centers[:, k:k + 1] * rotation[:, k]
    transformed[0] *= .8
    return transformed, scales, values


def _oscillate(x):
    positive = x > 0
    log_x = torch.log(torch.where(x == 0, 1., x.abs())) / .1
    phase = torch.sin(torch.where(positive, log_x, .55 * log_x))
    phase += torch.sin(torch.where(positive, .79 * log_x, .31 * log_x))
    return x.sign() * (log_x + .49 * phase).exp().pow(.1)


def _asymmetric(x, beta, index):
    exponent = 1. + beta * index * x.clamp_min(0.).sqrt()
    return torch.where(x > 0., x.clamp_min(0.).pow(exponent), x)


def _rastrigin(z):
    return 10. * (z.shape[1] - torch.cos(2 * math.pi * z).sum(1)) + z.square().sum(1)


@lru_cache(maxsize=32)
def make_bbob_gpu(assets, function, dimension, instance, device):
    """Return an IOH-landscape scorer for native-domain [N,D] FP64 points."""
    f, d = int(function), int(dimension)
    if not 1 <= f <= 24 or d < 2 or instance is None or instance < 1:
        raise ValueError(f"Invalid BBOB F{f} D{d}, instance {instance}")
    source = _ioh().get_problem(fid=f, instance=instance, dimension=d,
                                problem_class=_ioh().ProblemClass.BBOB)
    device = torch.device(device)

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    optimum = float(source.optimum.y)
    xopt = tensor(np.array(source.optimum.x, dtype=np.float64))
    seed = (f - 1 if f in (4, 18) else f) + 10000 * instance
    index = np.arange(d, dtype=np.float64) / (d - 1)
    power = tensor(index)
    scale = tensor(10 ** (.5 * index))
    ell_condition = tensor(1e6 ** index)
    even = torch.arange(d, device=device).remainder(2) == 0

    # Matrices are transposed for applying y = M x to a batch of row vectors.
    if f in (6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18, 23, 24):
        first = _rotation(d, seed + 1000000)
        r1 = tensor(first.T.copy())
    if f in (6, 7, 9, 13, 15, 16, 17, 18, 19, 21, 22, 23, 24):
        second = _rotation(d, seed)
        r2 = tensor(second.T.copy())
    if f in (6, 13, 15, 16, 23):
        condition = {16: .1, 23: 10.}.get(f, math.sqrt(10.))
        composed = tensor(_compose(first, condition ** index, second).T.copy())
    if f == 5:
        slopes = xopt.sign() * tensor(10. ** index)
    if f == 7:
        step_matrix = tensor((np.sqrt(10. ** index)[:, None] * second).T.copy())
        step_weights = tensor(100. ** index)
    if f in (8, 9, 19):
        factor = max(1., math.sqrt(d) / 8.)
        if f != 8:
            rose_rotation = tensor((factor * second).T.copy())
    if f == 13:
        linear = math.ceil(d / 40.)
    if f == 16:
        amplitudes = tensor(.5 ** np.arange(12))
        frequencies = tensor(3. ** np.arange(12))
        w0 = sum(.5 ** k * math.cos(math.pi * 3. ** k) for k in range(12))
    if f in (17, 18):
        conditioning = (math.sqrt(10. if f == 17 else 1000.) ** index)
        schaffers_matrix = tensor((conditioning[:, None] * second).T.copy())
    if f in (21, 22):
        count = 101 if f == 21 else 21
        centers, scales, heights = (tensor(v) for v in _gallagher_parameters(seed, d, count, second))
    if f == 23:
        frequencies = tensor(2. ** np.arange(1, 33))
        coefficients = tensor(np.arange(1, d + 1))
    if f == 24:
        basin_scale = 1. - .5 / (math.sqrt(d + 20.) - 4.1)
        mu1 = -math.sqrt((2.5 ** 2 - 1.) / basin_scale)
        lunacek_matrix = tensor(((10. ** index)[:, None] * second).T.copy())

    def value(x):
        delta = x - xopt
        if f == 1:
            return delta.square().sum(1)
        if f in (2, 10):
            z = _oscillate(delta if f == 2 else delta @ r1)
            return (ell_condition * z.square()).sum(1)
        if f == 3:
            return _rastrigin(scale * _asymmetric(_oscillate(delta), .2, power))
        if f == 4:
            z = _oscillate(delta)
            return _rastrigin(z * torch.where((z > 0) & even, 10. * scale, scale))
        if f == 5:
            clipped = torch.where(x * xopt < 25., x, xopt)
            return (5. * slopes.abs() - slopes * clipped).sum(1)
        if f == 6:
            z = delta @ composed
            return _oscillate((z.square() * torch.where(xopt * z > 0, 10000., 1.)).sum(1)).pow(.9)
        if f == 7:
            z = delta @ step_matrix
            rounded = torch.where(z.abs() > .5, (z + .5).floor(), (10. * z + .5).floor() / 10.)
            energy = ((rounded @ r1).square() * step_weights).sum(1)
            # For D>=2 IOH's projection loop returns the rounded first coordinate.
            return .1 * torch.maximum(1e-4 * rounded[:, 0].abs(), energy)
        if f in (8, 9):
            z = delta * factor + 1. if f == 8 else x @ rose_rotation + .5
            return 100. * (z[:, :-1].square() - z[:, 1:]).square().sum(1) + (z[:, :-1] - 1.).square().sum(1)
        if f == 11:
            z = _oscillate(delta @ r1).square()
            return 1e6 * z[:, 0] + z[:, 1:].sum(1)
        if f == 12:
            z = (_asymmetric(delta @ r1, .5, power) @ r1).square()
            return z[:, 0] + 1e6 * z[:, 1:].sum(1)
        if f == 13:
            z = (delta @ composed).square()
            return 100. * (z[:, linear:].sum(1) / linear).sqrt() + z[:, :linear].sum(1) / linear
        if f == 14:
            return (delta @ r1).abs().pow(2. + 4. * power).sum(1).sqrt()
        if f == 15:
            return _rastrigin(_asymmetric(_oscillate(delta @ r1), .2, power) @ composed)
        if f == 16:
            z = _oscillate(delta @ r1) @ composed
            series = torch.cos(2 * math.pi * (z[..., None] + .5) * frequencies) * amplitudes
            return 10. * (series.sum((1, 2)) / d - w0).pow(3)
        if f in (17, 18):
            z = (_asymmetric(delta @ r1, .5, power) @ schaffers_matrix).square()
            pairs = z[:, :-1] + z[:, 1:]
            return (pairs.pow(.25) * (1. + torch.sin(50. * pairs.pow(.1)).square())).mean(1).square()
        if f == 19:
            z = x @ rose_rotation + .5
            pair_cost = 100. * (z[:, :-1].square() - z[:, 1:]).square() + (1. - z[:, :-1]).square()
            return 10. + 10. * (pair_cost / 4000. - pair_cost.cos()).mean(1)
        if f == 20:
            z = 2. * x * xopt.sign()
            offset = 2. * xopt.abs()
            z = torch.cat((z[:, :1], z[:, 1:] + .25 * (z[:, :-1] - offset[:-1])), 1)
            z = 100. * (scale * (z - offset) + offset)
            penalty = (z.abs() - 500.).clamp_min(0.).square().sum(1)
            return .01 * (penalty + 418.9828872724339 - (z * z.abs().sqrt().sin()).mean(1))
        if f in (21, 22):
            z = x @ r2
            distance = ((z[:, None, :] - centers).square() * scales).sum(2)
            peaks = (-.5 / d * distance).exp() * heights
            return _oscillate(10. - peaks.amax(1)).square()
        if f == 23:
            z = (delta @ composed)[..., None] * frequencies
            distance = ((z - (z + .5).floor()).abs() / frequencies).sum(2)
            product = (1. + coefficients * distance).pow(10. / d ** 1.2).prod(1)
            return 10. / d ** 2 * (product - 1.)
        # F24: the interleaved coordinates use the signs of the IOH optimum.
        hat = 2. * x * xopt.sign()
        basin0 = (hat - 2.5).square().sum(1)
        basin1 = d + basin_scale * (hat - mu1).square().sum(1)
        z = ((hat - 2.5) @ lunacek_matrix) @ r1
        return torch.minimum(basin0, basin1) + 10. * (d - (2. * math.pi * z).cos().sum(1))

    # The evaluator clips points to its declared bounds. Also preserve IOH's
    # raw-coordinate box penalties when called directly outside that domain.
    weights = {4: 100., 7: 1., 16: 10. / d, 17: 10., 18: 10.,
               21: 1., 22: 1., 23: 1., 24: 1e4}
    weight = weights.get(f, 0.)

    def score(points):
        if points.dtype != torch.float64 or points.ndim != 2 or points.shape[1] != d:
            raise ValueError(f"BBOB requires FP64 [N,{d}] points")
        y = value(points) + optimum
        if weight:
            y = y + weight * (points.abs() - 5.).clamp_min(0.).square().sum(1)
        return y

    return score
