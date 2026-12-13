"""Device-resident FP64 objectives using the parameters of the frozen CEC suites.

Whole-vector rotations, hybrid segment ordering, and composition weights follow
the bundled executables. File parsing and landscape construction run once on the
host. Each returned callable accepts a batch of native-domain candidate rows.
"""
from functools import lru_cache
import importlib
import math
from pathlib import Path

import torch

from .backends import _asset_package


@lru_cache(maxsize=256)
def _indices(length, start, device):
    return torch.arange(start, start + length, dtype=torch.float64, device=device)


def _elliptic(z):
    dim = z.shape[1]
    if dim == 1:
        return z[:, 0].square()
    weights = 10.0 ** (6 * _indices(dim, 0, z.device) / (dim - 1))
    return (weights * z * z).sum(dim=1)


def _zakharov(z):
    weighted = (0.5 * _indices(z.shape[1], 1, z.device) * z).sum(dim=1)
    return z.square().sum(dim=1) + weighted.square() + weighted**4


def _levy(z):
    # CEC2026 uses the CEC2017 executable's z-1 convention.
    w = 1 + (z - 1) / 4
    middle = (w[:, :-1] - 1).square() * (1 + 10 * torch.sin(math.pi * w[:, :-1] + 1).square())
    last = (w[:, -1] - 1).square() * (1 + torch.sin(2 * math.pi * w[:, -1]).square())
    return torch.sin(math.pi * w[:, 0]).square() + middle.sum(dim=1) + last


def _bent_cigar(z):
    return z[:, 0].square() + 1e6 * z[:, 1:].square().sum(dim=1)


def _discus(z):
    return 1e6 * z[:, 0].square() + z[:, 1:].square().sum(dim=1)


def _rosenbrock(z):
    z = z + 1
    return (100 * (z[:, :-1].square() - z[:, 1:]).square() + (z[:, :-1] - 1).square()).sum(dim=1)


def _schaffer_f7(z):
    radius = (z[:, :-1].square() + z[:, 1:].square()).sqrt()
    return (radius.sqrt() * (1 + torch.sin(50 * radius**0.2).square())).mean(dim=1).square()


def _ackley(z):
    return -20 * torch.exp(-0.2 * z.square().mean(dim=1).sqrt()) - torch.exp(
        torch.cos(2 * math.pi * z).mean(dim=1)
    ) + 20 + math.e


def _weierstrass(z):
    k = _indices(21, 0, z.device)
    a, b = 0.5**k, 3.0**k
    terms = (a * torch.cos(2 * math.pi * b * (z[:, :, None] + 0.5))).sum(dim=2)
    baseline = (a * torch.cos(2 * math.pi * b * 0.5)).sum()
    return terms.sum(dim=1) - z.shape[1] * baseline


def _griewank(z):
    indices = _indices(z.shape[1], 1, z.device).sqrt()
    return 1 + z.square().sum(dim=1) / 4000 - torch.cos(z / indices).prod(dim=1)


def _rastrigin(z):
    return (z.square() - 10 * torch.cos(2 * math.pi * z) + 10).sum(dim=1)


def _schwefel(z):
    z = z + 420.9687462275036
    inside = -z * torch.sin(z.abs().sqrt())
    wrap = 500 - torch.fmod(z.abs(), 500)
    outer = wrap * torch.sin(wrap.sqrt())
    above = -outer + ((z - 500) / 100).square() / z.shape[1]
    below = outer + ((z + 500) / 100).square() / z.shape[1]
    return torch.where(z > 500, above, torch.where(z < -500, below, inside)).sum(dim=1) + 418.9828872724338 * z.shape[1]


def _katsuura(z):
    powers = 2.0 ** _indices(32, 1, z.device)
    scaled = z[:, :, None] * powers
    fractions = ((scaled - (scaled + 0.5).floor()).abs() / powers).sum(dim=2)
    dim = z.shape[1]
    idx = _indices(dim, 1, z.device)
    product = ((1 + idx * fractions) ** (10 / dim**1.2)).prod(dim=1)
    return (10 / dim**2) * (product - 1)


def _lunacek(z, offset, matrix, *, year):
    dim = z.shape[1]
    s = 1 - 1 / (2 * math.sqrt(dim + 20) - 8.2)
    mu0 = 2.5
    mu1 = -math.sqrt((mu0**2 - 1) / s)
    if year == 2020:
        shifted = 2 * offset.sign() * (z / 10) + mu0
        phase = shifted - mu0
    else:
        phase = 2 * (z * 0.1)
        phase = torch.where(offset < 0, -phase, phase)
        shifted = phase + mu0
    a = (shifted - mu0).square().sum(dim=1)
    b = dim + s * (shifted - mu1).square().sum(dim=1)
    if matrix is not None:
        phase = phase @ matrix.T
    return torch.minimum(a, b) + 10 * (dim - torch.cos(2 * math.pi * phase).sum(dim=1))


def _griewank_rosenbrock(z):
    z = z + 1
    temp = 100 * (z.square() - z.roll(-1, dims=1)).square() + (z - 1).square()
    return (temp.square() / 4000 - temp.cos() + 1).sum(dim=1)


def _expanded_schaffer6(z):
    squares = z.square()
    radius2 = squares + squares.roll(-1, dims=1)
    return (0.5 + (radius2.sqrt().sin().square() - 0.5) / (1 + 0.001 * radius2).square()).sum(dim=1)


def _row_sum(z, *, contiguous):
    """Follow NumPy FP64 summation order for cancellation-sensitive components.

    Frozen hybrid objectives use advanced column indexing, whose NumPy result
    is column-major. Composition rotations produce row-major arrays. NumPy's
    FP64 inner reduction uses eight accumulator lanes on contiguous rows.
    """
    width = z.shape[1]
    if not contiguous or width < 8:
        result = z[:, 0]
        for i in range(1, width):
            result = result + z[:, i]
        return result
    stop = width - width % 8
    lanes = z[:, :8]
    for i in range(8, stop, 8):
        lanes = lanes + z[:, i:i + 8]
    pairs = lanes[:, ::2] + lanes[:, 1::2]
    halves = pairs[:, ::2] + pairs[:, 1::2]
    result = halves[:, 0] + halves[:, 1]
    for i in range(stop, width):
        result = result + z[:, i]
    return result


def _happycat(z, *, contiguous=True):
    z = z - 1
    r2 = _row_sum(z.square(), contiguous=contiguous)
    return (r2 - z.shape[1]).abs()**0.25 + (0.5 * r2 + z.sum(dim=1)) / z.shape[1] + 0.5


def _hgbat(z, *, contiguous=True):
    z = z - 1
    r2 = _row_sum(z.square(), contiguous=contiguous)
    total = _row_sum(z, contiguous=contiguous)
    return (r2.square() - total.square()).abs().sqrt() + (0.5 * r2 + total) / z.shape[1] + 0.5


# Shrink rates of the common CEC component functions. The pre-rotation
# transform for a whole component and the per-segment hybrid transform
# deliberately apply the rate at different stages.
_COMPONENTS = {
    'zakharov': (_zakharov, 1), 'levy': (_levy, 1), 'bent_cigar': (_bent_cigar, 1),
    'elliptic': (_elliptic, 1), 'discus': (_discus, 1), 'ackley': (_ackley, 1),
    'expanded_schaffer6': (_expanded_schaffer6, 1), 'schaffer_f7': (_schaffer_f7, 1),
    'schwefel': (_schwefel, 10), 'griewank': (_griewank, 6), 'rastrigin': (_rastrigin, 0.0512),
    'rosenbrock': (_rosenbrock, 0.02048), 'happycat': (_happycat, 0.05), 'hgbat': (_hgbat, 0.05),
    'katsuura': (_katsuura, 0.05), 'griewank_rosenbrock': (_griewank_rosenbrock, 0.05),
    'weierstrass': (_weierstrass, 0.005),
}


def _scaled_component(name, z, *, contiguous=True):
    function, rate = _COMPONENTS[name]
    if name in ('hgbat', 'happycat'):
        return function(z * rate, contiguous=contiguous)
    return function(z * rate)


# (functions, lambda, delta) for the CEC2020 compositions in the source.
_COMPOSITIONS_2020 = {
    8: (('rastrigin', 'griewank', 'schwefel'), (1, 10, 1), (10, 20, 30)),
    9: (('ackley', 'elliptic', 'griewank', 'rastrigin'), (10, 1e-6, 10, 1), (10, 20, 30, 40)),
    10: (('rastrigin', 'happycat', 'ackley', 'discus', 'rosenbrock'), (10, 1, 10, 1e-6, 1), (10, 20, 30, 40, 50)),
}


def _torch_cpu_row_sum(x, lanes):
    """Reproduce ATen SumKernel's FP64 contiguous inner sum for D <= 20.

    Its four independent accumulators reduce SIMD vectors, then a scalar
    tail is accumulated before the horizontal sum of the vector lanes.
    """
    width = x.shape[1]
    if width < lanes:
        lanes = 1
    stop = width - width % lanes
    vectors = x[:, :stop].split(lanes, dim=1)
    full = len(vectors) - len(vectors) % 4
    if full:
        partial = list(vectors[:4])
        for start in range(4, full, 4):
            partial = [a + b for a, b in zip(partial, vectors[start:start + 4])]
        for tail in vectors[full:]:
            partial[0] = partial[0] + tail
        acc = partial[0] + partial[1] + partial[2] + partial[3]
    else:
        acc = vectors[0]
        for tail in vectors[1:]:
            acc = acc + tail
    if stop == width:
        result = acc[:, 0]
        begin = 1
    else:
        result = x[:, stop]
        for i in range(stop + 1, width):
            result = result + x[:, i]
        begin = 0
    for i in range(begin, lanes):
        result = result + acc[:, i]
    return result


@lru_cache(maxsize=1)
def _torch_cpu_lanes():
    # Detect the compiled CPU kernel, which can differ from the CPU's widest
    # available ISA. This runs only at landscape setup and never scores points.
    generator = torch.Generator(device='cpu').manual_seed(20261125)
    rows = torch.randn((100, 20), generator=generator, device='cpu', dtype=torch.float64)
    for lanes in (8, 4, 2, 1, 16):
        if all(torch.equal(x.sum(dim=1), _torch_cpu_row_sum(x, lanes))
               for x in (rows, rows[:, :10], rows[:, :8], rows[:, :4])):
            return lanes
    raise RuntimeError('Unsupported CPU FP64 sum order for the frozen CEC2022 reference')


def _install_torch_cancellation_sums(source):
    lanes = _torch_cpu_lanes()

    def hgbat(z):
        tmp = z - 1
        r2 = _torch_cpu_row_sum(tmp.square(), lanes)
        total = _torch_cpu_row_sum(tmp, lanes)
        return (r2.square() - total.square()).abs().pow(0.5) + (0.5 * r2 + total) / z.shape[1] + 0.5

    def happycat(z):
        tmp = z - 1
        r2 = _torch_cpu_row_sum(tmp.square(), lanes)
        total = _torch_cpu_row_sum(tmp, lanes)
        return (r2 - z.shape[1]).abs().pow(0.25) + (0.5 * r2 + total) / z.shape[1] + 0.5

    source.hgbat_func = hgbat
    source.happycat_func = happycat


def _make_2020(source, device):
    dim, number = source.D, source.func_num
    shift = torch.tensor(source.O, device=device, dtype=torch.float64).reshape(-1, dim)
    # Basic and hybrid variants only use the first D x D matrix.
    matrices = torch.tensor(source.Mat, device=device, dtype=torch.float64).reshape(-1, dim, dim)
    offset, matrix = shift[0], matrices[0]
    if number == 1:
        return lambda x: 100 + _bent_cigar((x - offset) @ matrix.T)
    if number == 2:
        return lambda x: 1100 + _schwefel(10 * ((x - offset) @ matrix.T))
    if number == 3:
        return lambda x: 700 + _lunacek(x - offset, offset, matrix, year=2020)
    if number == 4:
        return lambda x: 1900 + _griewank_rosenbrock((0.05 * (x - offset)) @ matrix.T)
    if number <= 7:
        offset_value, names = {
            5: (1700, ('schwefel', 'rastrigin', 'elliptic')),
            6: (1600, ('expanded_schaffer6', 'hgbat', 'rosenbrock', 'schwefel')),
            7: (2100, ('expanded_schaffer6', 'hgbat', 'rosenbrock', 'schwefel', 'elliptic')),
        }[number]
        indices = [torch.tensor(index, dtype=torch.long, device=device) for index in source.sub_indices]

        def hybrid(x):
            z = (x - offset) @ matrix.T
            return sum((_scaled_component(name, z[:, index], contiguous=False) for name, index in zip(names, indices)), offset_value)
        return hybrid

    names, scales, deltas = _COMPOSITIONS_2020[number]
    n = len(names)
    delta = torch.tensor(deltas, dtype=torch.float64, device=device)
    scale = torch.tensor(scales, dtype=torch.float64, device=device)
    bias = 100 * _indices(n, 0, device)
    base = {8: 2200, 9: 2400, 10: 2500}[number]

    def composition(x):
        diffs = x[:, None, :] - shift[None, :n]
        d2 = diffs.square().sum(dim=2)
        log_w = -(d2.sqrt() + 1e-10).log() - d2 / (2.0 * dim * delta.square())
        weights = (log_w - log_w.amax(dim=1, keepdim=True)).exp()
        weights = weights / weights.sum(dim=1, keepdim=True)
        fit = torch.stack([_scaled_component(name, diffs[:, i] @ matrices[i].T)
                           for i, name in enumerate(names)], dim=1)
        return base + (weights * (scale * fit + bias)).sum(dim=1)
    return composition


def _make_2026(module, source, device):
    number = source.source_func_num
    matrices = torch.tensor(source.M, device=device, dtype=torch.float64)
    offsets = torch.tensor(source.OShift, device=device, dtype=torch.float64)
    shuffles = None if source.SS is None else torch.tensor(source.SS, device=device, dtype=torch.long)
    dim = source.D

    def build_hybrid(hybrid_number, offset, matrix, shuffle):
        ratios, names = module._HYBRID_SPECS[hybrid_number]
        lengths = [math.ceil(ratio * dim) for ratio in ratios[:-1]]
        lengths.append(dim - sum(lengths))

        def hybrid(x):
            shuffled = ((x - offset) @ matrix.T)[:, shuffle]
            values = x.new_zeros((x.shape[0],))
            for name, segment in zip(names, shuffled.split(lengths, dim=1)):
                width = segment.shape[1]
                if name == 'schaffer_f7':
                    # The official C workspace aliases the shuffled prefix.
                    values += _schaffer_f7(shuffled[:, :width])
                elif name == 'bi_rastrigin':
                    values += _lunacek(segment, offset[:width], None, year=2026)
                else:
                    values += _scaled_component(name, segment, contiguous=False)
            return values
        return hybrid

    def build_component(name, offset, matrix, shuffle):
        if name.startswith('hybrid'):
            return build_hybrid(10 + int(name.removeprefix('hybrid')), offset, matrix, shuffle)
        function, rate = _COMPONENTS[name]
        return lambda x: function(((x - offset) * rate) @ matrix.T)

    if number <= 10:
        if number == 6:
            # This function uses the original executable's unrotated workspace.
            fn = lambda x: _schaffer_f7(x - offsets[0])
        elif number == 7:
            fn = lambda x: _lunacek(x - offsets[0], offsets[0], matrices, year=2026)
        else:
            names = {1: 'bent_cigar', 3: 'zakharov', 4: 'rosenbrock', 5: 'rastrigin',
                     8: 'rastrigin', 9: 'levy', 10: 'schwefel'}
            fn = build_component(names[number], offsets[0], matrices, None)
    elif number <= 20:
        fn = build_hybrid(number, offsets[0], matrices, shuffles)
    else:
        deltas, biases, specs = module._COMPOSITION_SPECS[number]
        delta = torch.tensor(deltas, device=device, dtype=torch.float64)
        components = [build_component(name, offsets[i], matrices[i], None if shuffles is None else shuffles[i])
                      for i, (name, scale) in enumerate(specs)]

        def fn(x):
            diff = x[:, None, :] - offsets[None, :len(specs)]
            distance = diff.square().sum(dim=2)
            weights = torch.where(distance != 0,
                                  distance.pow(-0.5) * (-distance / (2 * dim * delta.square())).exp(),
                                  1e99)
            weights = torch.where(weights.amax(dim=1, keepdim=True) == 0, 1.0, weights)
            weights = weights / weights.sum(dim=1, keepdim=True)
            fit = torch.stack([scale * component(x) + bias for (_, scale), component, bias
                               in zip(specs, components, biases)], dim=1)
            return (weights * fit).sum(dim=1)

    return lambda x: fn(x) + source.optimum


def make_cec_gpu(assets, suite, function, dimension, device):
    """Return a device-resident callable on native-domain [candidates, D] FP64 rows."""
    if suite not in ('cec2020', 'cec2022', 'cec2026'):
        raise ValueError(f'Unsupported CEC suite {suite!r}')
    package = _asset_package(Path(assets).resolve())
    module = importlib.import_module(f'{package}.cec.{suite}')
    source = getattr(module, f'create_{suite}_problem')(int(function), dimension)
    device = torch.device(device)
    if suite == 'cec2020':
        return _make_2020(source, device)
    if suite == 'cec2026':
        return _make_2026(module, source, device)
    # Every temporary in the frozen 2022 implementation already follows x.device.
    # Move its fixed shift vectors, rotations and shuffle indices just once.
    for attr in ('OShift', 'M', 'SS'):
        value = getattr(source, attr)
        if value is not None:
            setattr(source, attr, value.to(device))
    if source.func_num in (6, 7, 8, 10, 12):
        _install_torch_cancellation_sums(source)
    return source.func
