from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import tomllib


_SOURCE_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.toml"
_PACKAGED_DEFAULT_CONFIG = Path(__file__).resolve().with_name("default.toml")
DEFAULT_CONFIG = _SOURCE_DEFAULT_CONFIG if _SOURCE_DEFAULT_CONFIG.is_file() else _PACKAGED_DEFAULT_CONFIG


@dataclass(frozen=True)
class Paths:
    output: Path


@dataclass(frozen=True)
class SuiteConfig:
    functions: tuple[int, ...]
    dimensions: tuple[int, ...]
    instances: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    algorithms: tuple[str, ...]
    suite_configs: dict[str, SuiteConfig]
    repeats: tuple[int, ...]
    budget: int
    default_generations: int
    default_population_size: int
    base_seed: int
    device: str
    paths: Paths
    checkpoints: dict[str, Path] = field(default_factory=dict)
    budget_overrides: dict[str, int] = field(default_factory=dict)

    def budget_for(self, algorithm: str) -> int:
        return self.budget_overrides.get(algorithm, self.budget)

    def for_algorithm(self, algorithm: str) -> ExperimentConfig:
        return replace(self, budget=self.budget_for(algorithm))

    @property
    def suites(self) -> tuple[str, ...]:
        return tuple(self.suite_configs)

    def seed_for(self, function: int, instance: int | None, repeat: int) -> int:
        instance_component = 0 if instance is None else instance * 1_000
        return self.base_seed + function * 100_000 + instance_component + repeat


def _positive(values: tuple[int, ...], label: str, *, allow_zero: bool = False) -> None:
    floor = 0 if allow_zero else 1
    if not values or any(value < floor for value in values):
        raise ValueError(f"{label} must be non-empty and >= {floor}: {values}")


def _int_tuple(value, label: str) -> tuple[int, ...]:
    if isinstance(value, str):
        values = parse_int_set(value)
    elif isinstance(value, list):
        values = tuple(int(item) for item in value)
    else:
        raise TypeError(f"{label} must be an integer list or range string")
    return values


def load_config(path: str | Path = DEFAULT_CONFIG) -> ExperimentConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    exp = raw["experiment"]
    paths = raw["paths"]
    raw_suites = raw.get("suites", {})
    if not raw_suites:
        raise ValueError("at least one [suites.<name>] table is required")

    # A source checkout resolves relative paths beside its editable TOML. An
    # installed wheel has no project root, so its bundled default writes below
    # the directory where the CLI was launched.
    relative_base = Path.cwd() if config_path == _PACKAGED_DEFAULT_CONFIG else config_path.parent

    def resolved(value: str) -> Path:
        candidate = Path(value).expanduser()
        return candidate.resolve() if candidate.is_absolute() else (relative_base / candidate).resolve()

    suite_configs: dict[str, SuiteConfig] = {}
    for raw_name, raw_suite in raw_suites.items():
        name = str(raw_name).lower()
        functions = _int_tuple(raw_suite["functions"], f"suites.{name}.functions")
        dimensions = _int_tuple(raw_suite["dimensions"], f"suites.{name}.dimensions")
        instances = (
            _int_tuple(raw_suite["instances"], f"suites.{name}.instances")
            if "instances" in raw_suite
            else None
        )
        _positive(functions, f"suites.{name}.functions")
        _positive(dimensions, f"suites.{name}.dimensions")
        if instances is not None:
            _positive(instances, f"suites.{name}.instances", allow_zero=True)
        suite_configs[name] = SuiteConfig(functions, dimensions, instances)

    config = ExperimentConfig(
        algorithms=tuple(str(x).lower() for x in exp["algorithms"]),
        suite_configs=suite_configs,
        repeats=_int_tuple(exp["repeats"], "experiment.repeats"),
        budget=int(exp["budget"]),
        default_generations=int(exp["default_generations"]),
        default_population_size=int(exp["default_population_size"]),
        base_seed=int(exp["base_seed"]),
        device=str(exp.get("device", "cpu")),
        paths=Paths(
            output=resolved(paths["output"]),
        ),
        checkpoints={
            str(name).lower(): resolved(value)
            for name, value in raw.get("checkpoints", {}).items()
        },
        budget_overrides={str(k).lower(): int(v) for k, v in exp.get("budget_overrides", {}).items()},
    )
    _positive(config.repeats, "repeats", allow_zero=True)
    if config.budget <= 0 or config.default_generations <= 0:
        raise ValueError("budget and default_generations must be positive")
    if any(value <= 0 for value in config.budget_overrides.values()):
        raise ValueError("algorithm budget overrides must be positive")
    return config


def parse_int_set(raw: str) -> tuple[int, ...]:
    values: set[int] = set()
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            left, right = item.split("-", 1)
            values.update(range(int(left), int(right) + 1))
        else:
            values.add(int(item))
    return tuple(sorted(values))
