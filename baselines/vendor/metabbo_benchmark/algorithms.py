from __future__ import annotations

from dataclasses import dataclass, replace
import importlib.resources as resources
from pathlib import Path
import pickle
from types import SimpleNamespace
from typing import Any

from .config import ExperimentConfig


CONTINUOUS_LLM_SUITES = frozenset({
    "bbob", "bbobv1", "cec2008", "cec2013", "cec2020", "cec2022",
    "cec2026",
})
CONTINUOUS_A2M_SUITES = CONTINUOUS_LLM_SUITES
MIXED_VARIABLE_SUITES = frozenset({"mvbbob", "mvbbobv1", "eopccv"})
A2M_ABLATION_CONTINUOUS_SUITES = frozenset({
    "bbobv1", "cec2020", "cec2022", "cec2026",
})
A2M_ABLATION_MIXED_SUITES = frozenset({"mvbbobv1", "eopccv"})
A2M_ABLATION_CONTINUOUS_SUITE_DIMENSIONS = (
    ("bbobv1", frozenset({20, 50, 100, 200, 500})),
    ("cec2020", frozenset({10, 20})),
    ("cec2022", frozenset({10, 20})),
    ("cec2026", frozenset({30})),
)
A2M_ABLATION_MIXED_SUITE_DIMENSIONS = (
    ("mvbbobv1", frozenset({20, 50, 100, 200, 500})),
    ("eopccv", frozenset({10})),
)
A2M_ABLATION_CONTINUOUS = (
    "a2m_continue_online_only",
    "a2m_continue_pretrain_only",
    "a2m_continue_v2",
)
A2M_ABLATION_MIXED = (
    "a2m_mix_online_only",
    "a2m_mix_pretrain_only",
    "a2m_mix_v2",
)
A2M_CONTINUE_CHECKPOINT_VARIANTS = (
    *(f"a2m_continue_full_outer{outer}" for outer in (100, 110, 120, 130, 140, 150)),
    "a2m_continue_gtde150_only",
    "a2m_continue_gp_logei_ga_only",
    "a2m_continue_projected_lion_only",
)

NEW_DS_CONTINUOUS_HEURISTICS = (
    *(f"eoh_continue_deepseek{index}" for index in range(1, 6)),
    *(f"meoh_continue_deepseek{index}" for index in range(1, 6)),
    *(f"llm_continue{index}" for index in range(1, 4)),
)
NEW_DS_MIXED_HEURISTICS = tuple(
    f"llm_mix{index}" for index in range(1, 4)
)
ORIGINAL_EXPENSIVE_DS_HEURISTICS = (
    "eoh_eop_deepseek",
    "llm_eop_deepseek",
    "meoh_eop_deepseek",
    "reevo_eop_deepseek",
)
ADDITIONAL_EXPENSIVE_DS_HEURISTICS = (
    *(f"eoh_eop_deepseek{index}" for index in range(1, 5)),
    *(f"meoh_eop_deepseek{index}" for index in range(1, 5)),
)
EXPENSIVE_DS_HEURISTICS = (
    *ORIGINAL_EXPENSIVE_DS_HEURISTICS,
    *ADDITIONAL_EXPENSIVE_DS_HEURISTICS,
)

ALGORITHM_DISPLAY_NAMES = {
    "pom": "POM",
    "a2m_continue": "A2M_continue",
    "a2m_mix": "A2M_mix",
    "a2m_eop": "A2M_eop",
    "a2m_eop_v2": "A2M_eop_v2",
    "a2m_continue_online_only": "A2M_continue (online-only)",
    "a2m_continue_pretrain_only": "A2M_continue (pretrain-only)",
    "a2m_continue_v2": "A2M_continue_v2 (full)",
    "a2m_mix_online_only": "A2M_mix (online-only)",
    "a2m_mix_pretrain_only": "A2M_mix (pretrain-only)",
    "a2m_mix_v2": "A2M_mix_v2 (full)",
    "a2m_continue_gtde150_only": "A2M_continue (GTDE150-only)",
    "a2m_continue_gp_logei_ga_only": "A2M_continue (GP-LogEI-GA-only)",
    "a2m_continue_projected_lion_only": "A2M_continue (Projected-Lion-only)",
    "eoh_continue_deepseek": "EoH_continue_deepseek",
    "meoh_continue_deepseek": "MEoH_continue_deepseek",
    "reevo_continue_deepseek": "ReEvo_continue_deepseek",
    "eoh_mix_deepseek": "EoH_mix_deepseek",
    "meoh_mix_deepseek": "MEoH_mix_deepseek",
    "reevo_mix_deepseek": "ReEvo_mix_deepseek",
    "eoh_continue_gpt": "EoH_continue_gpt",
    "meoh_continue_gpt": "MEoH_continue_gpt",
    "reevo_continue_gpt": "ReEvo_continue_gpt",
    "eoh_mix_gpt": "EoH_mix_gpt",
    "meoh_mix_gpt": "MEoH_mix_gpt",
    "reevo_mix_gpt": "ReEvo_mix_gpt",
    "pso_mv": "PSO_mv",
    "demv": "DEMV",
    "gtde1": "GTDE1",
    "eoh_eop_deepseek": "EoH_eop_deepseek",
    "llm_eop_deepseek": "LLM_eop_deepseek",
    "meoh_eop_deepseek": "MEoH_eop_deepseek",
    "reevo_eop_deepseek": "ReEvo_eop_deepseek",
    "turbo1": "TuRBO-1",
    "gp_logei": "GP-logEI",
    "sacc_eam_ii": "SACC-EAM-II",
    "sade_atdsc": "SADE-ATDSC",
    "sade_sammon": "SADE-Sammon",
    "sa_coso": "SA-COSO",
    "sade_amss": "SADE-AMSS",
    "samso": "SAMSO",
}

ALGORITHM_DISPLAY_NAMES.update({
    f"a2m_continue_full_outer{outer}": f"A2M_continue Full outer{outer}"
    for outer in (100, 110, 120, 130, 140, 150)
})

ALGORITHM_DISPLAY_NAMES.update({
    name: (
        name.replace("eoh_", "EoH_", 1)
        .replace("meoh_", "MEoH_", 1)
        .replace("llm_", "LLM_", 1)
    )
    for name in NEW_DS_CONTINUOUS_HEURISTICS + NEW_DS_MIXED_HEURISTICS
})
ALGORITHM_DISPLAY_NAMES.update({
    name: (
        name.replace("eoh_", "EoH_", 1)
        .replace("meoh_", "MEoH_", 1)
    )
    for name in ADDITIONAL_EXPENSIVE_DS_HEURISTICS
})


def algorithm_display_name(name: str) -> str:
    """Return the publication-facing name while preserving canonical IDs."""
    return ALGORITHM_DISPLAY_NAMES.get(name.lower(), name)


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    agent_name: str | None
    optimizer_name: str | None
    population_size: int | None
    supported_dimensions: frozenset[int] | None
    generation_mode: str = "steps"
    builtin_checkpoint: bool = True
    note: str = ""
    runtime_device: str = "configured"
    native_cost_semantics: str = "regret_if_optimum_known"
    backend: str = "metaevobox"
    optimizer_family: str | None = None
    checkpoint_variant: str | None = None
    checkpoint_resource: str | None = None
    policy_checkpoint_package: str | None = None
    policy_checkpoint_resource: str | None = None
    policy_checkpoint_outer: int | None = None
    config_resource: str | None = None
    supported_suites: frozenset[str] | None = None
    supported_suite_dimensions: tuple[
        tuple[str, frozenset[int]], ...
    ] = ()
    ssft_interval: int | None = None
    ssft_adapt_lr: float = 1.0e-4
    ssft_loss_eps: float = 1.0e-12
    ssft_elite_position_eps: float = 1.0e-8
    ssft_elites_ratio: float = 0.1
    ssft_bp_interval: int = 1
    required_module: str | tuple[str, ...] | None = None
    required_budget: int | None = None

    def supports_dimension(self, dimension: int) -> bool:
        return self.supported_dimensions is None or dimension in self.supported_dimensions

    def supports_suite(self, suite: str) -> bool:
        return self.supported_suites is None or suite in self.supported_suites

    def supports_suite_dimension(self, suite: str, dimension: int) -> bool:
        if not self.supports_dimension(dimension):
            return False
        for constrained_suite, dimensions in self.supported_suite_dimensions:
            if suite == constrained_suite:
                return dimension in dimensions
        return not self.supported_suite_dimensions

    def execution_device(self, configured_device: str) -> str:
        return configured_device if self.runtime_device == "configured" else self.runtime_device


ALGORITHMS: dict[str, AlgorithmSpec] = {
    "rnnopt": AlgorithmSpec(
        "rnnopt", "RNNOPT", "RNNOPT_Optimizer", None, frozenset({10}),
        generation_mode="native",
        note="Checkpoint LSTM input/output is tied to 10D; MetaEvoBox rollout is CPU-only.",
        runtime_device="cpu",
    ),
    "b2opt": AlgorithmSpec(
        "b2opt", "B2OPT", "B2OPT_Optimizer", 100, frozenset({10}),
        note="Checkpoint policy contains dimension-dependent linear layers.",
    ),
    "lde": AlgorithmSpec("lde", "LDE", "LDE_Optimizer", 50, None),
    "lga": AlgorithmSpec(
        "lga", "LGA", "LGA_Optimizer", 16, None, builtin_checkpoint=False,
        note="MetaBox 2.0.2 does not ship an LGA checkpoint.",
    ),
    "les": AlgorithmSpec(
        "les", "LES", "LES_Optimizer", 16, None,
        generation_mode="injected_skip",
        native_cost_semantics="raw_objective",
        note="MetaEvoBox LES logs raw objective values rather than subtracting the optimum.",
    ),
    "rlepso": AlgorithmSpec("rlepso", "RLEPSO", "RLEPSO_Optimizer", 100, None),
    "rldas": AlgorithmSpec(
        "rldas", "RLDAS", "RLDAS_Optimizer", 170, frozenset({10}),
        generation_mode="native",
        note="Actor move embedders are tied to 10D; MetaEvoBox rollout is CPU-only.",
        runtime_device="cpu",
    ),
    "evotf": AlgorithmSpec(
        "evotf", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="evosax",
        note=(
            "Bundled evosax EvoTF_ES with the 2024_03_SNES_small checkpoint; "
            "network weights are shared across population and dimension axes."
        ),
    ),
    "a2m_continue": AlgorithmSpec(
        "a2m_continue", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="a2m_continue",
        checkpoint_variant="history_pom_outer110",
        checkpoint_resource="checkpoints/history_pom_outer110.pt",
        supported_suites=CONTINUOUS_A2M_SUITES,
        note=(
            "Frozen Coordinate-Set Dynamic-Gate Learned-CR History-POM "
            "continuous outer110 checkpoint with population 100 and K=5 history."
        ),
    ),
    "a2m_mix": AlgorithmSpec(
        "a2m_mix", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="a2m_continue",
        checkpoint_variant="history_pom_mv_outer110",
        checkpoint_resource="checkpoints/history_pom_mv_outer110.pt",
        supported_suites=MIXED_VARIABLE_SUITES,
        note=(
            "Frozen Coordinate-Set Dynamic-Gate Learned-CR History-POM "
            "mixed-variable outer110 checkpoint with population 100 and K=5 history."
        ),
    ),
    "a2m_eop": AlgorithmSpec(
        "a2m_eop", None, None, 100,
        frozenset({10, 20, 30, 50, 100, 200, 500}),
        native_cost_semantics="raw_objective",
        backend="a2m_eop",
        checkpoint_variant="x2y_transformer_pretrain",
        checkpoint_resource="checkpoints/x2y_transformer_pretrain.pt",
        policy_checkpoint_package="a2m_continue_mix",
        policy_checkpoint_resource="checkpoints/history_pom_outer110.pt",
        policy_checkpoint_outer=110,
        supported_suites=frozenset({
            "bbobv1", "cec2020", "cec2022", "cec2026",
        }),
        required_budget=300,
        note=(
            "FE300 A2M_eop: History-POM outer110 proposes 100 proxy candidates; "
            "an online-finetuned X-to-Y model selects 3 predicted-best and 2 "
            "diverse points for each five-FE real batch."
        ),
    ),
    "a2m_eop_v2": AlgorithmSpec(
        "a2m_eop_v2", None, None, 100,
        frozenset({10, 20, 30, 50, 100, 200, 500}),
        native_cost_semantics="raw_objective",
        backend="a2m_eop",
        checkpoint_variant="x2y_transformer_pretrain_with_continuous_full_outer130",
        checkpoint_resource="checkpoints/x2y_transformer_pretrain.pt",
        policy_checkpoint_package="a2m_continue_mix",
        policy_checkpoint_resource="checkpoints/continuous_full.pt",
        policy_checkpoint_outer=130,
        supported_suites=frozenset({
            "bbobv1", "cec2020", "cec2022", "cec2026",
        }),
        required_budget=300,
        note=(
            "FE300 A2M_eop_v2: continuous Full outer130 History-POM proposes "
            "100 proxy candidates; an online-finetuned X-to-Y model selects 3 "
            "predicted-best and 2 diverse points per five-FE real batch."
        ),
    ),
    "pom": AlgorithmSpec(
        "pom", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="pom",
        checkpoint_variant="pom_m_release",
        checkpoint_resource="checkpoints/pom_m_release.pth",
        note=(
            "Official released medium POM/GB_GLHF checkpoint with population "
            "100, float32 inference, and dimension-independent weights."
        ),
    ),
    "turbo1": AlgorithmSpec(
        "turbo1", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="turbo",
        supported_suites=CONTINUOUS_LLM_SUITES,
        required_module=("botorch", "gpytorch"),
        note=(
            "BoTorch TuRBO-1 with a 100-point scrambled Sobol initial design, "
            "batch-four Thompson sampling, and exact FE accounting."
        ),
    ),
    "gp_logei": AlgorithmSpec(
        "gp_logei", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="gp_logei",
        supported_suites=CONTINUOUS_LLM_SUITES,
        required_module=("botorch", "gpytorch"),
        note=(
            "Robust BoTorch GP-qLogEI with a 100-point scrambled Sobol "
            "design, batch-four acquisition, and multi-stage GP fallback."
        ),
    ),
    "sacc_eam_ii": AlgorithmSpec(
        "sacc_eam_ii", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="expensive_surrogate",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        note=(
            "SACC-EAM-II FE300 adaptation with a fixed 100-point global "
            "surrogate archive and budgeted RDG2 grouping."
        ),
    ),
    "sade_atdsc": AlgorithmSpec(
        "sade_atdsc", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="expensive_surrogate",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        note="SADE-ATDSC Python port with a 100-point LHS design.",
    ),
    "sade_sammon": AlgorithmSpec(
        "sade_sammon", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="expensive_surrogate",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        note=(
            "SADE-Sammon Python port adapted from native 2D initialization "
            "to a 100-point LHS design for the FE300 protocol."
        ),
    ),
    "sa_coso": AlgorithmSpec(
        "sa_coso", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="saea",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        required_module="saea_algorithms",
        note="SA-COSO Python FE300 protocol implementation with 100 LHS samples.",
    ),
    "sade_amss": AlgorithmSpec(
        "sade_amss", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="saea",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        required_module="saea_algorithms",
        note="SADE-AMSS Python FE300 protocol implementation with 100 LHS samples.",
    ),
    "samso": AlgorithmSpec(
        "samso", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="saea",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        required_module="saea_algorithms",
        note="SAMSO Python FE300 protocol implementation with 100 LHS samples.",
    ),
    "eoh_continue_deepseek": AlgorithmSpec(
        "eoh_continue_deepseek", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_deepseek",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        note="New continuous heuristic generated by the DeepSeek EoH workflow.",
    ),
    "meoh_continue_deepseek": AlgorithmSpec(
        "meoh_continue_deepseek", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_deepseek",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        note="New continuous heuristic generated by the DeepSeek MEoH workflow.",
    ),
    "reevo_continue_deepseek": AlgorithmSpec(
        "reevo_continue_deepseek", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_deepseek",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        note="New continuous heuristic generated by the DeepSeek ReEvo workflow.",
    ),
    "eoh_mix_deepseek": AlgorithmSpec(
        "eoh_mix_deepseek", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_deepseek",
        runtime_device="cpu",
        supported_suites=MIXED_VARIABLE_SUITES,
        note="New mixed-variable heuristic generated by the DeepSeek EoH workflow.",
    ),
    "meoh_mix_deepseek": AlgorithmSpec(
        "meoh_mix_deepseek", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_deepseek",
        runtime_device="cpu",
        supported_suites=MIXED_VARIABLE_SUITES,
        note="New mixed-variable heuristic generated by the DeepSeek MEoH workflow.",
    ),
    "reevo_mix_deepseek": AlgorithmSpec(
        "reevo_mix_deepseek", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_deepseek",
        runtime_device="cpu",
        supported_suites=MIXED_VARIABLE_SUITES,
        note="New mixed-variable heuristic generated by the DeepSeek ReEvo workflow.",
    ),
    "eoh_continue_gpt": AlgorithmSpec(
        "eoh_continue_gpt", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_gpt",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        note="Continuous heuristic generated by the GPT EoH workflow.",
    ),
    "meoh_continue_gpt": AlgorithmSpec(
        "meoh_continue_gpt", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_gpt",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        note="Continuous heuristic generated by the GPT MEoH workflow.",
    ),
    "reevo_continue_gpt": AlgorithmSpec(
        "reevo_continue_gpt", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_gpt",
        runtime_device="cpu",
        supported_suites=CONTINUOUS_LLM_SUITES,
        note="Continuous heuristic generated by the GPT ReEvo workflow.",
    ),
    "eoh_mix_gpt": AlgorithmSpec(
        "eoh_mix_gpt", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_gpt",
        runtime_device="cpu",
        supported_suites=MIXED_VARIABLE_SUITES,
        note="Mixed-variable heuristic generated by the GPT EoH workflow.",
    ),
    "meoh_mix_gpt": AlgorithmSpec(
        "meoh_mix_gpt", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_gpt",
        runtime_device="cpu",
        supported_suites=MIXED_VARIABLE_SUITES,
        note="Mixed-variable heuristic generated by the GPT MEoH workflow.",
    ),
    "reevo_mix_gpt": AlgorithmSpec(
        "reevo_mix_gpt", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_gpt",
        runtime_device="cpu",
        supported_suites=MIXED_VARIABLE_SUITES,
        note="Mixed-variable heuristic generated by the GPT ReEvo workflow.",
    ),
    "les_md_baseline": AlgorithmSpec(
        "les_md_baseline", None, None, 200, None,
        native_cost_semantics="raw_objective",
        backend="metadistill",
        optimizer_family="les",
        checkpoint_variant="baseline",
        checkpoint_resource="checkpoints/baselines/les_metabbo.pt",
        config_resource="configs/les_config.json",
        note="MetaDistill repository's MetaBBO-trained LES baseline checkpoint.",
    ),
    "lde_md_baseline": AlgorithmSpec(
        "lde_md_baseline", None, None, 200, None,
        native_cost_semantics="raw_objective",
        backend="metadistill",
        optimizer_family="lde",
        checkpoint_variant="baseline",
        checkpoint_resource="checkpoints/baselines/lde_policy_gradient.pt",
        config_resource="configs/lde_pg_pop200_d10_sample_h64.json",
        note="MetaDistill repository's policy-gradient LDE baseline checkpoint.",
    ),
    "lga_md_baseline": AlgorithmSpec(
        "lga_md_baseline", None, None, 200, None,
        native_cost_semantics="raw_objective",
        backend="metadistill",
        optimizer_family="lga",
        checkpoint_variant="baseline",
        checkpoint_resource="checkpoints/baselines/lga_metabbo.pt",
        config_resource="configs/lga_config.json",
        note="MetaDistill repository's 640-parameter MetaBBO-trained LGA checkpoint.",
    ),
    "pom_md_baseline": AlgorithmSpec(
        "pom_md_baseline", None, None, 200, None,
        native_cost_semantics="raw_objective",
        backend="metadistill",
        optimizer_family="pom",
        checkpoint_variant="baseline",
        checkpoint_resource="checkpoints/baselines/pom_original.pt",
        config_resource="configs/pom_config.json",
        note="Original POM baseline checkpoint distributed by MetaDistill.",
    ),
    "metadistill_les": AlgorithmSpec(
        "metadistill_les", None, None, 200, None,
        native_cost_semantics="raw_objective",
        backend="metadistill",
        optimizer_family="les",
        checkpoint_variant="bbob_distilled",
        checkpoint_resource="checkpoints/metadistill/bbob/les.pt",
        config_resource="configs/les_d10_pop200.json",
    ),
    "metadistill_lde": AlgorithmSpec(
        "metadistill_lde", None, None, 200, None,
        native_cost_semantics="raw_objective",
        backend="metadistill",
        optimizer_family="lde",
        checkpoint_variant="bbob_distilled",
        checkpoint_resource="checkpoints/metadistill/bbob/lde.pt",
        config_resource="configs/lde_d10_pop200.json",
    ),
    "metadistill_lga": AlgorithmSpec(
        "metadistill_lga", None, None, 200, None,
        native_cost_semantics="raw_objective",
        backend="metadistill",
        optimizer_family="lga",
        checkpoint_variant="bbob_distilled",
        checkpoint_resource="checkpoints/metadistill/bbob/lga.pt",
        config_resource="configs/lga_d10_pop200_parentsoft_tau1.json",
    ),
    "metadistill_pom": AlgorithmSpec(
        "metadistill_pom", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="metadistill",
        optimizer_family="pom",
        checkpoint_variant="bbob_distilled",
        checkpoint_resource="checkpoints/metadistill/bbob/pom.pt",
        config_resource="configs/pom_d10_pop100_eval.json",
        note=(
            "BBOB-distilled POM checkpoint evaluated with population 100; "
            "the distributed checkpoint was trained with population 200."
        ),
    ),
    "jde": AlgorithmSpec(
        "jde", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="traditional",
        runtime_device="cpu",
        note="Self-adaptive differential evolution from the bundled baseline suite.",
    ),
    "gtde": AlgorithmSpec(
        "gtde", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="traditional",
        runtime_device="cpu",
        note="Global-targeting differential evolution with Latin-hypercube initialization.",
    ),
    "gtde1": AlgorithmSpec(
        "gtde1", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="traditional",
        runtime_device="cpu",
        note=(
            "GTDE experiment alias used by configs/gtde1.toml; it runs the "
            "same optimizer as gtde under an independent base seed."
        ),
    ),
    "bspga": AlgorithmSpec(
        "bspga", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="traditional",
        runtime_device="cpu",
        note="BSPGA with tournament selection, SBX, and polynomial mutation.",
    ),
    "gpso": AlgorithmSpec(
        "gpso", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="traditional",
        runtime_device="cpu",
        note="Global PSO with coordinate local search.",
    ),
    "sahlpso": AlgorithmSpec(
        "sahlpso", None, None, 40, None,
        native_cost_semantics="raw_objective",
        backend="traditional",
        runtime_device="cpu",
        note="SAHLPSO starts with 40 particles and reduces its population to 5.",
    ),
    "sdmspso": AlgorithmSpec(
        "sdmspso", None, None, 99, None,
        native_cost_semantics="raw_objective",
        backend="traditional",
        runtime_device="cpu",
        note="Self-adaptive dynamic multi-swarm PSO with 99 particles.",
    ),
    "cpso_s": AlgorithmSpec(
        "cpso_s", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="traditional",
        runtime_device="cpu",
        note="Cooperative PSO using up to ten coordinate groups.",
    ),
    "slpso": AlgorithmSpec(
        "slpso", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="traditional",
        runtime_device="cpu",
        note="Social-learning particle swarm optimization.",
    ),
    "pso_mv": AlgorithmSpec(
        "pso_mv", None, None, 30, None,
        native_cost_semantics="raw_objective",
        backend="traditional",
        runtime_device="cpu",
        supported_suites=MIXED_VARIABLE_SUITES,
        note=(
            "Traditional mixed-variable PSO with continuous velocities and "
            "probability-based discrete sampling."
        ),
    ),
    "demv": AlgorithmSpec(
        "demv", None, None, 100, None,
        native_cost_semantics="raw_objective",
        backend="traditional",
        runtime_device="cpu",
        supported_suites=MIXED_VARIABLE_SUITES,
        note=(
            "Traditional relaxed differential evolution for mixed-variable "
            "benchmarks; discrete repair is applied by the benchmark."
        ),
    ),
}


_A2M_ABLATION_RESOURCES = {
    "a2m_continue_online_only": "checkpoints/shared_online_only.pt",
    "a2m_continue_pretrain_only": "checkpoints/continuous_pretrain_only.pt",
    "a2m_continue_v2": "checkpoints/continuous_full.pt",
    "a2m_mix_online_only": "checkpoints/shared_online_only.pt",
    "a2m_mix_pretrain_only": "checkpoints/mixed_pretrain_only.pt",
    "a2m_mix_v2": "checkpoints/mixed_full.pt",
    "a2m_continue_full_outer100": "checkpoints/continuous_full_outer100.pt",
    "a2m_continue_full_outer110": "checkpoints/continuous_full_outer110.pt",
    "a2m_continue_full_outer120": "checkpoints/continuous_full_outer120.pt",
    # This delivered checkpoint is byte-identical to continuous_full.pt.
    "a2m_continue_full_outer130": "checkpoints/continuous_full.pt",
    "a2m_continue_full_outer140": "checkpoints/continuous_full_outer140.pt",
    "a2m_continue_full_outer150": "checkpoints/continuous_full_outer150.pt",
    "a2m_continue_gtde150_only": "checkpoints/gtde150_only.pt",
    "a2m_continue_gp_logei_ga_only": "checkpoints/gp_logei_ga_only.pt",
    "a2m_continue_projected_lion_only": "checkpoints/projected_lion_only.pt",
}
for _name in (
    A2M_ABLATION_CONTINUOUS
    + A2M_ABLATION_MIXED
    # Omit unrelated A2M checkpoint variants in this bundle.
):
    _continuous = _name not in A2M_ABLATION_MIXED
    if _name in A2M_CONTINUE_CHECKPOINT_VARIANTS:
        from .a2m_ablation_runner import A2M_ABLATION_VARIANTS
        _variant = A2M_ABLATION_VARIANTS[_name].variant
    else:
        _variant = (
            "full"
            if _name.endswith("_v2")
            else "pretrain_only"
            if "pretrain_only" in _name
            else "online_only"
        )
    _checkpoint_study = _name in A2M_CONTINUE_CHECKPOINT_VARIANTS
    ALGORITHMS[_name] = AlgorithmSpec(
        _name,
        None,
        None,
        100,
        None,
        native_cost_semantics="raw_objective",
        backend="a2m_ablation",
        optimizer_family="continuous" if _continuous else "mixed_variable",
        checkpoint_variant=_variant,
        checkpoint_resource=_A2M_ABLATION_RESOURCES[_name],
        supported_suites=(
            CONTINUOUS_A2M_SUITES
            if _checkpoint_study
            else A2M_ABLATION_CONTINUOUS_SUITES
            if _continuous
            else A2M_ABLATION_MIXED_SUITES
        ),
        supported_suite_dimensions=(
            ()
            if _checkpoint_study
            else A2M_ABLATION_CONTINUOUS_SUITE_DIMENSIONS
            if _continuous
            else A2M_ABLATION_MIXED_SUITE_DIMENSIONS
        ),
        note=(
            f"Frozen A2M {_variant.replace('_', '-')} checkpoint; "
            "population 100, K=5 history, and strict configured FE budget."
        ),
    )


for _name in NEW_DS_CONTINUOUS_HEURISTICS + NEW_DS_MIXED_HEURISTICS:
    ALGORITHMS[_name] = AlgorithmSpec(
        _name,
        None,
        None,
        100,
        None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_deepseek",
        runtime_device="cpu",
        supported_suites=(
            CONTINUOUS_LLM_SUITES
            if _name in NEW_DS_CONTINUOUS_HEURISTICS
            else MIXED_VARIABLE_SUITES
        ),
        note="Additional heuristic from the DeepSeek new_DS collection.",
    )


for _name in EXPENSIVE_DS_HEURISTICS:
    ALGORITHMS[_name] = AlgorithmSpec(
        _name,
        None,
        None,
        100,
        None,
        native_cost_semantics="raw_objective",
        backend="llm_heuristic_deepseek",
        runtime_device="cpu",
        supported_suites=(
            frozenset({"bbobv1", "cec2020", "cec2022", "cec2026"})
            if _name in ADDITIONAL_EXPENSIVE_DS_HEURISTICS
            else CONTINUOUS_LLM_SUITES
        ),
        required_budget=(
            300 if _name in ADDITIONAL_EXPENSIVE_DS_HEURISTICS else None
        ),
        note=(
            "DeepSeek-generated surrogate-assisted heuristic for the "
            "continuous expensive-optimization FE300 scenario; numbered "
            "variants are adapted to a common 100-point real initial design."
        ),
    )


# Official MetaDistill evaluation treats SSFT as a separate test-time variant
# of the same distilled checkpoint. Keep j0 under the existing names and expose
# j1/j3/j5 as distinct result paths so static and adapted runs cannot be mixed.
# The official code has two SSFT paths. Torch-native objectives use relative
# mean-fitness improvement; opaque black-box objectives use the candidate-
# position/elite-history loss from the control-task evaluator. The runner
# selects the path from the benchmark's autograd capability at runtime.
for _family in ("les", "lde", "lga", "pom"):
    _base = ALGORITHMS[f"metadistill_{_family}"]
    for _interval in (1, 3, 5):
        _name = f"metadistill_{_family}_j{_interval}"
        ALGORITHMS[_name] = replace(
            _base,
            name=_name,
            ssft_interval=_interval,
            note=(
                f"MetaDistill {_family.upper()} distilled checkpoint with "
                f"official test-time SSFT interval j={_interval}."
            ),
        )


# Independently frozen 2026-11-06 continuous benchmark protocol. The source
# project remains untouched; every changed setting is explicit in this copy.
for _name in ("les_md_baseline", "lga_md_baseline", "pom_md_baseline",
              "metadistill_les", "metadistill_lga", "metadistill_pom"):
    ALGORITHMS[_name] = replace(ALGORITHMS[_name], population_size=100)
ALGORITHMS["rnnopt"] = replace(ALGORITHMS["rnnopt"], population_size=None, required_budget=100)
ALGORITHMS["rldas"] = replace(ALGORITHMS["rldas"], population_size=100)
ALGORITHMS["sahlpso"] = replace(ALGORITHMS["sahlpso"], population_size=100,
    note="Protocol N100 initialization with the source population-reduction rule.")
for _name in ("gtde150", "gtde400"):
    ALGORITHMS[_name] = replace(ALGORITHMS["gtde"], name=_name,
        note=f"GTDE with N100 and n_gt={_name.removeprefix('gtde')}.")
for _name, _agent in (("gleet", "GLEET"), ("rldeafl", "RLDEAFL")):
    ALGORITHMS[_name] = AlgorithmSpec(_name, _agent, f"{_agent}_Optimizer", 100, None,
        runtime_device="cpu", generation_mode="native",
        note="Vendored MetaBox released checkpoint; strict external FE accounting.")
for _name in ("shade", "jade", "sade", "cmaes", "abom", "designx"):
    ALGORITHMS[_name] = AlgorithmSpec(_name, None, None, 100, None,
        backend="external", runtime_device="cpu", builtin_checkpoint=False,
        native_cost_semantics="raw_objective", supported_suites=CONTINUOUS_A2M_SUITES)
ALGORITHMS["a2m_continue_v2"] = replace(ALGORITHMS["a2m_continue_v2"],
    supported_suites=frozenset({"bbob", "cec2020", "cec2022", "cec2026"}),
    supported_suite_dimensions=(
        ("bbob", frozenset({10, 30, 50, 100})),
        ("cec2020", frozenset({5, 10, 15, 20})),
        ("cec2022", frozenset({10, 20})),
        ("cec2026", frozenset({30})),
    ))
ALGORITHM_DISPLAY_NAMES.update({
    "a2m_continue_v2": "AM_continue_v2", "gtde150": "GTDE150", "gtde400": "GTDE400",
    "shade": "SHADE", "jade": "JADE", "sade": "SaDE", "cmaes": "CMA-ES",
    "abom": "ABOM", "designx": "DesignX", "gleet": "GLEET", "rldeafl": "RLDEAFL",
    "les_md_baseline": "LES", "lde_md_baseline": "LDE", "lga_md_baseline": "LGA",
    "pom_md_baseline": "POM", "metadistill_les": "MetaDistill-LES",
    "metadistill_lde": "MetaDistill-LDE", "metadistill_lga": "MetaDistill-LGA",
    "metadistill_pom": "MetaDistill-POM",
})


def policy_checkpoint_path(spec: AlgorithmSpec) -> Path | Any | None:
    """Resolve an optional secondary policy checkpoint bundled by a backend."""
    if (
        spec.policy_checkpoint_package is None
        or spec.policy_checkpoint_resource is None
    ):
        return None
    candidate = resources.files(spec.policy_checkpoint_package).joinpath(
        *spec.policy_checkpoint_resource.split("/")
    )
    return candidate if candidate.is_file() else None


def checkpoint_path(spec: AlgorithmSpec, config: ExperimentConfig) -> Path | Any | None:
    bundled = {'pom_md_baseline': 'pom_original.pt', 'metadistill_pom': 'pom.pt', 'lde_md_baseline': 'lde_policy_gradient.pt', 'evotf': '2024_03_SNES_small.pkl', 'rlepso': 'RLEPSO.pkl', 'gleet': 'GLEET.pkl'}
    if spec.name in bundled:
        return Path(__file__).resolve().parents[2] / "models" / bundled[spec.name]
    if spec.name in config.checkpoints:
        path = config.checkpoints[spec.name]
        return path if path.is_file() else None
    if not spec.builtin_checkpoint:
        return None
    if spec.backend == "evosax":
        candidate = resources.files("evosax").joinpath(
            "algorithms", "ckpt", "evotf", "2024_03_SNES_small.pkl"
        )
        return candidate if candidate.is_file() else None
    if spec.backend == "metadistill":
        if spec.checkpoint_resource is None:
            return None
        candidate = resources.files("metadistill").joinpath(
            *spec.checkpoint_resource.split("/")
        )
        return candidate if candidate.is_file() else None
    if spec.backend in {"a2m_continue", "a2m_ablation"}:
        if spec.checkpoint_resource is None:
            return None
        candidate = resources.files("a2m_continue_mix").joinpath(
            *spec.checkpoint_resource.split("/")
        )
        return candidate if candidate.is_file() else None
    if spec.backend == "a2m_eop":
        if spec.checkpoint_resource is None:
            return None
        candidate = resources.files("a2m_eop").joinpath(
            *spec.checkpoint_resource.split("/")
        )
        return candidate if candidate.is_file() else None
    if spec.backend == "pom":
        if spec.checkpoint_resource is None:
            return None
        candidate = resources.files("pom").joinpath(
            *spec.checkpoint_resource.split("/")
        )
        return candidate if candidate.is_file() else None
    package = "metaevobox.model.bbob-10D.difficult"
    if spec.agent_name is None:
        return None
    candidate = resources.files(package).joinpath(f"{spec.agent_name}.pkl")
    return candidate if candidate.is_file() else None


def _move_agent_modules(agent, device: str) -> None:
    """Move deserialized inference networks and their cached device fields."""
    import torch

    if hasattr(agent, "device"):
        agent.device = device
    private_config = getattr(agent, "_Basic_Agent__config", None)
    if private_config is not None and hasattr(private_config, "device"):
        private_config.device = device

    for value in vars(agent).values():
        if not isinstance(value, torch.nn.Module):
            continue
        value.to(device)
        # Some MetaEvoBox modules create tensors inside forward() from a cached
        # `device` attribute rather than from their parameter device.
        for module in value.modules():
            if hasattr(module, "device"):
                module.device = device


def load_agent(spec: AlgorithmSpec, config: ExperimentConfig, dimension: int):
    if spec.backend != "metaevobox" or spec.agent_name is None:
        raise TypeError(f"{spec.name} does not use a MetaEvoBox agent")
    path = checkpoint_path(spec, config)
    if path is None:
        raise FileNotFoundError(f"No checkpoint configured for {spec.name}")
    with path.open("rb") as handle:
        agent = pickle.load(handle)
    agent.config.dim = dimension
    agent.config.device = config.device
    agent.config.full_meta_data = False
    _move_agent_modules(agent, config.device)
    return agent


def make_optimizer_config(
    config: ExperimentConfig,
    dimension: int,
    suite: str,
) -> SimpleNamespace:
    return SimpleNamespace(
        device=config.device,
        dim=dimension,
        maxFEs=config.budget,
        n_logpoint=100,
        log_interval=max(1, config.budget // 100),
        full_meta_data=False,
        train_problem=suite,
        test_problem=suite,
        NP=config.default_population_size,
    )


def load_optimizer(spec: AlgorithmSpec, config: ExperimentConfig, dimension: int, suite: str):
    if spec.backend != "metaevobox" or spec.optimizer_name is None:
        raise TypeError(f"{spec.name} does not use a MetaEvoBox optimizer")
    module = __import__("metaevobox.environment.optimizer", fromlist=[spec.optimizer_name])
    optimizer_cls = getattr(module, spec.optimizer_name)
    return optimizer_cls(make_optimizer_config(config, dimension, suite))
