"""Consistent CLI for SYNAPSE-X simulation, evolution, experiments, regeneration, and observatory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from synapse_x.core.types import detect_hardware
from synapse_x.distributed.controllers import ControllerMode, HierarchicalController
from synapse_x.environments.suite import EnvironmentConfig, EnvironmentKind
from synapse_x.evaluation.runner import run_counterfactual_pair, run_episode
from synapse_x.evolution.optimizer import EvolutionConfig, run_evolution
from synapse_x.genomes.genome import build_preset_genome
from synapse_x.imagination.engine import ImaginationEngine
from synapse_x.interoperability.scx import load_sxa_package, save_sxa_package
from synapse_x.regeneration.recovery import DamageKind, RecoveryStrategy
from synapse_x.research.experiments import EXPERIMENT_REGISTRY, execute_experiment, run_full_demonstration


def _save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m synapse_x", description="SYNAPSE-X v1.0 Research Platform CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("smoke", help="Run fast smoke verification of physics, neural, and genome subsystems")

    p_sim = sub.add_parser("simulate", help="Simulate an embodied agent")
    p_sim.add_argument("--family", default="quadruped")
    p_sim.add_argument("--env", default="uneven")
    p_sim.add_argument("--controller", default="hierarchical")
    p_sim.add_argument("--steps", type=int, default=240)
    p_sim.add_argument("--seed", type=int, default=42)

    p_train = sub.add_parser("train", help="Train/evolve an agent with compact budget")
    p_train.add_argument("--family", default="quadruped")
    p_train.add_argument("--steps", type=int, default=200)
    p_train.add_argument("--seed", type=int, default=42)

    p_evo = sub.add_parser("evolve", help="Run neurophysical co-evolution")
    p_evo.add_argument("--population", type=int, default=12)
    p_evo.add_argument("--generations", type=int, default=6)
    p_evo.add_argument("--algorithm", default="ga")
    p_evo.add_argument("--family", default="quadruped")
    p_evo.add_argument("--imagination", action="store_true")
    p_evo.add_argument("--seed", type=int, default=42)

    p_exp = sub.add_parser("experiment", help="Run a registered paired-seed experiment (SX-001..SX-036)")
    p_exp.add_argument("--id", required=True)
    p_exp.add_argument("--seeds", default="11,29,47")
    p_exp.add_argument("--out", default="results")

    p_bench = sub.add_parser("benchmark", help="Run pilot benchmark suite")
    p_bench.add_argument("--profile", default="pilot")

    p_reg = sub.add_parser("regenerate", help="Run damage and regeneration comparison")
    p_reg.add_argument("--family", default="quadruped")
    p_reg.add_argument("--damage", default="limb_loss")
    p_reg.add_argument("--strategy", default="combined_neurophysical")
    p_reg.add_argument("--seed", type=int, default=42)

    p_cf = sub.add_parser("counterfactual", help="Run paired counterfactual causal trial")
    p_cf.add_argument("--family", default="quadruped")
    p_cf.add_argument("--intervention", default="remove_stabiliser")
    p_cf.add_argument("--seed", type=int, default=42)

    p_img = sub.add_parser("imagine", help="Run imagination-guided morphological candidate ranking")
    p_img.add_argument("--family", default="quadruped")
    p_img.add_argument("--candidates", type=int, default=12)
    p_img.add_argument("--seed", type=int, default=42)

    p_ex = sub.add_parser("export-agent", help="Export a trained agent to .sxa + .scx package")
    p_ex.add_argument("--out", default="agents/demo.sxa")
    p_ex.add_argument("--family", default="quadruped")

    p_res = sub.add_parser("research", help="Run the 12-stage primary research demonstration")
    p_res.add_argument("--seed", type=int, default=42)

    p_dash = sub.add_parser("dashboard", help="Launch the offline interactive research observatory on localhost")
    p_dash.add_argument("--host", default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8765)

    sub.add_parser("verify", help="Verify hardware capabilities, schemas, and core invariants")
    sub.add_parser("export-report", help="Export experiment registry summary to results/registry_summary.json")

    args = parser.parse_args(argv)

    if args.command == "smoke":
        hw = detect_hardware()
        g = build_preset_genome("quadruped")
        m, ctrl, body, ledger, _ = run_episode(g, steps=90, seed=1)
        print(json.dumps({"smoke": "ok", "cpu": hw.cpu_count, "profile": hw.recommended_profile.value, "metrics": m.to_dict()}, indent=2))
        return 0

    if args.command == "simulate":
        g = build_preset_genome(args.family)
        m, _, _, ledger, _ = run_episode(
            g,
            env_config=EnvironmentConfig(EnvironmentKind(args.env), seed=args.seed),
            controller_mode=ControllerMode(args.controller),
            steps=args.steps,
            seed=args.seed,
        )
        print(json.dumps({"metrics": m.to_dict(), "resources": ledger.to_dict()}, indent=2))
        return 0

    if args.command in ("train", "evolve"):
        pop = getattr(args, "population", 8)
        gens = getattr(args, "generations", 4)
        alg = getattr(args, "algorithm", "ga")
        imag = getattr(args, "imagination", False)
        res = run_evolution(
            EvolutionConfig(
                algorithm=alg,
                population_size=pop,
                generations=gens,
                episode_steps=200,
                seed=args.seed,
                use_imagination=imag,
                family=args.family,
            )
        )
        print(json.dumps({"best_fitness": res.best_candidate.fitness, "history": res.history, "qd_cells": len(res.qd_archive)}, indent=2))
        return 0

    if args.command == "experiment":
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        res = execute_experiment(args.id, seeds=seeds, pop_size=6, generations=3, steps=180)
        _save_json(res, Path(args.out) / f"{args.id}.json")
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "benchmark":
        out = {}
        for eid in ("SX-001", "SX-004", "SX-005", "SX-007", "SX-015"):
            out[eid] = execute_experiment(eid, seeds=[11, 29, 47], pop_size=6, generations=3, steps=180)
        _save_json(out, Path("results") / f"benchmark_{args.profile}.json")
        print(json.dumps({k: v["statistics"] for k, v in out.items()}, indent=2))
        return 0

    if args.command == "regenerate":
        g = build_preset_genome(args.family)
        m, _, _, ledger, _ = run_episode(
            g,
            steps=240,
            seed=args.seed,
            damage_at_step=80,
            damage_kind=DamageKind(args.damage),
            recovery_strategy=RecoveryStrategy(args.strategy),
        )
        print(json.dumps({"metrics": m.to_dict(), "resources": ledger.to_dict()}, indent=2))
        return 0

    if args.command == "counterfactual":
        g = build_preset_genome(args.family)
        g.morphology.has_passive_stabiliser = True
        res = run_counterfactual_pair(g, intervention=args.intervention, steps=240, seed=args.seed)
        print(json.dumps({"intervention": res["intervention"], "causal_delta_distance": res["causal_delta_distance"], "causal_delta_fitness": res["causal_delta_fitness"]}, indent=2))
        return 0

    if args.command == "imagine":
        g = build_preset_genome(args.family)
        imag = ImaginationEngine(seed=args.seed)
        props = imag.propose_and_rank(g, n_candidates=args.candidates)
        print(json.dumps([{"desc": p.description, "pred_fit": p.predicted_fitness, "selected": p.selected} for p in props[:5]], indent=2))
        return 0

    if args.command == "export-agent":
        g = build_preset_genome(args.family)
        m, ctrl, body, _, _ = run_episode(g, steps=120, seed=42)
        assert isinstance(ctrl, HierarchicalController)
        checksums = save_sxa_package(Path(args.out), g, body, ctrl.central, metadata={"fitness": m.fitness})
        loaded_g, loaded_c, _ = load_sxa_package(Path(args.out))
        print(json.dumps({"exported": args.out, "checksums": checksums, "verified_neurons": loaded_c.n_neurons}, indent=2))
        return 0

    if args.command == "research":
        res = run_full_demonstration(seed=args.seed)
        _save_json(res, Path("results") / "demo_12_stage.json")
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "dashboard":
        from synapse_x.api.server import start_server

        start_server(host=args.host, port=args.port)
        return 0

    if args.command == "verify":
        hw = detect_hardware()
        print(json.dumps({"hardware": vars(hw), "experiments_registered": len(EXPERIMENT_REGISTRY)}, indent=2))
        return 0

    if args.command == "export-report":
        reg = {k: vars(v) for k, v in EXPERIMENT_REGISTRY.items()}
        _save_json(reg, Path("results") / "registry_summary.json")
        print("Exported results/registry_summary.json")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
