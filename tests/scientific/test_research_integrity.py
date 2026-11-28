"""Scientific reproducibility, counterfactual causality, transplantation, and stats tests."""

from synapse_x.distributed.controllers import HierarchicalController
from synapse_x.evaluation.runner import run_counterfactual_pair, run_episode
from synapse_x.genomes.genome import build_preset_genome
from synapse_x.research.experiments import execute_experiment
from synapse_x.transplantation.graft import transplant_limb_and_controller


def test_deterministic_seed_reproducibility():
    g = build_preset_genome("quadruped")
    m1, _, _, _, _ = run_episode(g, steps=120, seed=99)
    m2, _, _, _, _ = run_episode(g, steps=120, seed=99)
    assert m1.distance_x == m2.distance_x
    assert m1.fitness == m2.fitness
    assert m1.neural_ops == m2.neural_ops


def test_counterfactual_pair():
    g = build_preset_genome("quadruped")
    g.morphology.has_passive_stabiliser = True
    res = run_counterfactual_pair(g, intervention="remove_stabiliser", steps=120, seed=11)
    assert "baseline" in res and "counterfactual" in res
    assert res["seed"] == 11


def test_transplantation():
    g = build_preset_genome("quadruped", distributed=True)
    _, donor, _, _, _ = run_episode(g, steps=60, seed=1)
    _, recip, _, _, _ = run_episode(g, steps=60, seed=2)
    assert isinstance(donor, HierarchicalController)
    assert isinstance(recip, HierarchicalController)
    jid = sorted(donor.peripherals.keys())[0]
    assert transplant_limb_and_controller(donor, recip, jid, jid, transfer_controller=True)


def test_experiment_execution_and_stats():
    res = execute_experiment("SX-005", seeds=[11, 29], pop_size=4, generations=2, steps=90)
    assert res["status"] == "completed"
    assert len(res["seed_records"]) == 2
    assert "ci95_low" in res["statistics"]
    assert "p_value" in res["statistics"]
