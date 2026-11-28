"""Physics, morphology validation, and anti-shortcut tests."""

import math
import pytest
from synapse_x.core.types import AntiShortcutAuditor
from synapse_x.environments.suite import EnvironmentConfig, EnvironmentKind, create_environment
from synapse_x.evaluation.runner import run_episode
from synapse_x.genomes.genome import build_preset_genome
from synapse_x.morphology.graph import BodyComponent, BodyGraph, ComponentKind, JointSpec


def test_gravity_and_contact():
    env = create_environment(EnvironmentConfig(kind=EnvironmentKind.FLAT, seed=1))
    g = build_preset_genome("quadruped")
    body = g.decode_body()
    env.backend.spawn_body_graph(body, offset=(0.0, 1.0))
    snap0 = env.backend.step()
    y0 = snap0.com_position[1]
    for _ in range(40):
        snap = env.backend.step()
    assert snap.com_position[1] < y0
    assert snap.time > 0.5


def test_invalid_morphology_rejected():
    bg = BodyGraph(root_id="chassis")
    bg.add_component(BodyComponent(id="chassis", kind=ComponentKind.CHASSIS, width=1.0, height=0.4))
    bg.add_component(BodyComponent(id="floating_limb", kind=ComponentKind.LIMB, width=0.2, height=0.5))
    res = bg.validate()
    assert not res.valid
    assert any("disconnected_components" in r for r in res.reasons)

    # Inverted joint limits
    bg.add_joint(JointSpec(id="bad_j", parent_id="chassis", child_id="floating_limb", min_angle=1.0, max_angle=-1.0))
    res2 = bg.validate()
    assert not res2.valid
    assert any("inverted_joint_limits" in r for r in res2.reasons)


@pytest.mark.parametrize(
    "family",
    ["quadruped", "biped", "hexapod", "wheeled", "serpentine", "soft_spring", "hybrid_wheel_leg"],
)
def test_all_morphological_families_simulate(family: str):
    g = build_preset_genome(family)
    body = g.decode_body()
    assert body.validate().valid
    metrics, _, _, _, _ = run_episode(g, steps=60, seed=7)
    assert metrics.valid_physics
    assert math.isfinite(metrics.fitness)


def test_anti_shortcut_auditor_catches_teleportation():
    aud = AntiShortcutAuditor(max_step_displacement=1.0, max_velocity=50.0)
    assert aud.audit_step((0.0, 1.0), (1.0, 0.0), 10.0)
    assert not aud.audit_step((5.0, 1.0), (1.0, 0.0), 10.0)
    assert any("teleportation" in v for v in aud.violations)
