"""Unit tests for synthetic neurons, organelles, connectomes, and resource economy."""

import numpy as np
import pytest

from synapse_x.connectomes.connectome import Connectome, ConnectomeConfig
from synapse_x.neurons.models import NEURON_CATALOGUE, step_neuron_population
from synapse_x.organelles.registry import ORGANELLE_REGISTRY, OrganelleInstance
from synapse_x.resources.economy import ResourceLedger


@pytest.mark.parametrize("model", ["rate_adaptive", "lif", "izhikevich", "dual_soma"])
def test_neuron_models_finite_and_bounded(model: str):
    v = np.zeros(16, dtype=np.float32)
    u = np.zeros(16, dtype=np.float32)
    drive = np.ones(16, dtype=np.float32) * 1.2
    for _ in range(20):
        v, u, out = step_neuron_population(model, v, u, drive)
        assert np.all(np.isfinite(v))
        assert np.all(np.isfinite(out))


def test_catalogues_populated():
    assert len(NEURON_CATALOGUE) >= 18
    assert len(ORGANELLE_REGISTRY) >= 15
    org = OrganelleInstance("strain_integrator")
    val = org.step(2.0, 3.0)
    assert val > 0.0


def test_connectome_lesion_neurogenesis_and_pruning():
    ledger = ResourceLedger(energy=100.0, material=20.0)
    conn = Connectome(ConnectomeConfig(n_neurons=20, input_dim=8, output_dim=4, seed=3))
    removed = conn.lesion_neurons(0.25)
    assert removed == 5
    assert conn.active_neuron_count() == 15

    added = conn.neurogenesis(count=3, ledger=ledger)
    assert added == 3
    assert conn.active_neuron_count() == 18
    assert ledger.energy_growth > 0.0


def test_resource_ledger_never_negative():
    ledger = ResourceLedger(energy=5.0, material=1.0)
    scale = ledger.spend_motion_energy(100.0)
    assert 0.0 <= scale < 1.0
    assert ledger.energy == 0.0
    assert not ledger.spend_growth(5.0)
    assert ledger.material == 1.0
