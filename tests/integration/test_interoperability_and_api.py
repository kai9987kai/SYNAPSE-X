"""Integration tests for SCX/SXA interoperability, hardware export, and FastAPI observatory."""

import zipfile
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from synapse_x.api.server import app
from synapse_x.connectomes.connectome import Connectome, ConnectomeConfig
from synapse_x.distributed.controllers import HierarchicalController
from synapse_x.evaluation.runner import run_episode
from synapse_x.genomes.genome import build_preset_genome
from synapse_x.hardware.constraints import export_kicad_netlist, export_spice_netlist
from synapse_x.interoperability.scx import (
    export_urdf_skeleton,
    load_scx_checkpoint,
    load_sxa_package,
    save_scx_checkpoint,
    save_sxa_package,
)


def test_scx_and_sxa_round_trip_and_corruption_check(tmp_path: Path):
    conn = Connectome(ConnectomeConfig(n_neurons=16, input_dim=10, output_dim=4, seed=5))
    scx_path = tmp_path / "test.scx"
    save_scx_checkpoint(conn, scx_path)
    loaded_conn, manifest = load_scx_checkpoint(scx_path)
    assert manifest["format"] == "SONAPSE-SCX"
    assert loaded_conn.n_neurons == 16
    assert (loaded_conn.W_rec == conn.W_rec).all()

    # SXA package round-trip
    g = build_preset_genome("quadruped")
    _, ctrl, body, _, _ = run_episode(g, steps=30, seed=1)
    assert isinstance(ctrl, HierarchicalController)
    sxa_path = tmp_path / "agent.sxa"
    save_sxa_package(sxa_path, g, body, ctrl.central)
    lg, lc, _ = load_sxa_package(sxa_path)
    assert lg.genome_id == g.genome_id
    assert lc.n_neurons == ctrl.central.n_neurons

    # Corrupt zip entry and verify checksum rejection
    bad_scx = tmp_path / "corrupt.scx"
    with zipfile.ZipFile(scx_path, "r") as zin, zipfile.ZipFile(bad_scx, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "arrays.npz":
                data = data[:-4] + b"XXXX"
            zout.writestr(item, data)
    with pytest.raises(ValueError, match="checksum"):
        load_scx_checkpoint(bad_scx)


def test_hardware_and_urdf_exporters():
    g = build_preset_genome("quadruped")
    body = g.decode_body()
    conn = Connectome(ConnectomeConfig(n_neurons=8, input_dim=6, output_dim=4))
    assert "VDD vdd 0 DC 3.30" in export_spice_netlist(conn)
    assert "(export" in export_kicad_netlist(conn)
    assert "<robot" in export_urdf_skeleton(body)


def test_api_endpoints():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r_sim = client.post("/api/simulate", json={"family": "quadruped", "steps": 60})
    assert r_sim.status_code == 200
    assert "metrics" in r_sim.json()

    r_exp = client.get("/api/experiments")
    assert r_exp.status_code == 200
    assert len(r_exp.json()["experiments"]) == 36
