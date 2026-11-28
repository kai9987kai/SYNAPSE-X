"""Safe SONAPSE-SCX 1.0 compatible checkpoints and .sxa SYNAPSE-X agent packages."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np

from synapse_x.connectomes.connectome import Connectome, ConnectomeConfig
from synapse_x.genomes.genome import DevelopmentalGenome, MorphologyGenes, SensoryGenes, NeuralGenes, DevelopmentalGenes, RegulatoryGenes
from synapse_x.morphology.graph import ActuatorKind, BodyGraph, MorphologyFamily


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_sx_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def save_scx_checkpoint(connectome: Connectome, path: Path, name: str = "synapse_x_connectome") -> str:
    """Save a Connectome in a safe SONAPSE-SCX 1.0 compatible ZIP+NPZ+JSON container."""
    now = datetime.now(timezone.utc).isoformat()
    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        W_in=connectome.W_in.astype("<f4"),
        W_rec=connectome.W_rec.astype("<f4"),
        W_out=connectome.W_out.astype("<f4"),
        bias=connectome.bias.astype("<f4"),
        v=connectome.v.astype("<f4"),
        u=connectome.u.astype("<f4"),
        neuron_alive=connectome.neuron_alive.astype("|u1"),
    )
    arrays_bytes = npz_buf.getvalue()
    arr_hash = _sha256(arrays_bytes)

    manifest = {
        "format": "SONAPSE-SCX",
        "spec_version": "1.0.0",
        "file_uuid": str(uuid.uuid4()),
        "connectome_uuid": str(uuid.uuid4()),
        "namespace": "synapse_x",
        "name": name,
        "created": now,
        "modified": now,
        "profile": "SCX-CHECKPOINT",
        "generator": {"name": "synapse-x", "version": "1.0.0"},
        "models": [{"key": f"{connectome.config.neuron_model}@1.0.0", "content_hash": arr_hash, "classification": "synthetic"}],
        "required_capabilities": [],
        "optional_capabilities": [],
        "counts": {
            "neurons": int(connectome.n_neurons),
            "active_neurons": int(connectome.active_neuron_count()),
            "synapses": int(connectome.active_synapse_count()),
        },
        "id_counter": int(connectome.n_neurons),
        "units": {"time": "s", "voltage": "dimensionless"},
        "coordinate_system": "2d_planar",
        "floating_point": "ieee754_little_endian",
        "restoration": {"deterministic": True, "config": vars(connectome.config)},
        "integrity": {"arrays_sha256": arr_hash},
        "parents": [],
    }
    manifest_bytes = _canonical_json(manifest)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr("arrays.npz", arrays_bytes)

    _atomic_write_bytes(path, zip_buf.getvalue())
    return arr_hash


def load_scx_checkpoint(path: Path) -> Tuple[Connectome, Dict]:
    """Safely load and verify an SCX checkpoint without pickle or arbitrary code execution."""
    with zipfile.ZipFile(path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if manifest.get("format") != "SONAPSE-SCX":
            raise ValueError("Invalid SCX format header")
        arrays_bytes = zf.read("arrays.npz")
        expected_hash = manifest["integrity"]["arrays_sha256"]
        if _sha256(arrays_bytes) != expected_hash:
            raise ValueError("SCX checksum mismatch: file may be corrupted")

        with np.load(io.BytesIO(arrays_bytes), allow_pickle=False) as data:
            cfg_dict = manifest["restoration"]["config"]
            cfg = ConnectomeConfig(**cfg_dict)
            conn = Connectome(cfg)
            conn.W_in = data["W_in"].astype(np.float32)
            conn.W_rec = data["W_rec"].astype(np.float32)
            conn.W_out = data["W_out"].astype(np.float32)
            conn.bias = data["bias"].astype(np.float32)
            conn.v = data["v"].astype(np.float32)
            conn.u = data["u"].astype(np.float32)
            conn.neuron_alive = data["neuron_alive"].astype(bool)
    return conn, manifest


def save_sxa_package(
    path: Path,
    genome: DevelopmentalGenome,
    body: BodyGraph,
    central_connectome: Connectome,
    metadata: Dict[str, Any] | None = None,
) -> Dict[str, str]:
    """Save a complete SYNAPSE-X Agent (.sxa) package with manifest, genome, body, and SCX connectome."""
    with tempfile.TemporaryDirectory() as tmpdir:
        scx_path = Path(tmpdir) / "central.scx"
        scx_hash = save_scx_checkpoint(central_connectome, scx_path, name=f"agent_{genome.genome_id}")
        scx_bytes = scx_path.read_bytes()

    genome_bytes = _canonical_json(genome.to_dict())
    body_bytes = _canonical_json(body.to_dict())
    meta_bytes = _canonical_json(metadata or {})

    sxa_manifest = {
        "format": "SYNAPSE-X-AGENT",
        "version": "1.0.0",
        "created": datetime.now(timezone.utc).isoformat(),
        "genome_id": genome.genome_id,
        "checksums": {
            "genome.json": _sha256(genome_bytes),
            "morphology.json": _sha256(body_bytes),
            "connectomes/central.scx": _sha256(scx_bytes),
        },
        "scx_arrays_sha256": scx_hash,
    }
    manifest_bytes = _canonical_json(sxa_manifest)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr("genome.json", genome_bytes)
        zf.writestr("morphology.json", body_bytes)
        zf.writestr("metadata.json", meta_bytes)
        zf.writestr("connectomes/central.scx", scx_bytes)

    _atomic_write_bytes(path, zip_buf.getvalue())
    return sxa_manifest["checksums"]


def load_sxa_package(path: Path) -> Tuple[DevelopmentalGenome, Connectome, Dict]:
    """Load and verify a .sxa agent package."""
    with zipfile.ZipFile(path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if manifest.get("format") != "SYNAPSE-X-AGENT":
            raise ValueError("Invalid .sxa package format")
        for member, expected in manifest["checksums"].items():
            if _sha256(zf.read(member)) != expected:
                raise ValueError(f"Checksum mismatch for {member}")

        g_dict = json.loads(zf.read("genome.json").decode("utf-8"))
        m_d = dict(g_dict["morphology"])
        m_d["family"] = MorphologyFamily(m_d["family"])
        m_d["actuator_kind"] = ActuatorKind(m_d["actuator_kind"])
        genome = DevelopmentalGenome(
            genome_id=g_dict["genome_id"],
            parent_ids=g_dict["parent_ids"],
            generation=g_dict["generation"],
            morphology=MorphologyGenes(**m_d),
            sensory=SensoryGenes(**g_dict["sensory"]),
            neural=NeuralGenes(**g_dict["neural"]),
            developmental=DevelopmentalGenes(**g_dict["developmental"]),
            regulatory=RegulatoryGenes(**g_dict["regulatory"]),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            scx_path = Path(tmpdir) / "central.scx"
            scx_path.write_bytes(zf.read("connectomes/central.scx"))
            conn, _ = load_scx_checkpoint(scx_path)
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
    return genome, conn, meta


def export_urdf_skeleton(body: BodyGraph) -> str:
    """Export a simplified URDF XML skeleton for future sim-to-sim / ROS2 inspection."""
    lines = ['<?xml version="1.0"?>', f'<robot name="synapse_x_{body.family.value}">']
    for cid, c in body.components.items():
        if c.detached:
            continue
        lines.append(f'  <link name="{cid}">')
        lines.append("    <inertial>")
        lines.append(f'      <mass value="{c.mass:.3f}"/>')
        lines.append("    </inertial>")
        lines.append("    <visual><geometry>")
        if c.shape == "circle":
            lines.append(f'      <cylinder radius="{c.radius:.3f}" length="0.2"/>')
        else:
            lines.append(f'      <box size="{c.width:.3f} {c.height:.3f} 0.2"/>')
        lines.append("    </geometry></visual>")
        lines.append("  </link>")
    for jid, j in body.joints.items():
        if not j.enabled:
            continue
        lines.append(f'  <joint name="{jid}" type="revolute">')
        lines.append(f'    <parent link="{j.parent_id}"/>')
        lines.append(f'    <child link="{j.child_id}"/>')
        lines.append(f'    <limit lower="{j.min_angle:.3f}" upper="{j.max_angle:.3f}" effort="{j.max_torque:.1f}" velocity="{j.max_velocity:.1f}"/>')
        lines.append("  </joint>")
    lines.append("</robot>")
    return "\n".join(lines)
