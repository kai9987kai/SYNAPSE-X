"""Virtual electronic hardware constraints & SPICE/KiCad netlist exporters (NEUROWEAVE-N1-inspired)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from synapse_x.connectomes.connectome import Connectome


@dataclass
class HardwareConstraintConfig:
    enabled: bool = False
    quant_bits: int = 8
    analog_noise_std: float = 0.02
    vdd_volts: float = 3.3
    channel_dropout_prob: float = 0.0
    processing_div: int = 1


def apply_hardware_constraints(
    signal: np.ndarray,
    cfg: HardwareConstraintConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    if not cfg.enabled:
        return signal
    levels = max(2, (1 << max(2, cfg.quant_bits)) - 1)
    q = np.round((np.clip(signal, -1.0, 1.0) + 1.0) * 0.5 * levels) / levels * 2.0 - 1.0
    if cfg.analog_noise_std > 0:
        q = q + rng.normal(0.0, cfg.analog_noise_std, size=q.shape).astype(np.float32)
    if cfg.channel_dropout_prob > 0:
        mask = (rng.random(q.shape) >= cfg.channel_dropout_prob).astype(np.float32)
        q = q * mask
    return np.clip(q, -1.0, 1.0).astype(np.float32)


def export_spice_netlist(connectome: Connectome, vdd: float = 3.3, max_neurons: int = 16) -> str:
    """Export a parameterised 3.3V RC-integrator SPICE netlist proxy for a micro-connectome."""
    n = min(max_neurons, connectome.n_neurons)
    lines = [
        "* SYNAPSE-X / NEUROWEAVE-inspired Virtual Analogue Micro-Connectome Netlist",
        f"* Neurons exported: {n} | VDD = {vdd} V (software circuit abstraction)",
        f"VDD vdd 0 DC {vdd:.2f}",
    ]
    for i in range(n):
        lines.append(f"C_soma_{i} n_{i} 0 100p")
        lines.append(f"R_leak_{i} n_{i} 0 100k")
    syn_idx = 0
    for i in range(n):
        for j in range(n):
            w = float(connectome.W_rec[i, j])
            if abs(w) > 0.05:
                r_val = max(1.0, min(1000.0, 100.0 / abs(w)))
                lines.append(f"R_syn_{syn_idx} n_{j} n_{i} {r_val:.1f}k")
                syn_idx += 1
    lines.append(".tran 1m 500m")
    lines.append(".end")
    return "\n".join(lines)


def export_kicad_netlist(connectome: Connectome, max_neurons: int = 16) -> str:
    """Export a KiCad S-expression netlist skeleton for the micro-connectome."""
    n = min(max_neurons, connectome.n_neurons)
    lines = [
        "(export (version \"E\")",
        "  (design (source \"SYNAPSE-X Virtual Hardware Observatory\"))",
        "  (components",
    ]
    for i in range(n):
        lines.append(f"    (comp (ref \"U{i+1}\") (value \"NEURON_RC_SOMA\") (footprint \"Package_SO:SOIC-8\"))")
    lines.append("  )")
    lines.append("  (nets")
    for i in range(n):
        lines.append(f"    (net (code \"{i+1}\") (name \"SOMA_{i}\") (node (ref \"U{i+1}\") (pin \"1\")))")
    lines.append("  )")
    lines.append(")")
    return "\n".join(lines)
