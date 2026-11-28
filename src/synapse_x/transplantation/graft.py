"""Neurophysical component transplantation and morphology-aware inheritance."""

from __future__ import annotations

import copy
from typing import Dict
import numpy as np

from synapse_x.distributed.controllers import HierarchicalController, PeripheralLimbController


def transplant_limb_and_controller(
    donor: HierarchicalController,
    recipient: HierarchicalController,
    donor_joint_id: str,
    recipient_joint_id: str,
    transfer_controller: bool = True,
) -> bool:
    """Transplant a peripheral limb controller (X-REFLEXNET) from donor to recipient."""
    if not transfer_controller:
        return True
    if donor_joint_id not in donor.peripherals or recipient_joint_id not in recipient.peripherals:
        return False
    recipient.peripherals[recipient_joint_id] = copy.deepcopy(donor.peripherals[donor_joint_id])
    recipient.peripherals[recipient_joint_id].joint_id = recipient_joint_id
    return True


def inherit_compatible_weights(
    parent: HierarchicalController,
    child: HierarchicalController,
) -> Dict[str, int]:
    """Morphology-aware inheritance: preserve compatible central & peripheral weights."""
    stats = {"central_dims_copied": 0, "peripherals_copied": 0}
    p_c = parent.central
    c_c = child.central

    n_min = min(p_c.n_neurons, c_c.n_neurons)
    in_min = min(p_c.config.input_dim, c_c.config.input_dim)
    out_min = min(p_c.config.output_dim, c_c.config.output_dim)

    c_c.W_in[:n_min, :in_min] = p_c.W_in[:n_min, :in_min]
    c_c.W_rec[:n_min, :n_min] = p_c.W_rec[:n_min, :n_min]
    c_c.W_out[:out_min, :n_min] = p_c.W_out[:out_min, :n_min]
    c_c.bias[:n_min] = p_c.bias[:n_min]
    stats["central_dims_copied"] = n_min

    for jid, p_ctrl in parent.peripherals.items():
        if jid in child.peripherals:
            child.peripherals[jid] = copy.deepcopy(p_ctrl)
            stats["peripherals_copied"] += 1
    return stats
