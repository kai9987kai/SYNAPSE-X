"""Pymunk (Chipmunk2D) 2D physics backend with articulated joints, springs, and contact forces."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import pymunk

from synapse_x.morphology.graph import ActuatorKind, BodyGraph, JointKind
from .base import BodyStateSnapshot, PhysicsBackend, PhysicsConfig, RaycastHit


# Collision categories: terrain = 0x1, agent = 0x2 (self-collision disabled via group=1)
CAT_TERRAIN = 0x1
CAT_AGENT = 0x2


class PymunkBackend(PhysicsBackend):
    """Deterministic 2D rigid-body & articulated-joint physics engine using Pymunk."""

    def __init__(self, config: Optional[PhysicsConfig] = None) -> None:
        self.config = config or PhysicsConfig()
        self.space = pymunk.Space()
        self.time: float = 0.0
        self._bodies: Dict[str, pymunk.Body] = {}
        self._shapes: Dict[str, pymunk.Shape] = {}
        self._motors: Dict[str, pymunk.SimpleMotor] = {}
        self._springs: Dict[str, pymunk.DampedRotarySpring] = {}
        self._limits: Dict[str, pymunk.RotaryLimitJoint] = {}
        self._pivots: Dict[str, pymunk.PivotJoint] = {}
        self._graph: Optional[BodyGraph] = None
        self._contact_impulses: Dict[str, float] = {}
        self._terrain_shapes: List[pymunk.Shape] = []
        self._last_mech_power: float = 0.0
        self._last_torques: Dict[str, float] = {}
        self._rng = np.random.default_rng(0)
        self.reset(0)

    def reset(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        self.space = pymunk.Space()
        self.space.gravity = self.config.gravity
        self.space.iterations = self.config.iterations
        self.space.damping = max(0.5, 1.0 - self.config.fluid_drag)
        self.time = 0.0
        self._bodies.clear()
        self._shapes.clear()
        self._motors.clear()
        self._springs.clear()
        self._limits.clear()
        self._pivots.clear()
        self._contact_impulses.clear()
        self._terrain_shapes.clear()
        self._last_mech_power = 0.0
        self._last_torques.clear()

        def on_post_solve(arbiter: pymunk.Arbiter, space: pymunk.Space, data: dict) -> None:
            imp = float(arbiter.total_impulse.length)
            for sh in arbiter.shapes:
                cid = getattr(sh, "synapse_cid", None)
                if cid:
                    self._contact_impulses[cid] = self._contact_impulses.get(cid, 0.0) + imp

        self.space.on_collision(post_solve=on_post_solve)

    def build_terrain(self, points: List[Tuple[float, float]], friction: float = 0.9) -> None:
        for i in range(len(points) - 1):
            seg = pymunk.Segment(self.space.static_body, points[i], points[i + 1], 0.05)
            seg.friction = friction
            seg.elasticity = 0.1
            seg.filter = pymunk.ShapeFilter(categories=CAT_TERRAIN, mask=CAT_AGENT)
            self.space.add(seg)
            self._terrain_shapes.append(seg)

    def add_obstacle_box(self, x: float, y: float, w: float, h: float, friction: float = 0.8) -> None:
        body = pymunk.Body(body_type=pymunk.Body.STATIC)
        body.position = (x, y)
        shape = pymunk.Poly.create_box(body, (w, h))
        shape.friction = friction
        shape.filter = pymunk.ShapeFilter(categories=CAT_TERRAIN, mask=CAT_AGENT)
        self.space.add(body, shape)
        self._terrain_shapes.append(shape)

    def spawn_body_graph(self, graph: BodyGraph, offset: Tuple[float, float] = (0.0, 0.0)) -> None:
        self._graph = graph
        ox, oy = offset

        for cid, comp in graph.components.items():
            if comp.detached:
                continue
            mass = comp.mass
            if comp.shape == "circle":
                moment = pymunk.moment_for_circle(mass, 0.0, comp.radius)
                body = pymunk.Body(mass, moment)
                body.position = (comp.local_x + ox, comp.local_y + oy)
                body.angle = comp.angle
                shape = pymunk.Circle(body, comp.radius)
            else:
                moment = pymunk.moment_for_box(mass, (comp.width, comp.height))
                body = pymunk.Body(mass, moment)
                body.position = (comp.local_x + ox, comp.local_y + oy)
                body.angle = comp.angle
                shape = pymunk.Poly.create_box(body, (comp.width, comp.height))

            shape.friction = comp.material.friction
            shape.elasticity = comp.material.elasticity
            # Group 1 prevents self-collision between connected agent parts
            shape.filter = pymunk.ShapeFilter(group=1, categories=CAT_AGENT, mask=CAT_TERRAIN)
            shape.synapse_cid = cid
            self.space.add(body, shape)
            self._bodies[cid] = body
            self._shapes[cid] = shape

        for jid, j in graph.joints.items():
            if not j.enabled or j.parent_id not in self._bodies or j.child_id not in self._bodies:
                continue
            pb = self._bodies[j.parent_id]
            cb = self._bodies[j.child_id]

            pivot = pymunk.PivotJoint(pb, cb, j.anchor_parent, j.anchor_child)
            pivot.collide_bodies = False
            self.space.add(pivot)
            self._pivots[jid] = pivot

            if j.kind != JointKind.WHEEL_AXLE:
                limit = pymunk.RotaryLimitJoint(pb, cb, j.min_angle, j.max_angle)
                limit.collide_bodies = False
                self.space.add(limit)
                self._limits[jid] = limit

            if j.kind in (JointKind.SPRING_DAMPER, JointKind.ROTARY) and j.stiffness > 0:
                spring = pymunk.DampedRotarySpring(pb, cb, 0.0, j.stiffness, j.damping)
                spring.collide_bodies = False
                self.space.add(spring)
                self._springs[jid] = spring

            if j.actuator != ActuatorKind.NONE and not j.seized:
                motor = pymunk.SimpleMotor(pb, cb, 0.0)
                motor.max_force = j.max_torque
                motor.collide_bodies = False
                self.space.add(motor)
                self._motors[jid] = motor
            elif j.seized:
                motor = pymunk.SimpleMotor(pb, cb, 0.0)
                motor.max_force = j.max_torque * 3.0
                motor.collide_bodies = False
                self.space.add(motor)
                self._motors[jid] = motor

    def apply_actuator_commands(self, commands: Dict[str, float], energy_scale: float = 1.0) -> float:
        """Apply normalized commands in [-1, 1] and return mechanical work (J proxy)."""
        if self._graph is None:
            return 0.0
        dt = self.config.dt
        total_power = 0.0
        self._last_torques.clear()

        for jid, j in self._graph.joints.items():
            motor = self._motors.get(jid)
            if motor is None:
                continue
            if j.seized or not j.enabled:
                motor.rate = 0.0
                self._last_torques[jid] = 0.0
                continue
            cmd = float(np.clip(commands.get(jid, 0.0), -1.0, 1.0)) * energy_scale
            target_rate = cmd * j.max_velocity
            motor.rate = target_rate
            motor.max_force = j.max_torque * max(0.05, energy_scale)
            pb = self._bodies[j.parent_id]
            cb = self._bodies[j.child_id]
            rel_omega = float(cb.angular_velocity - pb.angular_velocity)
            # Estimate torque from motor impulse when available, bounded by max_torque
            est_torque = float(np.clip((target_rate - rel_omega) * 15.0, -motor.max_force, motor.max_force))
            self._last_torques[jid] = est_torque
            total_power += abs(est_torque * rel_omega)

        self._last_mech_power = total_power
        return total_power * dt

    def step(self, dt: Optional[float] = None) -> BodyStateSnapshot:
        step_dt = dt or self.config.dt
        self._contact_impulses.clear()
        self.space.step(step_dt)
        self.time += step_dt

        total_mass = 0.0
        com_x, com_y, com_vx, com_vy = 0.0, 0.0, 0.0, 0.0
        comp_pos: Dict[str, Tuple[float, float, float]] = {}
        for cid, body in self._bodies.items():
            m = body.mass
            total_mass += m
            com_x += body.position.x * m
            com_y += body.position.y * m
            com_vx += body.velocity.x * m
            com_vy += body.velocity.y * m
            comp_pos[cid] = (float(body.position.x), float(body.position.y), float(body.angle))

        if total_mass > 0:
            com_x /= total_mass
            com_y /= total_mass
            com_vx /= total_mass
            com_vy /= total_mass

        chassis = self._bodies.get(self._graph.root_id if self._graph else "chassis")
        c_ang = float(chassis.angle) if chassis else 0.0
        c_omega = float(chassis.angular_velocity) if chassis else 0.0

        j_angles: Dict[str, float] = {}
        j_vels: Dict[str, float] = {}
        elastic_e = 0.0
        if self._graph is not None:
            for jid, j in self._graph.joints.items():
                if j.parent_id in self._bodies and j.child_id in self._bodies:
                    pb = self._bodies[j.parent_id]
                    cb = self._bodies[j.child_id]
                    dtheta = float(cb.angle - pb.angle)
                    j_angles[jid] = dtheta
                    j_vels[jid] = float(cb.angular_velocity - pb.angular_velocity)
                    if jid in self._springs:
                        elastic_e += 0.5 * j.stiffness * (dtheta ** 2)

        max_imp = max(self._contact_impulses.values(), default=0.0)
        return BodyStateSnapshot(
            time=self.time,
            com_position=(com_x, com_y),
            com_velocity=(com_vx, com_vy),
            chassis_angle=c_ang,
            chassis_angular_velocity=c_omega,
            joint_angles=j_angles,
            joint_velocities=j_vels,
            joint_torques=dict(self._last_torques),
            contact_forces=dict(self._contact_impulses),
            component_positions=comp_pos,
            mechanical_power=self._last_mech_power,
            elastic_energy=elastic_e,
            max_impulse=float(max_imp),
        )

    def raycast(self, origin: Tuple[float, float], angle: float, max_dist: float) -> RaycastHit:
        end = (origin[0] + math.cos(angle) * max_dist, origin[1] + math.sin(angle) * max_dist)
        tf = pymunk.ShapeFilter(mask=CAT_TERRAIN)
        info = self.space.segment_query_first(origin, end, 0.02, tf)
        if info is None:
            return RaycastHit(distance=max_dist, hit=False)
        return RaycastHit(
            distance=float(info.alpha * max_dist),
            hit=True,
            point=(float(info.point.x), float(info.point.y)),
            normal=(float(info.normal.x), float(info.normal.y)),
        )

    def detach_component(self, component_id: str) -> bool:
        if self._graph is None or component_id not in self._bodies or component_id == self._graph.root_id:
            return False
        self._graph.components[component_id].detached = True
        for jid, j in list(self._graph.joints.items()):
            if j.parent_id == component_id or j.child_id == component_id:
                j.enabled = False
                for store in (self._motors, self._springs, self._limits, self._pivots):
                    if jid in store:
                        self.space.remove(store.pop(jid))
        return True

    def seize_joint(self, joint_id: str, seized: bool = True) -> bool:
        if self._graph is None or joint_id not in self._graph.joints:
            return False
        self._graph.joints[joint_id].seized = seized
        if joint_id in self._motors:
            self._motors[joint_id].rate = 0.0
        return True
