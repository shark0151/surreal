/**************************************************************************/
/*  box3d_skipped_step.c                                                  */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

// Reaches into Box3D: its API can't set the impulses of contacts.

#include "box3d_skipped_step.h"

#include "body.h"
#include "contact.h"
#include "physics_world.h"
#include "shape.h"
#include "solver_set.h"

#include <stdlib.h>
#include <string.h>

typedef struct SkippedBody {
	b3BodySim sim;
	b3Vec3 linear_velocity;
	b3Vec3 angular_velocity;
	float sleep_time;
	float sleep_velocity;
} SkippedBody;

typedef struct SkippedContact {
	b3Contact contact;
	b3Manifold *manifolds;
} SkippedContact;

struct Box3DSkippedStep {
	b3WorldId world;
	SkippedBody *bodies;
	int body_count;
	SkippedContact *contacts;
	int contact_count;
	b3PreSolveFcn *pre_solve;
	void *pre_solve_context;
};

// Only asked about contacts that aren't touching yet: they begin in the step after. A new one would already wake or push
// the other body.
static bool refuse_contact(b3ShapeId p_shape_a, b3ShapeId p_shape_b, b3Pos p_point, b3Vec3 p_normal, void *p_context) {
	return false;
}

static void ask_about_new_contacts(b3World *p_world, const b3Body *p_body, bool p_ask) {
	for (int id = p_body->headShapeId; id != B3_NULL_INDEX;) {
		b3Shape *shape = b3Array_Get(p_world->shapes, id);
		id = shape->nextShapeId;
		shape->flags = p_ask ? shape->flags | b3_enablePreSolveEvents : shape->flags & ~b3_enablePreSolveEvents;
	}
}

Box3DSkippedStep *box3d_begin_skipped_step(b3WorldId p_world, const b3BodyId *p_bodies, int p_body_count) {
	b3World *world = b3GetUnlockedWorldFromId(p_world);
	if (world == NULL) {
		return NULL;
	}

	Box3DSkippedStep *step = calloc(1, sizeof(Box3DSkippedStep));
	step->world = p_world;
	step->bodies = calloc(p_body_count, sizeof(SkippedBody));

	int max_contacts = 0;
	for (int i = 0; i < p_body_count; i++) {
		b3Body *body = b3GetBodyFullId(world, p_bodies[i]);
		b3BodyState *state = b3GetBodyState(world, body);
		b3BodySim *sim = b3GetBodySim(world, body);
		if (state == NULL || sim->invMass == 0.0f) {
			continue; // Asleep, or listed twice.
		}
		SkippedBody *saved = &step->bodies[step->body_count++];
		saved->sim = *sim;
		saved->linear_velocity = state->linearVelocity;
		saved->angular_velocity = state->angularVelocity;
		saved->sleep_time = body->sleepTime;
		saved->sleep_velocity = body->sleepVelocity;
		max_contacts += body->contactCount;

		body->sleepTime = 0.0f; // Or it could fall asleep, or have its island split for that, a step early.
		state->linearVelocity = b3Vec3_zero;
		state->angularVelocity = b3Vec3_zero;
		sim->invMass = 0.0f;
		sim->invInertiaLocal = b3Mat3_zero;
		sim->invInertiaWorld = b3Mat3_zero;
	}

	// A contact between two of the bodies is saved twice, which does no harm.
	step->contacts = calloc(max_contacts, sizeof(SkippedContact));
	for (int i = 0; i < step->body_count; i++) {
		const b3Body *body = b3Array_Get(world->bodies, step->bodies[i].sim.bodyId);
		ask_about_new_contacts(world, body, true);
		for (int key = body->headContactKey; key != B3_NULL_INDEX;) {
			b3Contact *contact = b3Array_Get(world->contacts, key >> 1);
			key = contact->edges[key & 1].nextKey;
			contact->flags &= ~b3_simEnablePreSolveEvents; // Set if it's the other body's too.

			SkippedContact *saved = &step->contacts[step->contact_count++];
			saved->contact = *contact;
			if (contact->manifoldCount > 0) {
				const size_t size = contact->manifoldCount * sizeof(b3Manifold);
				saved->manifolds = malloc(size);
				memcpy(saved->manifolds, contact->manifolds, size);
			}
			if ((contact->flags & b3_simTouchingFlag) == 0) {
				contact->flags |= b3_simEnablePreSolveEvents;
			}
		}
	}

	step->pre_solve = world->preSolveFcn;
	step->pre_solve_context = world->preSolveContext;
	world->preSolveFcn = refuse_contact;
	return step;
}

static void clear_impulses(b3Contact *p_contact) {
	for (int i = 0; i < p_contact->manifoldCount; i++) {
		b3Manifold *manifold = &p_contact->manifolds[i];
		manifold->twistImpulse = 0.0f;
		manifold->frictionImpulse = b3Vec3_zero;
		manifold->rollingImpulse = b3Vec3_zero;
		for (int j = 0; j < manifold->pointCount; j++) {
			manifold->points[j].normalImpulse = 0.0f;
			manifold->points[j].totalNormalImpulse = 0.0f;
		}
	}
}

static void restore_contact(b3World *p_world, const SkippedContact *p_saved) {
	const b3Contact *before = &p_saved->contact;
	b3Contact *contact = b3Array_Get(p_world->contacts, before->contactId);
	if (contact->setIndex == B3_NULL_INDEX || contact->generation != before->generation) {
		return; // The shapes moved apart.
	}

	if (contact->manifoldCount == before->manifoldCount && ((contact->flags ^ before->flags) & b3_contactTouchingFlag) == 0) {
		if (contact->manifoldCount > 0) {
			memcpy(contact->manifolds, p_saved->manifolds, contact->manifoldCount * sizeof(b3Manifold));
		}
		contact->flags = before->flags;
		contact->cachedRotationA = before->cachedRotationA;
		contact->cachedRotationB = before->cachedRotationB;
		contact->cachedRelativePose = before->cachedRelativePose;
		if ((contact->flags & b3_simMeshContact) == 0) {
			contact->convexContact = before->convexContact;
		}
		return;
	}

	clear_impulses(contact);
}

void box3d_end_skipped_step(Box3DSkippedStep *p_step) {
	if (p_step == NULL) {
		return;
	}
	b3World *world = b3GetUnlockedWorldFromId(p_step->world);

	for (int i = 0; i < p_step->body_count; i++) {
		const SkippedBody *saved = &p_step->bodies[i];
		b3Body *body = b3Array_Get(world->bodies, saved->sim.bodyId);
		*b3GetBodySim(world, body) = saved->sim;
		b3BodyState *state = b3GetBodyState(world, body);
		if (state != NULL) {
			state->linearVelocity = saved->linear_velocity;
			state->angularVelocity = saved->angular_velocity;
			body->sleepTime = saved->sleep_time;
			body->sleepVelocity = saved->sleep_velocity;
		}
		if (body->bodyMoveIndex != B3_NULL_INDEX && body->bodyMoveIndex < world->bodyMoveEvents.count) {
			world->bodyMoveEvents.data[body->bodyMoveIndex].transform = saved->sim.transform;
		}
	}

	for (int i = 0; i < p_step->contact_count; i++) {
		restore_contact(world, &p_step->contacts[i]);
		free(p_step->contacts[i].manifolds);
	}

	world->preSolveFcn = p_step->pre_solve;
	world->preSolveContext = p_step->pre_solve_context;
	for (int i = 0; i < p_step->body_count; i++) {
		const b3Body *body = b3Array_Get(world->bodies, p_step->bodies[i].sim.bodyId);
		ask_about_new_contacts(world, body, false);
		for (int key = body->headContactKey; key != B3_NULL_INDEX;) {
			b3Contact *contact = b3Array_Get(world->contacts, key >> 1);
			key = contact->edges[key & 1].nextKey;
			if ((contact->flags & b3_simEnablePreSolveEvents) == 0) {
				continue;
			}
			// Created in this step, or began to touch a mesh, which doesn't ask.
			contact->flags &= ~(b3_simEnablePreSolveEvents | b3_relativeTransformValid);
			if ((contact->flags & b3_simMeshContact) == 0) {
				memset(&contact->convexContact, 0, sizeof(contact->convexContact));
			}
			clear_impulses(contact);
		}
	}

	free(p_step->contacts);
	free(p_step->bodies);
	free(p_step);
}
