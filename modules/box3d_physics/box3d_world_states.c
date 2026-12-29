/**************************************************************************/
/*  box3d_world_states.c                                                  */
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

// Reaches into Box3D: only its recordings can save a world, and they lose the pointers to our objects.

#include "box3d_world_states.h"

#include "body.h"
#include "joint.h"
#include "physics_world.h"
#include "recording.h"
#include "shape.h"
#include "world_snapshot.h"

#include <stdlib.h>
#include <string.h>

// What a saved world leaves out of a body, shape or joint, and which one it was.
typedef struct Link {
	void *user_data;
	const void *geometry;
	uint16_t generation;
	bool used;
} Link;

typedef struct Links {
	Link *data;
	int count;
	int capacity;
} Links;

typedef struct WorldLinks {
	Links bodies;
	Links shapes;
	Links joints;
} WorldLinks;

typedef struct WorldState {
	b3RecBuffer image;
	WorldLinks links;
} WorldState;

struct Box3DWorldStates {
	b3WorldId world;
	b3Recording *geometry;
	WorldState *slots;
	int slot_count;
	WorldLinks current;
};

static void resize_links(Links *p_links, int p_count) {
	if (p_count > p_links->capacity) {
		p_links->capacity = p_count;
		p_links->data = realloc(p_links->data, p_count * sizeof(Link));
	}
	p_links->count = p_count;
	if (p_count > 0) {
		memset(p_links->data, 0, p_count * sizeof(Link));
	}
}

static void free_links(WorldLinks *p_links) {
	free(p_links->bodies.data);
	free(p_links->shapes.data);
	free(p_links->joints.data);
}

// Hulls are left to Box3D, which keeps its own copies.
static const void *get_geometry(const b3Shape *p_shape) {
	switch (p_shape->type) {
		case b3_meshShape:
			return p_shape->mesh.data;
		case b3_heightShape:
			return p_shape->heightField;
		case b3_compoundShape:
			return p_shape->compound;
		default:
			return NULL;
	}
}

static void collect_links(b3World *p_world, WorldLinks *r_links) {
	resize_links(&r_links->bodies, p_world->bodies.count);
	for (int i = 0; i < p_world->bodies.count; i++) {
		const b3Body *body = &p_world->bodies.data[i];
		if (body->id == i) {
			r_links->bodies.data[i] = (Link){ body->userData, NULL, body->generation, true };
		}
	}
	resize_links(&r_links->shapes, p_world->shapes.count);
	for (int i = 0; i < p_world->shapes.count; i++) {
		const b3Shape *shape = &p_world->shapes.data[i];
		if (shape->id == i) {
			r_links->shapes.data[i] = (Link){ shape->userData, get_geometry(shape), shape->generation, true };
		}
	}
	resize_links(&r_links->joints, p_world->joints.count);
	for (int i = 0; i < p_world->joints.count; i++) {
		const b3Joint *joint = &p_world->joints.data[i];
		if (joint->jointId == i) {
			r_links->joints.data[i] = (Link){ joint->userData, NULL, joint->generation, true };
		}
	}
}

static bool are_same(const Links *p_a, const Links *p_b) {
	const int count = p_a->count > p_b->count ? p_a->count : p_b->count;
	const Link none = { 0 };
	for (int i = 0; i < count; i++) {
		const Link *a = i < p_a->count ? &p_a->data[i] : &none;
		const Link *b = i < p_b->count ? &p_b->data[i] : &none;
		if (a->used != b->used || a->generation != b->generation || a->user_data != b->user_data || a->geometry != b->geometry) {
			return false;
		}
	}
	return true;
}

static void restore_links(b3World *p_world, const WorldLinks *p_links) {
	for (int i = 0; i < p_links->bodies.count; i++) {
		p_world->bodies.data[i].userData = p_links->bodies.data[i].user_data;
	}
	for (int i = 0; i < p_links->shapes.count; i++) {
		b3Shape *shape = &p_world->shapes.data[i];
		const Link *link = &p_links->shapes.data[i];
		if (!link->used) {
			continue;
		}
		shape->userData = link->user_data;
		// Restored shapes point at the recording's copy.
		if (shape->type == b3_meshShape) {
			shape->mesh.data = link->geometry;
		} else if (shape->type == b3_heightShape) {
			shape->heightField = link->geometry;
		} else if (shape->type == b3_compoundShape) {
			shape->compound = link->geometry;
		}
	}
	for (int i = 0; i < p_links->joints.count; i++) {
		p_world->joints.data[i].userData = p_links->joints.data[i].user_data;
	}
}

Box3DWorldStates *box3d_create_world_states(b3WorldId p_world) {
	Box3DWorldStates *states = calloc(1, sizeof(Box3DWorldStates));
	states->world = p_world;
	states->geometry = b3CreateRecording(0);
	return states;
}

void box3d_destroy_world_states(Box3DWorldStates *p_states) {
	if (p_states == NULL) {
		return;
	}
	for (int i = 0; i < p_states->slot_count; i++) {
		b3RecBufFree(&p_states->slots[i].image);
		free_links(&p_states->slots[i].links);
	}
	free_links(&p_states->current);
	free(p_states->slots);
	b3DestroyRecording(p_states->geometry);
	free(p_states);
}

void box3d_save_world_state(Box3DWorldStates *p_states, int p_slot) {
	b3World *world = b3GetUnlockedWorldFromId(p_states->world);
	if (world == NULL) {
		return;
	}
	if (p_slot >= p_states->slot_count) {
		p_states->slots = realloc(p_states->slots, (p_slot + 1) * sizeof(WorldState));
		memset(p_states->slots + p_states->slot_count, 0, (p_slot + 1 - p_states->slot_count) * sizeof(WorldState));
		p_states->slot_count = p_slot + 1;
	}
	// Restoring clears these. The last step's events have been read, so they no longer matter.
	for (int i = 0; i < world->bodies.count; i++) {
		world->bodies.data[i].bodyMoveIndex = B3_NULL_INDEX;
	}
	WorldState *state = &p_states->slots[p_slot];
	state->image.size = 0;
	b3SerializeWorld(world, &state->image, p_states->geometry);
	collect_links(world, &state->links);
}

bool box3d_restore_world_state(Box3DWorldStates *p_states, int p_slot) {
	b3World *world = b3GetUnlockedWorldFromId(p_states->world);
	if (world == NULL || p_slot >= p_states->slot_count || p_states->slots[p_slot].image.size == 0) {
		return false;
	}
	const WorldState *state = &p_states->slots[p_slot];

	collect_links(world, &p_states->current);
	if (!are_same(&p_states->current.bodies, &state->links.bodies) || !are_same(&p_states->current.shapes, &state->links.shapes) || !are_same(&p_states->current.joints, &state->links.joints)) {
		return false;
	}

	const b3GeometryRegistry *registry = &p_states->geometry->registry;
	b3RegistrySlot *geometry = calloc(registry->entries.count + 1, sizeof(b3RegistrySlot));
	for (int i = 0; i < registry->entries.count; i++) {
		geometry[i].kind = registry->entries.data[i].kind;
		geometry[i].byteCount = registry->entries.data[i].byteCount;
		geometry[i].bytes = registry->entries.data[i].bytes;
	}
	b3RecReader reader = { 0 };
	reader.slots = geometry;
	reader.slotCount = registry->entries.count;
	reader.ok = true;

	// A hull without shapes is freed, and would come back at another address.
	const b3HullData **hulls = calloc(world->shapes.count + 1, sizeof(b3HullData *));
	const int shape_count = world->shapes.count;
	for (int i = 0; i < shape_count; i++) {
		const b3Shape *shape = &world->shapes.data[i];
		if (shape->id == i && shape->type == b3_hullShape) {
			hulls[i] = b3AddHullToDatabase(world, shape->hull);
		}
	}

	const bool restored = b3DeserializeIntoShell(state->image.data, state->image.size, world, &reader);
	free(geometry);
	for (int i = 0; i < shape_count; i++) {
		if (hulls[i] != NULL) {
			b3RemoveHullFromDatabase(world, hulls[i]);
		}
	}
	free(hulls);
	if (restored) {
		restore_links(world, &state->links);
	}
	return restored;
}

bool box3d_do_world_states_match(const Box3DWorldStates *p_states, int p_slot_a, int p_slot_b) {
	if (p_slot_a >= p_states->slot_count || p_slot_b >= p_states->slot_count) {
		return false;
	}
	const b3RecBuffer *a = &p_states->slots[p_slot_a].image;
	const b3RecBuffer *b = &p_states->slots[p_slot_b].image;
	return a->size > 0 && a->size == b->size && memcmp(a->data, b->data, a->size) == 0;
}
