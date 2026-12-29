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

// Reaches into Box3D: only its recordings can save a world, and they copy all of it every time. What has to be saved is what
// b3SerializeWorld() writes.

#include "box3d_world_states.h"

#include "body.h"
#include "contact.h"
#include "island.h"
#include "joint.h"
#include "physics_world.h"
#include "sensor.h"
#include "shape.h"
#include "solver_set.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

// Smaller ones share more, larger ones cost less when everything moves.
#define ARRAY_CHUNK_SIZE 8192
#define CONTACTS_PER_CHUNK 64
#define ISLANDS_PER_CHUNK 32
#define SETS_PER_CHUNK 16

// A piece of a saved world. States share those that didn't change between them, like all that is asleep: comparing is several
// times faster than copying.
typedef struct Chunk {
	struct Chunk *next_free;
	int references;
	int size;
	int capacity;
	uint8_t data[];
} Chunk;

enum {
	VALUES,
	ID_POOLS,
	SOLVER_SETS,
	BODIES,
	SHAPES,
	FAT_AABBS,
	CONTACTS,
	JOINTS,
	SENSORS,
	ISLANDS,
	PAIRS,
	GRAPH,
	TREES, // Nodes, parents and proxies of each.
	SECTION_COUNT = TREES + 3 * b3_bodyTypeCount,
};

typedef struct Section {
	Chunk **chunks;
	int chunk_count;
	int object_count;
} Section;

typedef struct WorldState {
	Section sections[SECTION_COUNT];
} WorldState;

struct Box3DWorldStates {
	b3WorldId world;
	WorldState *slots;
	int slot_count;
	WorldState now;
	Chunk *free_chunks[SECTION_COUNT];
	int free_chunk_counts[SECTION_COUNT];
	// Which bodies haven't been awake since the last save.
	bool *slept_on;
	int slept_on_capacity;
};

typedef struct TreeValues {
	uint64_t version;
	int node_end;
	int pair_free_list;
	int proxy_count;
	int proxy_free_list;
	int dfs_ordered;
} TreeValues;

typedef struct WorldValues {
	b3Vec3 gravity;
	float hit_event_threshold;
	float restitution_threshold;
	int restitution_iterations;
	float max_linear_speed;
	float isotropic_inertia_tolerance;
	float contact_speed;
	float contact_hertz;
	float contact_damping_ratio;
	float contact_recycle_distance;
	uint64_t step_index;
	float inv_h;
	float inv_dt;
	int end_event_array_index;
	int compound_shape_count;
	b3Capacity max_capacity;
	uint32_t pair_count;
	TreeValues trees[b3_bodyTypeCount];
	bool enable_sleep;
	bool enable_warm_starting;
	bool enable_continuous;
	bool enable_speculative;
	bool enable_restitution_propagation;
} WorldValues;

// Chunks.

static Chunk *take_chunk(Box3DWorldStates *p_states, int p_section, int p_capacity) {
	Chunk *chunk = p_states->free_chunks[p_section];
	if (chunk != NULL) {
		p_states->free_chunks[p_section] = chunk->next_free;
		p_states->free_chunk_counts[p_section]--;
	}
	if (chunk == NULL || chunk->capacity < p_capacity) {
		free(chunk);
		// Rounded up, as large ones are never quite the same size twice.
		const int capacity = p_capacity > 4096 ? (p_capacity + 4095) / 4096 * 4096 : p_capacity;
		chunk = malloc(sizeof(Chunk) + capacity);
		chunk->capacity = capacity;
	}
	chunk->references = 0;
	return chunk;
}

static inline void set_chunk(Box3DWorldStates *p_states, int p_section, Chunk **p_place, Chunk *p_chunk) {
	Chunk *old = *p_place;
	if (old == p_chunk) {
		return;
	}
	if (p_chunk != NULL) {
		p_chunk->references++;
	}
	if (old != NULL && --old->references == 0) {
		// The next save takes no more than this.
		if (p_states->free_chunk_counts[p_section] < p_states->now.sections[p_section].chunk_count) {
			old->next_free = p_states->free_chunks[p_section];
			p_states->free_chunks[p_section] = old;
			p_states->free_chunk_counts[p_section]++;
		} else {
			free(old);
		}
	}
	*p_place = p_chunk;
}

static void resize_section(Box3DWorldStates *p_states, WorldState *p_state, int p_section, int p_object_count, int p_chunk_count) {
	Section *section = &p_state->sections[p_section];
	section->object_count = p_object_count;
	if (section->chunk_count == p_chunk_count) {
		return;
	}
	for (int i = p_chunk_count; i < section->chunk_count; i++) {
		set_chunk(p_states, p_section, &section->chunks[i], NULL);
	}
	section->chunks = realloc(section->chunks, (p_chunk_count + 1) * sizeof(Chunk *));
	for (int i = section->chunk_count; i < p_chunk_count; i++) {
		section->chunks[i] = NULL;
	}
	section->chunk_count = p_chunk_count;
}

static void copy_state(Box3DWorldStates *p_states, WorldState *p_to, const WorldState *p_from) {
	for (int i = 0; i < SECTION_COUNT; i++) {
		const Section *from = &p_from->sections[i];
		resize_section(p_states, p_to, i, from->object_count, from->chunk_count);
		// Backwards, so that the next save gets them in order: the memory a place had before is about the right size for it.
		for (int j = from->chunk_count - 1; j >= 0; j--) {
			set_chunk(p_states, i, &p_to->sections[i].chunks[j], from->chunks[j]);
		}
	}
}

static inline bool are_same(const Chunk *p_a, const Chunk *p_b) {
	return p_a == p_b || (p_a->size == p_b->size && memcmp(p_a->data, p_b->data, p_a->size) == 0);
}

// Writes a chunk of the state we're in, which only becomes a new one where it differs.
typedef struct Writer {
	Box3DWorldStates *states;
	int section;
	Chunk **place;
	Chunk *chunk; // NULL as long as there's no difference.
	int size;
} Writer;

static Writer begin_chunk(Box3DWorldStates *p_states, int p_section, int p_index) {
	return (Writer){ p_states, p_section, &p_states->now.sections[p_section].chunks[p_index], NULL, 0 };
}

static void start_chunk(Writer *p_writer, int p_size) {
	// It will be about as large as the last one.
	const Chunk *old = *p_writer->place;
	p_writer->chunk = take_chunk(p_writer->states, p_writer->section, b3MaxInt(p_size, old != NULL ? old->size + old->size / 4 : 0));
	if (p_writer->size > 0) {
		memcpy(p_writer->chunk->data, old->data, p_writer->size);
	}
}

static void grow_chunk(Writer *p_writer, int p_size) {
	p_writer->chunk->capacity = p_size + p_size / 2;
	p_writer->chunk = realloc(p_writer->chunk, sizeof(Chunk) + p_writer->chunk->capacity);
}

B3_FORCE_INLINE void write_bytes(Writer *p_writer, const void *p_data, int p_size) {
	if (p_size == 0) {
		return;
	}
	const int start = p_writer->size;
	const int end = start + p_size;
	if (p_writer->chunk == NULL) {
		const Chunk *old = *p_writer->place;
		if (old != NULL && end <= old->size && memcmp(old->data + start, p_data, p_size) == 0) {
			p_writer->size = end;
			return;
		}
		start_chunk(p_writer, end);
	} else if (end > p_writer->chunk->capacity) {
		grow_chunk(p_writer, end);
	}
	memcpy(p_writer->chunk->data + start, p_data, p_size);
	p_writer->size = end;
}

static void end_chunk(Writer *p_writer) {
	const Chunk *old = *p_writer->place;
	if (p_writer->chunk == NULL) {
		if (old != NULL && old->size == p_writer->size) {
			return;
		}
		start_chunk(p_writer, p_writer->size);
	}
	p_writer->chunk->size = p_writer->size;
	set_chunk(p_writer->states, p_writer->section, p_writer->place, p_writer->chunk);
}

static inline void read_bytes(const uint8_t **p_from, void *r_data, int p_size) {
	if (p_size > 0) {
		memcpy(r_data, *p_from, p_size);
		*p_from += p_size;
	}
}

static inline int read_int(const uint8_t **p_from) {
	int value;
	read_bytes(p_from, &value, sizeof(int));
	return value;
}

#define WRITE_ARRAY(m_writer, m_array)                                                                \
	do {                                                                                              \
		write_bytes(m_writer, &(m_array).count, sizeof(int));                                         \
		write_bytes(m_writer, (m_array).data, (m_array).count * (int)sizeof(*(m_array).data));        \
	} while (0)

#define READ_ARRAY(m_from, m_array)                                                                   \
	do {                                                                                              \
		const int array_count = read_int(m_from);                                                     \
		b3Array_Resize(m_array, array_count);                                                         \
		read_bytes(m_from, (m_array).data, array_count * (int)sizeof(*(m_array).data));               \
	} while (0)

static inline int count_chunks(int p_objects, int p_per_chunk) {
	return (p_objects + p_per_chunk - 1) / p_per_chunk;
}

static void save_array(Box3DWorldStates *p_states, int p_section, const void *p_data, int p_count, int p_object_size) {
	const int per_chunk = ARRAY_CHUNK_SIZE / p_object_size;
	const int chunk_count = count_chunks(p_count, per_chunk);
	resize_section(p_states, &p_states->now, p_section, p_count, chunk_count);
	for (int i = 0; i < chunk_count; i++) {
		Writer writer = begin_chunk(p_states, p_section, i);
		write_bytes(&writer, (const uint8_t *)p_data + i * per_chunk * p_object_size, b3MinInt(per_chunk, p_count - i * per_chunk) * p_object_size);
		end_chunk(&writer);
	}
}

// The chunk to go back to, or NULL if we're in that state already.
static inline const Chunk *get_changed(const Box3DWorldStates *p_states, const WorldState *p_state, int p_section, int p_index) {
	const Section *now = &p_states->now.sections[p_section];
	const Chunk *chunk = p_state->sections[p_section].chunks[p_index];
	return p_index < now->chunk_count && now->chunks[p_index] == chunk ? NULL : chunk;
}

static void restore_array(const Box3DWorldStates *p_states, const WorldState *p_state, int p_section, void *r_data, int p_object_size) {
	const int per_chunk = ARRAY_CHUNK_SIZE / p_object_size;
	for (int i = 0; i < p_state->sections[p_section].chunk_count; i++) {
		const Chunk *chunk = get_changed(p_states, p_state, p_section, i);
		if (chunk != NULL) {
			memcpy((uint8_t *)r_data + i * per_chunk * p_object_size, chunk->data, chunk->size);
		}
	}
}

// Contacts. Each chunk starts with how they're linked to others: the rest can't change while both bodies sleep.

#define CONTACT_LINKS_SIZE ((int)offsetof(b3Contact, manifolds))
#define CONTACT_START_SIZE (CONTACT_LINKS_SIZE + (int)sizeof(uint32_t))
#define CONTACT_REST_START ((int)offsetof(b3Contact, manifoldCount))
#define CONTACT_REST_SIZE ((int)sizeof(b3Contact) - CONTACT_REST_START)

static void write_contact(Writer *p_writer, const b3Contact *p_contact) {
	if (p_contact->flags & b3_simMeshContact) {
		b3Contact contact = *p_contact;
		contact.meshContact.triangleCache.data = NULL;
		contact.meshContact.triangleCache.capacity = 0;
		write_bytes(p_writer, (const uint8_t *)&contact + CONTACT_REST_START, CONTACT_REST_SIZE);
		write_bytes(p_writer, p_contact->meshContact.triangleCache.data, p_contact->meshContact.triangleCache.count * (int)sizeof(b3TriangleCache));
	} else {
		write_bytes(p_writer, (const uint8_t *)p_contact + CONTACT_REST_START, CONTACT_REST_SIZE);
	}
	write_bytes(p_writer, p_contact->manifolds, p_contact->manifoldCount * (int)sizeof(b3Manifold));
}

static void free_contact(b3World *p_world, b3Contact *p_contact) {
	b3FreeManifolds(p_world, p_contact->manifolds, p_contact->manifoldCount);
	p_contact->manifolds = NULL;
	p_contact->manifoldCount = 0;
	if (p_contact->flags & b3_simMeshContact) {
		b3Array_Destroy(p_contact->meshContact.triangleCache);
	}
}

static void read_contact(const uint8_t **p_links, const uint8_t **p_from, b3World *p_world, b3Contact *r_contact, int p_id) {
	b3Contact old = *r_contact;
	const bool was_used = old.contactId == p_id;
	read_bytes(p_links, r_contact, CONTACT_LINKS_SIZE);
	read_bytes(p_links, &r_contact->generation, sizeof(uint32_t));
	if (r_contact->contactId != p_id) {
		if (was_used) {
			free_contact(p_world, &old);
		}
		r_contact->manifolds = NULL;
		r_contact->manifoldCount = 0;
		return;
	}
	read_bytes(p_from, (uint8_t *)r_contact + CONTACT_REST_START, CONTACT_REST_SIZE);

	if (was_used && (old.manifoldCount != r_contact->manifoldCount || ((old.flags ^ r_contact->flags) & b3_simMeshContact))) {
		free_contact(p_world, &old);
	}
	const bool reuse = was_used && old.manifolds != NULL;
	r_contact->manifolds = reuse ? old.manifolds : b3AllocateManifolds(p_world, r_contact->manifoldCount);
	if (r_contact->flags & b3_simMeshContact) {
		const int count = r_contact->meshContact.triangleCache.count;
		if (was_used && (old.flags & b3_simMeshContact)) {
			r_contact->meshContact.triangleCache = old.meshContact.triangleCache;
		}
		b3Array_Resize(r_contact->meshContact.triangleCache, count);
		read_bytes(p_from, r_contact->meshContact.triangleCache.data, count * (int)sizeof(b3TriangleCache));
	}
	read_bytes(p_from, r_contact->manifolds, r_contact->manifoldCount * (int)sizeof(b3Manifold));
}

// Fills in `slept_on`. Waking starts a body's sleep time over, and a single step isn't long enough for it to fall asleep again.
static void find_sleepers(Box3DWorldStates *p_states, const b3World *p_world) {
	const int count = p_world->bodies.count;
	if (count > p_states->slept_on_capacity) {
		p_states->slept_on_capacity = count + count / 2;
		p_states->slept_on = realloc(p_states->slept_on, p_states->slept_on_capacity * sizeof(bool));
	}
	bool one_step = false;
	if (p_states->now.sections[VALUES].chunk_count > 0) {
		uint64_t last_step;
		memcpy(&last_step, p_states->now.sections[VALUES].chunks[0]->data + offsetof(WorldValues, step_index), sizeof(uint64_t));
		one_step = p_world->stepIndex - last_step <= 1 && p_world->inv_dt * B3_TIME_TO_SLEEP > 1.0f;
	}
	for (int i = 0; i < count; i++) {
		const b3Body *body = &p_world->bodies.data[i];
		p_states->slept_on[i] = one_step && (body->setIndex == b3_staticSet || (body->setIndex >= b3_firstSleepingSet && body->sleepTime >= B3_TIME_TO_SLEEP));
	}
}

static void save_contacts(Box3DWorldStates *p_states, const b3World *p_world) {
	const int count = p_world->contacts.count;
	const int chunk_count = count_chunks(count, CONTACTS_PER_CHUNK);
	resize_section(p_states, &p_states->now, CONTACTS, count, chunk_count);
	for (int i = 0; i < chunk_count; i++) {
		const int end = b3MinInt((i + 1) * CONTACTS_PER_CHUNK, count);
		bool slept_on = p_states->now.sections[CONTACTS].chunks[i] != NULL;
		Writer writer = begin_chunk(p_states, CONTACTS, i);
		for (int j = i * CONTACTS_PER_CHUNK; j < end; j++) {
			const b3Contact *contact = &p_world->contacts.data[j];
			write_bytes(&writer, contact, CONTACT_LINKS_SIZE);
			write_bytes(&writer, &contact->generation, sizeof(uint32_t));
			slept_on = slept_on && (contact->contactId != j || (p_states->slept_on[contact->edges[0].bodyId] && p_states->slept_on[contact->edges[1].bodyId]));
		}
		if (slept_on && writer.chunk == NULL) {
			continue;
		}
		for (int j = i * CONTACTS_PER_CHUNK; j < end; j++) {
			if (p_world->contacts.data[j].contactId == j) {
				write_contact(&writer, &p_world->contacts.data[j]);
			}
		}
		end_chunk(&writer);
	}
}

static void restore_contacts(const Box3DWorldStates *p_states, const WorldState *p_state, b3World *p_world) {
	const int old_count = p_world->contacts.count;
	const int count = p_state->sections[CONTACTS].object_count;
	for (int i = count; i < old_count; i++) {
		if (p_world->contacts.data[i].contactId == i) {
			free_contact(p_world, &p_world->contacts.data[i]);
		}
	}
	b3Array_Resize(p_world->contacts, count);
	for (int i = old_count; i < count; i++) {
		p_world->contacts.data[i] = (b3Contact){ .contactId = B3_NULL_INDEX };
	}
	for (int i = 0; i < p_state->sections[CONTACTS].chunk_count; i++) {
		const Chunk *chunk = get_changed(p_states, p_state, CONTACTS, i);
		if (chunk != NULL) {
			const int end = b3MinInt((i + 1) * CONTACTS_PER_CHUNK, count);
			const uint8_t *links = chunk->data;
			const uint8_t *from = chunk->data + (end - i * CONTACTS_PER_CHUNK) * CONTACT_START_SIZE;
			for (int j = i * CONTACTS_PER_CHUNK; j < end; j++) {
				read_contact(&links, &from, p_world, &p_world->contacts.data[j], j);
			}
		}
	}
}

// Solver sets. The first ones are large, and each has a chunk of its own.

static inline int get_first_set(int p_chunk) {
	return p_chunk <= b3_firstSleepingSet ? p_chunk : b3_firstSleepingSet + (p_chunk - b3_firstSleepingSet) * SETS_PER_CHUNK;
}

static void free_set(b3SolverSet *p_set) {
	b3Array_Destroy(p_set->bodySims);
	b3Array_Destroy(p_set->bodyStates);
	b3Array_Destroy(p_set->jointSims);
	b3Array_Destroy(p_set->contactIndices);
	b3Array_Destroy(p_set->islandSims);
}

static void save_sets(Box3DWorldStates *p_states, b3World *p_world) {
	const int count = b3GetSolverSetCount(p_world);
	const int chunk_count = b3_firstSleepingSet + count_chunks(count - b3_firstSleepingSet, SETS_PER_CHUNK);
	resize_section(p_states, &p_states->now, SOLVER_SETS, count, chunk_count);
	for (int i = 0; i < chunk_count; i++) {
		Writer writer = begin_chunk(p_states, SOLVER_SETS, i);
		for (int j = get_first_set(i); j < b3MinInt(get_first_set(i + 1), count); j++) {
			const b3SolverSet *set = b3GetSolverSet(p_world, j);
			write_bytes(&writer, &set->setIndex, sizeof(int));
			WRITE_ARRAY(&writer, set->bodySims);
			WRITE_ARRAY(&writer, set->bodyStates);
			WRITE_ARRAY(&writer, set->jointSims);
			WRITE_ARRAY(&writer, set->contactIndices);
			WRITE_ARRAY(&writer, set->islandSims);
		}
		end_chunk(&writer);
	}
}

static void restore_sets(const Box3DWorldStates *p_states, const WorldState *p_state, b3World *p_world) {
	const int old_count = b3GetSolverSetCount(p_world);
	const int count = p_state->sections[SOLVER_SETS].object_count;
	for (int i = count; i < old_count; i++) {
		free_set(b3GetSolverSet(p_world, i));
	}
	b3Array_Resize(p_world->sleepingSets, count - b3_firstSleepingSet);
	for (int i = old_count; i < count; i++) {
		*b3GetSolverSet(p_world, i) = (b3SolverSet){ 0 };
	}
	for (int i = 0; i < p_state->sections[SOLVER_SETS].chunk_count; i++) {
		const Chunk *chunk = get_changed(p_states, p_state, SOLVER_SETS, i);
		if (chunk == NULL) {
			continue;
		}
		const uint8_t *from = chunk->data;
		for (int j = get_first_set(i); j < b3MinInt(get_first_set(i + 1), count); j++) {
			b3SolverSet *set = b3GetSolverSet(p_world, j);
			set->setIndex = read_int(&from);
			READ_ARRAY(&from, set->bodySims);
			READ_ARRAY(&from, set->bodyStates);
			READ_ARRAY(&from, set->jointSims);
			READ_ARRAY(&from, set->contactIndices);
			READ_ARRAY(&from, set->islandSims);
			if (set->setIndex == B3_NULL_INDEX) {
				free_set(set); // Unused: it's overwritten when it's used again.
			}
		}
	}
}

static void report_changed_bodies(const Box3DWorldStates *p_states, const WorldState *p_state, b3World *p_world, void (*p_body_changed)(void *, void *), void *p_context) {
	const int count = p_state->sections[SOLVER_SETS].object_count;
	for (int i = b3_staticSet + 1; i < p_state->sections[SOLVER_SETS].chunk_count; i++) {
		if (get_changed(p_states, p_state, SOLVER_SETS, i) == NULL) {
			continue;
		}
		for (int j = get_first_set(i); j < b3MinInt(get_first_set(i + 1), count); j++) {
			const b3SolverSet *set = b3GetSolverSet(p_world, j);
			for (int k = 0; k < set->bodySims.count; k++) {
				p_body_changed(p_world->bodies.data[set->bodySims.data[k].bodyId].userData, p_context);
			}
		}
	}
}

// Islands.

static void free_island(b3Island *p_island) {
	b3Array_Destroy(p_island->bodies);
	b3Array_Destroy(p_island->contacts);
	b3Array_Destroy(p_island->joints);
}

static void save_islands(Box3DWorldStates *p_states, const b3World *p_world) {
	const int count = p_world->islands.count;
	const int chunk_count = count_chunks(count, ISLANDS_PER_CHUNK);
	resize_section(p_states, &p_states->now, ISLANDS, count, chunk_count);
	for (int i = 0; i < chunk_count; i++) {
		Writer writer = begin_chunk(p_states, ISLANDS, i);
		for (int j = i * ISLANDS_PER_CHUNK; j < b3MinInt((i + 1) * ISLANDS_PER_CHUNK, count); j++) {
			const b3Island *island = &p_world->islands.data[j];
			write_bytes(&writer, island, offsetof(b3Island, bodies));
			WRITE_ARRAY(&writer, island->bodies);
			WRITE_ARRAY(&writer, island->contacts);
			WRITE_ARRAY(&writer, island->joints);
		}
		end_chunk(&writer);
	}
}

static void restore_islands(const Box3DWorldStates *p_states, const WorldState *p_state, b3World *p_world) {
	const int old_count = p_world->islands.count;
	const int count = p_state->sections[ISLANDS].object_count;
	for (int i = count; i < old_count; i++) {
		free_island(&p_world->islands.data[i]);
	}
	b3Array_Resize(p_world->islands, count);
	for (int i = old_count; i < count; i++) {
		p_world->islands.data[i] = (b3Island){ 0 };
	}
	for (int i = 0; i < p_state->sections[ISLANDS].chunk_count; i++) {
		const Chunk *chunk = get_changed(p_states, p_state, ISLANDS, i);
		if (chunk == NULL) {
			continue;
		}
		const uint8_t *from = chunk->data;
		for (int j = i * ISLANDS_PER_CHUNK; j < b3MinInt((i + 1) * ISLANDS_PER_CHUNK, count); j++) {
			b3Island *island = &p_world->islands.data[j];
			read_bytes(&from, island, offsetof(b3Island, bodies));
			READ_ARRAY(&from, island->bodies);
			READ_ARRAY(&from, island->contacts);
			READ_ARRAY(&from, island->joints);
			if (island->islandId == B3_NULL_INDEX) {
				free_island(island);
			}
		}
	}
}

// Sensors, a chunk each.

static void save_sensors(Box3DWorldStates *p_states, const b3World *p_world) {
	const int count = p_world->sensors.count;
	resize_section(p_states, &p_states->now, SENSORS, count, count);
	for (int i = 0; i < count; i++) {
		const b3Sensor *sensor = &p_world->sensors.data[i];
		Writer writer = begin_chunk(p_states, SENSORS, i);
		write_bytes(&writer, &sensor->shapeId, sizeof(int));
		WRITE_ARRAY(&writer, sensor->hits);
		WRITE_ARRAY(&writer, sensor->overlaps1);
		WRITE_ARRAY(&writer, sensor->overlaps2);
		end_chunk(&writer);
	}
}

static void restore_sensors(const Box3DWorldStates *p_states, const WorldState *p_state, b3World *p_world) {
	const int old_count = p_world->sensors.count;
	const int count = p_state->sections[SENSORS].object_count;
	for (int i = count; i < old_count; i++) {
		b3Sensor *sensor = &p_world->sensors.data[i];
		b3Array_Destroy(sensor->hits);
		b3Array_Destroy(sensor->overlaps1);
		b3Array_Destroy(sensor->overlaps2);
	}
	b3Array_Resize(p_world->sensors, count);
	for (int i = old_count; i < count; i++) {
		p_world->sensors.data[i] = (b3Sensor){ 0 };
	}
	for (int i = 0; i < count; i++) {
		const Chunk *chunk = get_changed(p_states, p_state, SENSORS, i);
		if (chunk != NULL) {
			const uint8_t *from = chunk->data;
			b3Sensor *sensor = &p_world->sensors.data[i];
			sensor->shapeId = read_int(&from);
			READ_ARRAY(&from, sensor->hits);
			READ_ARRAY(&from, sensor->overlaps1);
			READ_ARRAY(&from, sensor->overlaps2);
		}
	}
}

// The constraint graph, a chunk for each color.

static void save_graph(Box3DWorldStates *p_states, const b3World *p_world) {
	resize_section(p_states, &p_states->now, GRAPH, B3_GRAPH_COLOR_COUNT, B3_GRAPH_COLOR_COUNT);
	for (int i = 0; i < B3_GRAPH_COLOR_COUNT; i++) {
		const b3GraphColor *color = &p_world->constraintGraph.colors[i];
		Writer writer = begin_chunk(p_states, GRAPH, i);
		if (i != B3_OVERFLOW_INDEX) {
			write_bytes(&writer, &color->bodySet.blockCount, sizeof(uint32_t));
			write_bytes(&writer, color->bodySet.bits, color->bodySet.blockCount * (int)sizeof(uint64_t));
		}
		WRITE_ARRAY(&writer, color->jointSims);
		WRITE_ARRAY(&writer, color->convexContacts);
		WRITE_ARRAY(&writer, color->contacts);
		end_chunk(&writer);
	}
}

static void restore_graph(const Box3DWorldStates *p_states, const WorldState *p_state, b3World *p_world) {
	for (int i = 0; i < B3_GRAPH_COLOR_COUNT; i++) {
		const Chunk *chunk = get_changed(p_states, p_state, GRAPH, i);
		if (chunk == NULL) {
			continue;
		}
		const uint8_t *from = chunk->data;
		b3GraphColor *color = &p_world->constraintGraph.colors[i];
		if (i != B3_OVERFLOW_INDEX) {
			b3BitSet *set = &color->bodySet;
			const uint32_t count = read_int(&from);
			if (count > set->blockCount) {
				b3GrowBitSet(set, count);
			} else {
				// It grows without clearing.
				memset(set->bits + count, 0, (set->blockCount - count) * sizeof(uint64_t));
				set->blockCount = count;
			}
			read_bytes(&from, set->bits, count * (int)sizeof(uint64_t));
		}
		READ_ARRAY(&from, color->jointSims);
		READ_ARRAY(&from, color->convexContacts);
		READ_ARRAY(&from, color->contacts);
	}
}

// Trees and the set of pairs.

static void save_broad_phase(Box3DWorldStates *p_states, const b3BroadPhase *p_broad_phase) {
	for (int i = 0; i < b3_bodyTypeCount; i++) {
		const b3DynamicTree *tree = &p_broad_phase->trees[i];
		save_array(p_states, TREES + 3 * i, tree->nodes, tree->nodeEnd, sizeof(b3TreeNode));
		save_array(p_states, TREES + 3 * i + 1, tree->parents, tree->nodeEnd, sizeof(int32_t));
		save_array(p_states, TREES + 3 * i + 2, tree->proxies, tree->proxyCapacity, sizeof(b3TreeProxy));
	}
	save_array(p_states, PAIRS, p_broad_phase->pairSet.items, p_broad_phase->pairSet.capacity, sizeof(b3SetItem));
}

static void restore_broad_phase(Box3DWorldStates *p_states, const WorldState *p_state, b3BroadPhase *p_broad_phase) {
	for (int i = 0; i < b3_bodyTypeCount; i++) {
		b3DynamicTree *tree = &p_broad_phase->trees[i];
		const int node_count = p_state->sections[TREES + 3 * i].object_count;
		if (node_count > tree->nodeCapacity) {
			b3TreeNode *nodes = b3Alloc(node_count * sizeof(b3TreeNode));
			int32_t *parents = b3Alloc(node_count * sizeof(int32_t));
			memcpy(nodes, tree->nodes, tree->nodeCapacity * sizeof(b3TreeNode));
			memcpy(parents, tree->parents, tree->nodeCapacity * sizeof(int32_t));
			b3Free(tree->nodes, tree->nodeCapacity * sizeof(b3TreeNode));
			b3Free(tree->parents, tree->nodeCapacity * sizeof(int32_t));
			b3Free(tree->swapNodes, tree->nodeCapacity * sizeof(b3TreeNode));
			tree->nodes = nodes;
			tree->parents = parents;
			tree->swapNodes = NULL;
			tree->nodeCapacity = node_count;
		}
		const int proxy_capacity = p_state->sections[TREES + 3 * i + 2].object_count;
		if (proxy_capacity != tree->proxyCapacity) {
			b3Free(tree->proxies, tree->proxyCapacity * sizeof(b3TreeProxy));
			tree->proxies = b3Alloc(proxy_capacity * sizeof(b3TreeProxy));
			tree->proxyCapacity = proxy_capacity;
			resize_section(p_states, &p_states->now, TREES + 3 * i + 2, 0, 0);
		}
		restore_array(p_states, p_state, TREES + 3 * i, tree->nodes, sizeof(b3TreeNode));
		restore_array(p_states, p_state, TREES + 3 * i + 1, tree->parents, sizeof(int32_t));
		restore_array(p_states, p_state, TREES + 3 * i + 2, tree->proxies, sizeof(b3TreeProxy));
	}

	b3HashSet *pairs = &p_broad_phase->pairSet;
	const uint32_t capacity = p_state->sections[PAIRS].object_count;
	if (capacity != pairs->capacity) {
		b3Free(pairs->items, pairs->capacity * sizeof(b3SetItem));
		pairs->items = b3Alloc(capacity * sizeof(b3SetItem));
		pairs->capacity = capacity;
		resize_section(p_states, &p_states->now, PAIRS, 0, 0);
	}
	restore_array(p_states, p_state, PAIRS, pairs->items, sizeof(b3SetItem));
}

// The rest.

static void save_values(Box3DWorldStates *p_states, const b3World *p_world) {
	WorldValues values;
	memset(&values, 0, sizeof(values));
	values.gravity = p_world->gravity;
	values.hit_event_threshold = p_world->hitEventThreshold;
	values.restitution_threshold = p_world->restitutionThreshold;
	values.restitution_iterations = p_world->restitutionIterations;
	values.max_linear_speed = p_world->maxLinearSpeed;
	values.isotropic_inertia_tolerance = p_world->isotropicInertiaTolerance;
	values.contact_speed = p_world->contactSpeed;
	values.contact_hertz = p_world->contactHertz;
	values.contact_damping_ratio = p_world->contactDampingRatio;
	values.contact_recycle_distance = p_world->contactRecycleDistance;
	values.step_index = p_world->stepIndex;
	values.inv_h = p_world->inv_h;
	values.inv_dt = p_world->inv_dt;
	values.end_event_array_index = p_world->endEventArrayIndex;
	values.compound_shape_count = p_world->compoundShapeCount;
	values.max_capacity = p_world->maxCapacity;
	values.enable_sleep = p_world->enableSleep;
	values.enable_warm_starting = p_world->enableWarmStarting;
	values.enable_continuous = p_world->enableContinuous;
	values.enable_speculative = p_world->enableSpeculative;
	values.enable_restitution_propagation = p_world->enableRestitutionPropagation;
	values.pair_count = p_world->broadPhase.pairSet.count;
	for (int i = 0; i < b3_bodyTypeCount; i++) {
		const b3DynamicTree *tree = &p_world->broadPhase.trees[i];
		values.trees[i].version = tree->version;
		values.trees[i].node_end = tree->nodeEnd;
		values.trees[i].pair_free_list = tree->pairFreeList;
		values.trees[i].proxy_count = tree->proxyCount;
		values.trees[i].proxy_free_list = tree->proxyFreeList;
		values.trees[i].dfs_ordered = tree->dfsOrdered;
	}
	save_array(p_states, VALUES, &values, 1, sizeof(values));
}

static void restore_values(const WorldState *p_state, b3World *p_world) {
	WorldValues values;
	memcpy(&values, p_state->sections[VALUES].chunks[0]->data, sizeof(values));
	p_world->gravity = values.gravity;
	p_world->hitEventThreshold = values.hit_event_threshold;
	p_world->restitutionThreshold = values.restitution_threshold;
	p_world->restitutionIterations = values.restitution_iterations;
	p_world->maxLinearSpeed = values.max_linear_speed;
	p_world->isotropicInertiaTolerance = values.isotropic_inertia_tolerance;
	p_world->contactSpeed = values.contact_speed;
	p_world->contactHertz = values.contact_hertz;
	p_world->contactDampingRatio = values.contact_damping_ratio;
	p_world->contactRecycleDistance = values.contact_recycle_distance;
	p_world->stepIndex = values.step_index;
	p_world->inv_h = values.inv_h;
	p_world->inv_dt = values.inv_dt;
	p_world->endEventArrayIndex = values.end_event_array_index;
	p_world->compoundShapeCount = values.compound_shape_count;
	p_world->maxCapacity = values.max_capacity;
	p_world->enableSleep = values.enable_sleep;
	p_world->enableWarmStarting = values.enable_warm_starting;
	p_world->enableContinuous = values.enable_continuous;
	p_world->enableSpeculative = values.enable_speculative;
	p_world->enableRestitutionPropagation = values.enable_restitution_propagation;
	p_world->broadPhase.pairSet.count = values.pair_count;
	for (int i = 0; i < b3_bodyTypeCount; i++) {
		b3DynamicTree *tree = &p_world->broadPhase.trees[i];
		tree->version = values.trees[i].version;
		tree->nodeEnd = values.trees[i].node_end;
		tree->pairFreeList = values.trees[i].pair_free_list;
		tree->proxyCount = values.trees[i].proxy_count;
		tree->proxyFreeList = values.trees[i].proxy_free_list;
		tree->dfsOrdered = values.trees[i].dfs_ordered != 0;
	}
}

#define ID_POOL_COUNT 6

static void get_id_pools(b3World *p_world, b3IdPool *r_pools[ID_POOL_COUNT]) {
	r_pools[0] = &p_world->bodyIdPool;
	r_pools[1] = &p_world->shapeIdPool;
	r_pools[2] = &p_world->contactIdPool;
	r_pools[3] = &p_world->jointIdPool;
	r_pools[4] = &p_world->islandIdPool;
	r_pools[5] = &p_world->solverSetIdPool;
}

static void save_id_pools(Box3DWorldStates *p_states, b3World *p_world) {
	b3IdPool *pools[ID_POOL_COUNT];
	get_id_pools(p_world, pools);
	resize_section(p_states, &p_states->now, ID_POOLS, ID_POOL_COUNT, ID_POOL_COUNT);
	for (int i = 0; i < ID_POOL_COUNT; i++) {
		Writer writer = begin_chunk(p_states, ID_POOLS, i);
		write_bytes(&writer, &pools[i]->nextIndex, sizeof(int));
		WRITE_ARRAY(&writer, pools[i]->freeArray);
		end_chunk(&writer);
	}
}

static void restore_id_pools(const Box3DWorldStates *p_states, const WorldState *p_state, b3World *p_world) {
	b3IdPool *pools[ID_POOL_COUNT];
	get_id_pools(p_world, pools);
	for (int i = 0; i < ID_POOL_COUNT; i++) {
		const Chunk *chunk = get_changed(p_states, p_state, ID_POOLS, i);
		if (chunk != NULL) {
			const uint8_t *from = chunk->data;
			pools[i]->nextIndex = read_int(&from);
			READ_ARRAY(&from, pools[i]->freeArray);
		}
	}
}

// The materials, geometry and owner of a shape stay as they are.
static void restore_shapes(const Box3DWorldStates *p_states, const WorldState *p_state, b3World *p_world) {
	const int per_chunk = ARRAY_CHUNK_SIZE / sizeof(b3Shape);
	const int old_count = p_world->shapes.count;
	const int count = p_state->sections[SHAPES].object_count;
	b3Array_Resize(p_world->shapes, count);
	for (int i = 0; i < p_state->sections[SHAPES].chunk_count; i++) {
		const Chunk *chunk = get_changed(p_states, p_state, SHAPES, i);
		if (chunk == NULL) {
			continue;
		}
		const uint8_t *from = chunk->data;
		for (int j = i * per_chunk; j < b3MinInt((i + 1) * per_chunk, count); j++) {
			b3Shape *shape = &p_world->shapes.data[j];
			const b3Shape now = j < old_count ? *shape : (b3Shape){ .id = B3_NULL_INDEX };
			read_bytes(&from, shape, sizeof(b3Shape));
			if (now.id == j) {
				shape->materialCount = now.materialCount;
				shape->materials = now.materials;
				shape->userData = now.userData;
				shape->userShape = now.userShape;
				memcpy(&shape->capsule, &now.capsule, sizeof(b3Shape) - offsetof(b3Shape, capsule));
			}
		}
	}
}

// Whether the bodies, shapes and joints are those that were there when it was saved.

static bool is_same_body(const void *p_a, const void *p_b, int p_id) {
	const b3Body *a = p_a;
	const b3Body *b = p_b;
	const bool used = a != NULL && a->id == p_id;
	return used == (b != NULL && b->id == p_id) && (!used || (a->generation == b->generation && a->userData == b->userData));
}

static bool is_same_joint(const void *p_a, const void *p_b, int p_id) {
	const b3Joint *a = p_a;
	const b3Joint *b = p_b;
	const bool used = a != NULL && a->jointId == p_id;
	return used == (b != NULL && b->jointId == p_id) && (!used || (a->generation == b->generation && a->userData == b->userData));
}

static bool is_same_shape(const void *p_a, const void *p_b, int p_id) {
	const b3Shape *a = p_a;
	const b3Shape *b = p_b;
	const bool used = a != NULL && a->id == p_id;
	if (!used || b == NULL || b->id != p_id) {
		return used == (b != NULL && b->id == p_id);
	}
	if (a->generation != b->generation || a->userData != b->userData || a->type != b->type) {
		return false;
	}
	switch (a->type) {
		case b3_meshShape:
			return a->mesh.data == b->mesh.data;
		case b3_heightShape:
			return a->heightField == b->heightField;
		case b3_compoundShape:
			return a->compound == b->compound;
		default:
			return true;
	}
}

static bool has_same_objects(const Section *p_a, const Section *p_b, int p_object_size, bool (*p_is_same)(const void *, const void *, int)) {
	const int per_chunk = ARRAY_CHUNK_SIZE / p_object_size;
	for (int i = 0; i < b3MaxInt(p_a->chunk_count, p_b->chunk_count); i++) {
		const Chunk *a = i < p_a->chunk_count ? p_a->chunks[i] : NULL;
		const Chunk *b = i < p_b->chunk_count ? p_b->chunks[i] : NULL;
		for (int j = 0; j < per_chunk && a != b; j++) {
			const int at = j * p_object_size;
			if (!p_is_same(a != NULL && at < a->size ? a->data + at : NULL, b != NULL && at < b->size ? b->data + at : NULL, i * per_chunk + j)) {
				return false;
			}
		}
	}
	return true;
}

static void save_now(Box3DWorldStates *p_states, b3World *p_world) {
	// Restoring clears these. The last step's events have been read, so they no longer matter.
	for (int i = 0; i < p_world->bodies.count; i++) {
		if (p_world->bodies.data[i].bodyMoveIndex != B3_NULL_INDEX) {
			p_world->bodies.data[i].bodyMoveIndex = B3_NULL_INDEX;
		}
	}
	find_sleepers(p_states, p_world);
	save_values(p_states, p_world);
	save_id_pools(p_states, p_world);
	save_sets(p_states, p_world);
	save_array(p_states, BODIES, p_world->bodies.data, p_world->bodies.count, sizeof(b3Body));
	save_array(p_states, SHAPES, p_world->shapes.data, p_world->shapes.count, sizeof(b3Shape));
	save_array(p_states, FAT_AABBS, p_world->fatAABBs.data, p_world->fatAABBs.count, sizeof(b3AABB));
	save_contacts(p_states, p_world);
	save_array(p_states, JOINTS, p_world->joints.data, p_world->joints.count, sizeof(b3Joint));
	save_sensors(p_states, p_world);
	save_islands(p_states, p_world);
	save_broad_phase(p_states, &p_world->broadPhase);
	save_graph(p_states, p_world);
}

static void free_state(Box3DWorldStates *p_states, WorldState *p_state) {
	for (int i = 0; i < SECTION_COUNT; i++) {
		resize_section(p_states, p_state, i, 0, 0);
		free(p_state->sections[i].chunks);
	}
}

Box3DWorldStates *box3d_create_world_states(b3WorldId p_world) {
	Box3DWorldStates *states = calloc(1, sizeof(Box3DWorldStates));
	states->world = p_world;
	return states;
}

void box3d_destroy_world_states(Box3DWorldStates *p_states) {
	if (p_states == NULL) {
		return;
	}
	for (int i = 0; i < p_states->slot_count; i++) {
		free_state(p_states, &p_states->slots[i]);
	}
	free_state(p_states, &p_states->now);
	for (int i = 0; i < SECTION_COUNT; i++) {
		while (p_states->free_chunks[i] != NULL) {
			free(take_chunk(p_states, i, 0));
		}
	}
	free(p_states->slots);
	free(p_states->slept_on);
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
	save_now(p_states, world);
	copy_state(p_states, &p_states->slots[p_slot], &p_states->now);
}

static bool is_saved(const Box3DWorldStates *p_states, int p_slot) {
	return p_slot < p_states->slot_count && p_states->slots[p_slot].sections[VALUES].chunk_count > 0;
}

bool box3d_restore_world_state(Box3DWorldStates *p_states, int p_slot, void (*p_body_changed)(void *p_user_data, void *p_context), void *p_context) {
	b3World *world = b3GetUnlockedWorldFromId(p_states->world);
	if (world == NULL || !is_saved(p_states, p_slot)) {
		return false;
	}
	const WorldState *state = &p_states->slots[p_slot];
	const WorldState *now = &p_states->now;
	save_now(p_states, world);
	if (!has_same_objects(&now->sections[BODIES], &state->sections[BODIES], sizeof(b3Body), is_same_body) ||
			!has_same_objects(&now->sections[SHAPES], &state->sections[SHAPES], sizeof(b3Shape), is_same_shape) ||
			!has_same_objects(&now->sections[JOINTS], &state->sections[JOINTS], sizeof(b3Joint), is_same_joint)) {
		return false;
	}

	restore_values(state, world);
	restore_id_pools(p_states, state, world);
	restore_sets(p_states, state, world);
	b3Array_Resize(world->bodies, state->sections[BODIES].object_count);
	restore_array(p_states, state, BODIES, world->bodies.data, sizeof(b3Body));
	b3Array_Clear(world->bodyMoveEvents);
	restore_shapes(p_states, state, world);
	b3Array_Resize(world->fatAABBs, state->sections[FAT_AABBS].object_count);
	restore_array(p_states, state, FAT_AABBS, world->fatAABBs.data, sizeof(b3AABB));
	restore_contacts(p_states, state, world);
	b3Array_Resize(world->joints, state->sections[JOINTS].object_count);
	restore_array(p_states, state, JOINTS, world->joints.data, sizeof(b3Joint));
	restore_sensors(p_states, state, world);
	restore_islands(p_states, state, world);
	restore_broad_phase(p_states, state, &world->broadPhase);
	restore_graph(p_states, state, world);
	report_changed_bodies(p_states, state, world, p_body_changed, p_context);
	copy_state(p_states, &p_states->now, state);
	return true;
}

bool box3d_do_world_states_match(const Box3DWorldStates *p_states, int p_slot_a, int p_slot_b) {
	if (!is_saved(p_states, p_slot_a) || !is_saved(p_states, p_slot_b)) {
		return false;
	}
	for (int i = 0; i < SECTION_COUNT; i++) {
		const Section *a = &p_states->slots[p_slot_a].sections[i];
		const Section *b = &p_states->slots[p_slot_b].sections[i];
		if (a->object_count != b->object_count || a->chunk_count != b->chunk_count) {
			return false;
		}
		for (int j = 0; j < a->chunk_count; j++) {
			if (!are_same(a->chunks[j], b->chunks[j])) {
				return false;
			}
		}
	}
	return true;
}
