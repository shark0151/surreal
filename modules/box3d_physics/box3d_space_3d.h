/**************************************************************************/
/*  box3d_space_3d.h                                                      */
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

#pragma once

#include "box3d_collision_object_3d.h"

#include "servers/physics_3d/physics_server_3d_enums.h"

class Box3DJoint3D;
class Box3DPhysicsDirectSpaceState3D;
struct Box3DWorldStates;

class Box3DSpace3D {
public:
	// Bits of the user material id of shapes.
	enum MaterialFlags : uint64_t {
		MATERIAL_ROUGH = 1,
		MATERIAL_ABSORBENT = 2,
	};

private:
	SelfList<Box3DCollisionObject3D>::List dirty_objects;
	SelfList<Box3DBody3D>::List bodies;
	SelfList<Box3DBody3D>::List pre_step_bodies;
	SelfList<Box3DBody3D>::List call_queries_bodies;
	// Whose step state isn't in `state_now` yet.
	SelfList<Box3DBody3D>::List changed_bodies;

	SelfList<Box3DJoint3D>::List dirty_joints;

	LocalVector<Box3DArea3D *> areas;
	LocalVector<b3ContactData> contact_buffer;
	LocalVector<Box3DBody3D *> contact_bodies;
	// Sit out the next step.
	LocalVector<Box3DBody3D *> skipping_bodies;

	struct SavedState;
	LocalVector<SavedState *> saved_states;
	SavedState *state_now = nullptr;
	Box3DWorldStates *world_states = nullptr;
	bool body_list_changed = true;

	RID rid;

	b3WorldId world_id = b3_nullWorldId;
	b3BodyId anchor_body_id = b3_nullBodyId;

	Box3DArea3D *default_area = nullptr;
	Box3DPhysicsDirectSpaceState3D *direct_state = nullptr;

	float last_step = 0.0f;
	bool stepping = false;

	void _update_contacts();
	void _update_contacts_batch(uint32_t p_batch, void *p_userdata);

	void _update_state_now();

#ifdef DEBUG_ENABLED
	PackedVector3Array debug_contacts;
	int debug_contact_count = 0;

	void _update_debug_contacts(const b3BodyEvents &p_events);
#endif

public:
	Box3DSpace3D();
	~Box3DSpace3D();

	RID get_rid() const { return rid; }
	void set_rid(const RID &p_rid) { rid = p_rid; }

	b3WorldId get_world_id() const { return world_id; }

	// A static body at the origin, for joints that attach to the world.
	b3BodyId get_anchor_body_id();

	bool is_stepping() const { return stepping; }
	float get_last_step() const { return last_step; }

	double get_param(PS3DE::SpaceParameter p_param) const;
	void set_param(PS3DE::SpaceParameter p_param, double p_value);

	Box3DPhysicsDirectSpaceState3D *get_direct_state();

	Box3DArea3D *get_default_area() const { return default_area; }
	void set_default_area(Box3DArea3D *p_area) { default_area = p_area; }
	void default_area_changed();

	void add_dirty_object(SelfList<Box3DCollisionObject3D> *p_element) { dirty_objects.add(p_element); }
	void add_body(SelfList<Box3DBody3D> *p_element) {
		bodies.add(p_element);
		body_list_changed = true;
	}
	void add_pre_step_body(SelfList<Box3DBody3D> *p_element) { pre_step_bodies.add(p_element); }
	void add_call_queries_body(SelfList<Box3DBody3D> *p_element) { call_queries_bodies.add_last(p_element); }
	void add_changed_body(SelfList<Box3DBody3D> *p_element) { changed_bodies.add(p_element); }
	void body_mode_changed() { body_list_changed = true; }
	void add_dirty_joint(SelfList<Box3DJoint3D> *p_element) { dirty_joints.add_last(p_element); }
	void body_removed(Box3DBody3D *p_body);
	void skip_step(Box3DBody3D *p_body);

	void add_area(Box3DArea3D *p_area);
	void remove_area(Box3DArea3D *p_area);

	// Builds the shapes that changed since the last time.
	void commit_shapes();

	// Finds the shapes whose layer is part of the mask. The bounds of the shapes are slightly enlarged.
	void query_aabb(const b3AABB &p_aabb, uint32_t p_collision_mask, LocalVector<Box3DShapeInstance *> &r_instances) const;

	static b3QueryFilter make_query_filter(uint32_t p_collision_mask);

	void step(float p_step);
	void call_queries();

	void save_state(int p_slot);
	// False, with nothing changed, if there's no such state or not the same bodies, shapes and joints.
	bool restore_state(int p_slot);
	bool do_states_match(int p_slot_a, int p_slot_b) const;

#ifdef DEBUG_ENABLED
	void set_max_debug_contacts(int p_count);
	const PackedVector3Array &get_debug_contacts() const { return debug_contacts; }
	int get_debug_contact_count() const { return debug_contact_count; }
#endif
};
