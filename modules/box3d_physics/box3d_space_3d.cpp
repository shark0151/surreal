/**************************************************************************/
/*  box3d_space_3d.cpp                                                    */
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

#include "box3d_space_3d.h"

#include "box3d_area_3d.h"
#include "box3d_body_3d.h"
#include "box3d_joint_3d.h"
#include "box3d_physics_direct_space_state_3d.h"
#include "box3d_project_settings.h"
#include "box3d_skipped_step.h"
#include "box3d_world_states.h"

#include "core/object/worker_thread_pool.h"

constexpr double SPACE_DEFAULT_CONTACT_RECYCLE_RADIUS = 0.01;
constexpr double SPACE_DEFAULT_CONTACT_MAX_SEPARATION = 0.05;
constexpr double SPACE_DEFAULT_CONTACT_MAX_ALLOWED_PENETRATION = 0.01;
constexpr double SPACE_DEFAULT_CONTACT_DEFAULT_BIAS = 0.8;
constexpr double SPACE_DEFAULT_SLEEP_THRESHOLD_LINEAR = 0.1;
constexpr double SPACE_DEFAULT_SLEEP_THRESHOLD_ANGULAR = 8.0 * Math::PI / 180;
constexpr double SPACE_DEFAULT_TIME_TO_SLEEP = 0.5;
constexpr double SPACE_DEFAULT_SOLVER_ITERATIONS = 8;

constexpr uint32_t CONTACT_BATCH_SIZE = 64;

static float mix_friction(float p_friction_a, uint64_t p_material_a, float p_friction_b, uint64_t p_material_b) {
	const float friction_a = (p_material_a & Box3DSpace3D::MATERIAL_ROUGH) != 0 ? -p_friction_a : p_friction_a;
	const float friction_b = (p_material_b & Box3DSpace3D::MATERIAL_ROUGH) != 0 ? -p_friction_b : p_friction_b;
	return Math::abs(MIN(friction_a, friction_b));
}

static float mix_restitution(float p_restitution_a, uint64_t p_material_a, float p_restitution_b, uint64_t p_material_b) {
	const float restitution_a = (p_material_a & Box3DSpace3D::MATERIAL_ABSORBENT) != 0 ? -p_restitution_a : p_restitution_a;
	const float restitution_b = (p_material_b & Box3DSpace3D::MATERIAL_ABSORBENT) != 0 ? -p_restitution_b : p_restitution_b;
	return CLAMP(restitution_a + restitution_b, 0.0f, 1.0f);
}

static bool filter_pair(b3ShapeId p_shape_a, b3ShapeId p_shape_b, void *p_context) {
	const Box3DBody3D *body_a = Box3DShapeInstance::from_id(p_shape_a)->object->as_body();
	const Box3DBody3D *body_b = Box3DShapeInstance::from_id(p_shape_b)->object->as_body();
	return body_a != nullptr && body_b != nullptr && body_a->can_interact_with(*body_b);
}

static void *enqueue_task(b3TaskCallback *p_task, void *p_task_context, void *p_user_context, b3TaskType p_type) {
	const WorkerThreadPool::TaskID id = WorkerThreadPool::get_singleton()->add_native_task(p_task, p_task_context, true, SNAME("Box3D"));
	// Box3D takes null for a task that has already been run.
	return reinterpret_cast<void *>((intptr_t)id + 1);
}

static void finish_task(void *p_user_task, void *p_user_context) {
	WorkerThreadPool::get_singleton()->wait_for_task_completion(reinterpret_cast<intptr_t>(p_user_task) - 1);
}

static int get_worker_count() {
#ifdef THREADS_ENABLED
	if (Box3DProjectSettings::worker_threads > 0) {
		return MIN(Box3DProjectSettings::worker_threads, B3_MAX_WORKERS);
	}
	return CLAMP(WorkerThreadPool::get_singleton()->get_thread_count() / 2, 1, 8);
#else
	return 1;
#endif
}

Box3DSpace3D::Box3DSpace3D() {
	b3WorldDef def = b3DefaultWorldDef();
	def.gravity = b3Vec3_zero;
	def.restitutionThreshold = Box3DProjectSettings::bounce_velocity_threshold;
	def.contactHertz = Box3DProjectSettings::contact_hertz;
	def.contactDampingRatio = Box3DProjectSettings::contact_damping_ratio;
	def.contactSpeed = Box3DProjectSettings::contact_push_speed;
	def.maximumLinearSpeed = Box3DProjectSettings::max_linear_velocity;
	def.enableSleep = Box3DProjectSettings::sleep_allowed;
	def.frictionCallback = mix_friction;
	def.restitutionCallback = mix_restitution;
	def.workerCount = get_worker_count();
	def.enqueueTask = enqueue_task;
	def.finishTask = finish_task;
	world_id = b3CreateWorld(&def);
	ERR_FAIL_COND_MSG(B3_IS_NULL(world_id), "Failed to create a Box3D world. There may be too many physics spaces.");

	b3World_SetCustomFilterCallback(world_id, filter_pair, nullptr);
}

Box3DSpace3D::~Box3DSpace3D() {
	for (SavedState *state : saved_states) {
		memdelete(state);
	}
	if (state_now != nullptr) {
		memdelete(state_now);
	}
	box3d_destroy_world_states(world_states);
	if (direct_state != nullptr) {
		memdelete(direct_state);
	}
	if (B3_IS_NON_NULL(world_id)) {
		b3DestroyWorld(world_id);
	}
}

b3BodyId Box3DSpace3D::get_anchor_body_id() {
	if (B3_IS_NULL(anchor_body_id)) {
		const b3BodyDef def = b3DefaultBodyDef();
		anchor_body_id = b3CreateBody(world_id, &def);
	}
	return anchor_body_id;
}

double Box3DSpace3D::get_param(PS3DE::SpaceParameter p_param) const {
	switch (p_param) {
		case PS3DE::SPACE_PARAM_CONTACT_RECYCLE_RADIUS: {
			return SPACE_DEFAULT_CONTACT_RECYCLE_RADIUS;
		}
		case PS3DE::SPACE_PARAM_CONTACT_MAX_SEPARATION: {
			return SPACE_DEFAULT_CONTACT_MAX_SEPARATION;
		}
		case PS3DE::SPACE_PARAM_CONTACT_MAX_ALLOWED_PENETRATION: {
			return SPACE_DEFAULT_CONTACT_MAX_ALLOWED_PENETRATION;
		}
		case PS3DE::SPACE_PARAM_CONTACT_DEFAULT_BIAS: {
			return SPACE_DEFAULT_CONTACT_DEFAULT_BIAS;
		}
		case PS3DE::SPACE_PARAM_BODY_LINEAR_VELOCITY_SLEEP_THRESHOLD: {
			return SPACE_DEFAULT_SLEEP_THRESHOLD_LINEAR;
		}
		case PS3DE::SPACE_PARAM_BODY_ANGULAR_VELOCITY_SLEEP_THRESHOLD: {
			return SPACE_DEFAULT_SLEEP_THRESHOLD_ANGULAR;
		}
		case PS3DE::SPACE_PARAM_BODY_TIME_TO_SLEEP: {
			return SPACE_DEFAULT_TIME_TO_SLEEP;
		}
		case PS3DE::SPACE_PARAM_SOLVER_ITERATIONS: {
			return SPACE_DEFAULT_SOLVER_ITERATIONS;
		}
		default: {
			ERR_FAIL_V_MSG(0.0, vformat("Unhandled space parameter: '%d'. This should not happen. Please report this.", p_param));
		}
	}
}

void Box3DSpace3D::set_param(PS3DE::SpaceParameter p_param, double p_value) {
	WARN_PRINT("Space-specific solver parameters are not supported when using Box3D. Any such value will be ignored. Use the project settings instead.");
}

Box3DPhysicsDirectSpaceState3D *Box3DSpace3D::get_direct_state() {
	if (direct_state == nullptr) {
		direct_state = memnew(Box3DPhysicsDirectSpaceState3D(this));
	}
	return direct_state;
}

void Box3DSpace3D::default_area_changed() {
	b3World_SetGravity(world_id, default_area->is_point_gravity() ? b3Vec3_zero : to_box3d(default_area->compute_gravity(Vector3())));
	for (SelfList<Box3DBody3D> *E = bodies.first(); E != nullptr; E = E->next()) {
		E->self()->default_area_changed();
	}
}

void Box3DSpace3D::body_removed(Box3DBody3D *p_body) {
	for (Box3DArea3D *area : areas) {
		area->object_removed(p_body);
	}
	skipping_bodies.erase(p_body);
	body_list_changed = true;
}

void Box3DSpace3D::skip_step(Box3DBody3D *p_body) {
	if (!skipping_bodies.has(p_body)) {
		skipping_bodies.push_back(p_body);
	}
}

void Box3DSpace3D::add_area(Box3DArea3D *p_area) {
	areas.push_back(p_area);
	if (p_area == default_area) {
		default_area_changed();
	}
}

void Box3DSpace3D::remove_area(Box3DArea3D *p_area) {
	areas.erase(p_area);
	for (Box3DArea3D *area : areas) {
		area->object_removed(p_area);
	}
}

void Box3DSpace3D::commit_shapes() {
	while (dirty_objects.first() != nullptr) {
		dirty_objects.first()->self()->commit_shapes();
	}
}

b3QueryFilter Box3DSpace3D::make_query_filter(uint32_t p_collision_mask) {
	// Matches the layer in the lower half of the shape's category, and again in the upper half of its mask.
	b3QueryFilter filter = b3DefaultQueryFilter();
	filter.categoryBits = (uint64_t)p_collision_mask << 32;
	filter.maskBits = p_collision_mask;
	return filter;
}

void Box3DSpace3D::query_aabb(const b3AABB &p_aabb, uint32_t p_collision_mask, LocalVector<Box3DShapeInstance *> &r_instances) const {
	if (p_collision_mask == 0) {
		return;
	}

	const auto collect = [](b3ShapeId p_shape_id, void *p_context) -> bool {
		static_cast<LocalVector<Box3DShapeInstance *> *>(p_context)->push_back(Box3DShapeInstance::from_id(p_shape_id));
		return true;
	};
	b3World_OverlapAABB(world_id, p_aabb, make_query_filter(p_collision_mask), collect, &r_instances);
}

void Box3DSpace3D::_update_contacts_batch(uint32_t p_batch, void *p_userdata) {
	LocalVector<b3ContactData> buffer;
	const uint32_t end = MIN((p_batch + 1) * CONTACT_BATCH_SIZE, contact_bodies.size());
	for (uint32_t i = p_batch * CONTACT_BATCH_SIZE; i < end; i++) {
		contact_bodies[i]->update_contacts(buffer);
	}
}

void Box3DSpace3D::_update_contacts() {
	const int batch_count = Math::division_round_up(contact_bodies.size(), CONTACT_BATCH_SIZE);
	const int task_count = MIN(batch_count, get_worker_count());
	if (task_count > 1) {
		const WorkerThreadPool::GroupID group = WorkerThreadPool::get_singleton()->add_template_group_task(this, &Box3DSpace3D::_update_contacts_batch, (void *)nullptr, batch_count, task_count, true, SNAME("Box3DContacts"));
		WorkerThreadPool::get_singleton()->wait_for_group_task_completion(group);
	} else {
		for (int i = 0; i < batch_count; i++) {
			_update_contacts_batch(i, nullptr);
		}
	}
	contact_bodies.clear();
}

void Box3DSpace3D::step(float p_step) {
	stepping = true;
	last_step = p_step;

	commit_shapes();

	while (dirty_joints.first() != nullptr) {
		dirty_joints.first()->self()->commit();
	}

	for (SelfList<Box3DBody3D> *E = pre_step_bodies.first(); E != nullptr;) {
		// Bodies may remove themselves.
		SelfList<Box3DBody3D> *next = E->next();
		if (!skipping_bodies.has(E->self())) {
			E->self()->pre_step(p_step);
		}
		E = next;
	}

	Box3DSkippedStep *skipped = nullptr;
	if (!skipping_bodies.is_empty()) {
		LocalVector<b3BodyId> ids;
		for (const Box3DBody3D *body : skipping_bodies) {
			ids.push_back(body->get_body_id());
		}
		skipped = box3d_begin_skipped_step(world_id, ids.ptr(), ids.size());
	}

	b3World_Step(world_id, p_step, Box3DProjectSettings::substeps);

	box3d_end_skipped_step(skipped);

	const b3BodyEvents events = b3World_GetBodyEvents(world_id);
	for (int i = 0; i < events.moveCount; i++) {
		const b3BodyMoveEvent &event = events.moveEvents[i];
		Box3DBody3D *body = static_cast<Box3DCollisionObject3D *>(event.userData)->as_body();
		body->post_step(event);
		// One that sat this step out still reports the contacts of the step before.
		if (body->reports_contacts() && !skipping_bodies.has(body)) {
			contact_bodies.push_back(body);
			body->step_state_changed();
		}
	}
	skipping_bodies.clear();
	_update_contacts();

#ifdef DEBUG_ENABLED
	_update_debug_contacts(events);
#endif

	for (Box3DArea3D *area : areas) {
		area->update_overlaps();
	}

	stepping = false;
}

void Box3DSpace3D::call_queries() {
	while (call_queries_bodies.first() != nullptr) {
		SelfList<Box3DBody3D> *element = call_queries_bodies.first();
		element->remove_from_list();
		element->self()->call_queries();
	}

	// Areas may be removed by the callbacks.
	const LocalVector<Box3DArea3D *> called_areas(areas);
	for (Box3DArea3D *area : called_areas) {
		if (areas.has(area)) {
			area->call_queries();
		}
	}
}

struct Box3DSpace3D::SavedState {
	// Shared by all the saves it's the same in.
	struct BodyState {
		Box3DBody3D::StepState state;
		int references = 0;
	};

	// All but static ones.
	LocalVector<Box3DBody3D *> bodies;
	LocalVector<BodyState *> body_states;
	LocalVector<Box3DBody3D *> skipping_bodies;
	// Those with the same version have the same bodies, in the same modes.
	uint64_t bodies_version = 0;

	void set_body_state(uint32_t p_index, BodyState *p_state) {
		BodyState *&place = body_states[p_index];
		if (place == p_state) {
			return;
		}
		if (p_state != nullptr) {
			p_state->references++;
		}
		if (place != nullptr && --place->references == 0) {
			memdelete(place);
		}
		place = p_state;
	}

	void set_bodies(const LocalVector<Box3DBody3D *> &p_bodies, uint64_t p_version) {
		for (uint32_t i = 0; i < body_states.size(); i++) {
			set_body_state(i, nullptr);
		}
		bodies = p_bodies;
		bodies_version = p_version;
		body_states.clear();
		body_states.resize_initialized(bodies.size());
	}

	bool has_same_bodies(const SavedState &p_other) const {
		if (bodies_version == p_other.bodies_version) {
			return true;
		}
		if (bodies.size() != p_other.bodies.size()) {
			return false;
		}
		for (uint32_t i = 0; i < bodies.size(); i++) {
			if (bodies[i] != p_other.bodies[i] || body_states[i]->state.mode != p_other.body_states[i]->state.mode) {
				return false;
			}
		}
		return true;
	}

	~SavedState() { set_bodies(LocalVector<Box3DBody3D *>(), 0); }
};

// Brings it up to date with what changed since the last save.
void Box3DSpace3D::_update_state_now() {
	commit_shapes();
	while (dirty_joints.first() != nullptr) {
		dirty_joints.first()->self()->commit();
	}

	if (state_now == nullptr) {
		state_now = memnew(SavedState);
	}
	if (body_list_changed) {
		body_list_changed = false;
		LocalVector<Box3DBody3D *> state_bodies;
		for (SelfList<Box3DBody3D> *E = bodies.first(); E != nullptr; E = E->next()) {
			if (!E->self()->is_static()) {
				E->self()->set_state_index(state_bodies.size());
				E->self()->step_state_changed();
				state_bodies.push_back(E->self());
			}
		}
		state_now->set_bodies(state_bodies, state_now->bodies_version + 1);
	}
	while (changed_bodies.first() != nullptr) {
		Box3DBody3D *body = changed_bodies.first()->self();
		changed_bodies.first()->remove_from_list();
		if (!body->is_static()) {
			SavedState::BodyState *body_state = memnew(SavedState::BodyState);
			body->save_step_state(body_state->state);
			state_now->set_body_state(body->get_state_index(), body_state);
		}
	}
	state_now->skipping_bodies = skipping_bodies;
}

void Box3DSpace3D::save_state(int p_slot) {
	_update_state_now();
	if (world_states == nullptr) {
		world_states = box3d_create_world_states(world_id);
	}
	box3d_save_world_state(world_states, p_slot);

	while ((int)saved_states.size() <= p_slot) {
		saved_states.push_back(memnew(SavedState));
	}
	SavedState &state = *saved_states[p_slot];
	if (state.bodies_version != state_now->bodies_version) {
		state.set_bodies(state_now->bodies, state_now->bodies_version);
	}
	for (uint32_t i = 0; i < state.bodies.size(); i++) {
		state.set_body_state(i, state_now->body_states[i]);
	}
	state.skipping_bodies = skipping_bodies;
}

bool Box3DSpace3D::restore_state(int p_slot) {
	if (p_slot >= (int)saved_states.size()) {
		return false;
	}
	_update_state_now();

	const SavedState &state = *saved_states[p_slot];
	if (!state.has_same_bodies(*state_now)) {
		return false;
	}

	LocalVector<bool> changed;
	changed.resize_initialized(state.bodies.size());
	const auto body_changed = [](void *p_user_data, void *p_context) {
		// The anchor has no object, and areas aren't bodies.
		const Box3DBody3D *body = p_user_data != nullptr ? static_cast<Box3DCollisionObject3D *>(p_user_data)->as_body() : nullptr;
		if (body != nullptr && !body->is_static()) {
			(*static_cast<LocalVector<bool> *>(p_context))[body->get_state_index()] = true;
		}
	};
	if (!box3d_restore_world_state(world_states, p_slot, body_changed, &changed)) {
		return false;
	}

	for (uint32_t i = 0; i < state.bodies.size(); i++) {
		if (state_now->body_states[i] != state.body_states[i]) {
			state.bodies[i]->restore_step_state(state.body_states[i]->state);
			state_now->set_body_state(i, state.body_states[i]);
			changed[i] = true;
		}
	}
	skipping_bodies = state.skipping_bodies;
	for (uint32_t i = 0; i < state.bodies.size(); i++) {
		if (changed[i]) {
			state.bodies[i]->sync_state();
		}
	}
	return true;
}

bool Box3DSpace3D::do_states_match(int p_slot_a, int p_slot_b) const {
	if (MAX(p_slot_a, p_slot_b) >= (int)saved_states.size() || !box3d_do_world_states_match(world_states, p_slot_a, p_slot_b)) {
		return false;
	}
	const SavedState &a = *saved_states[p_slot_a];
	const SavedState &b = *saved_states[p_slot_b];
	if (!a.has_same_bodies(b) || a.skipping_bodies.size() != b.skipping_bodies.size()) {
		return false;
	}
	for (uint32_t i = 0; i < a.bodies.size(); i++) {
		if (a.body_states[i] != b.body_states[i] && !a.body_states[i]->state.matches(b.body_states[i]->state)) {
			return false;
		}
	}
	for (Box3DBody3D *body : a.skipping_bodies) {
		if (!b.skipping_bodies.has(body)) {
			return false;
		}
	}
	return true;
}

#ifdef DEBUG_ENABLED

void Box3DSpace3D::_update_debug_contacts(const b3BodyEvents &p_events) {
	debug_contact_count = 0;

	Vector3 *contacts_ptr = debug_contacts.ptrw();
	for (int i = 0; i < p_events.moveCount && debug_contact_count < debug_contacts.size(); i++) {
		const b3BodyId body_id = p_events.moveEvents[i].bodyId;
		contact_buffer.resize(b3Body_GetContactCapacity(body_id));
		const int count = b3Body_GetContactData(body_id, contact_buffer.ptr(), contact_buffer.size());
		for (int j = 0; j < count; j++) {
			const Vector3 center = to_godot(b3Body_GetWorldCenter(b3Shape_GetBody(contact_buffer[j].shapeIdA)));
			for (int k = 0; k < contact_buffer[j].manifoldCount; k++) {
				const b3Manifold &manifold = contact_buffer[j].manifolds[k];
				for (int l = 0; l < manifold.pointCount && debug_contact_count < debug_contacts.size(); l++) {
					contacts_ptr[debug_contact_count++] = center + to_godot(manifold.points[l].anchorA);
				}
			}
		}
	}
}

void Box3DSpace3D::set_max_debug_contacts(int p_count) {
	debug_contacts.resize(p_count);
	debug_contact_count = MIN(debug_contact_count, p_count);
}

#endif
