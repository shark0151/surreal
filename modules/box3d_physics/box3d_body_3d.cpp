/**************************************************************************/
/*  box3d_body_3d.cpp                                                     */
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

#include "box3d_body_3d.h"

#include "box3d_area_3d.h"
#include "box3d_joint_3d.h"
#include "box3d_physics_direct_body_state_3d.h"
#include "box3d_project_settings.h"
#include "box3d_space_3d.h"

#include "servers/physics_3d/physics_server_3d_constants.h"

#define ERR_FAIL_NOT_IN_SPACE(m_action) \
	ERR_FAIL_COND_MSG(!in_space(), vformat("Failed to %s '%s'. Doing so without a physics space is not supported when using Box3D. If this relates to a node, try adding the node to a scene tree first.", m_action, to_string()))

constexpr uint32_t LINEAR_AXES = PS3DE::BODY_AXIS_LINEAR_X | PS3DE::BODY_AXIS_LINEAR_Y | PS3DE::BODY_AXIS_LINEAR_Z;

static Vector3 get_basis_diagonal(const Basis &p_basis) {
	return Vector3(p_basis.rows[0][0], p_basis.rows[1][1], p_basis.rows[2][2]);
}

// The inertia of a point mass.
static Basis get_offset_inertia(real_t p_mass, const Vector3 &p_offset) {
	const real_t length_sq = p_offset.length_squared();
	Basis inertia;
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) {
			inertia.rows[i][j] = p_mass * ((i == j ? length_sq : (real_t)0.0) - p_offset[i] * p_offset[j]);
		}
	}
	return inertia;
}

Box3DBody3D::Box3DBody3D() :
		Box3DCollisionObject3D(OBJECT_TYPE_BODY),
		space_element(this),
		pre_step_element(this),
		call_queries_element(this),
		changed_element(this) {
}

Box3DBody3D::~Box3DBody3D() {
	for (Box3DJoint3D *joint : joints) {
		joint->body_freed(this);
	}
	if (direct_state != nullptr) {
		memdelete(direct_state);
	}
}

b3BodyType Box3DBody3D::_get_body_type() const {
	switch (mode) {
		case PS3DE::BODY_MODE_STATIC: {
			return b3_staticBody;
		}
		case PS3DE::BODY_MODE_KINEMATIC: {
			return b3_kinematicBody;
		}
		default: {
			return b3_dynamicBody;
		}
	}
}

b3BodyDef Box3DBody3D::_make_body_def() const {
	b3BodyDef def = b3DefaultBodyDef();
	def.type = _get_body_type();
	if (is_rigid()) {
		def.linearVelocity = to_box3d(detached_linear_velocity);
		def.angularVelocity = to_box3d(detached_angular_velocity);
	}
	def.sleepThreshold = Box3DProjectSettings::sleep_velocity_threshold;
	def.enableSleep = sleep_allowed;
	def.isAwake = !sleep_initially;
	def.isBullet = ccd_enabled;
	return def;
}

b3SurfaceMaterial Box3DBody3D::_make_material() const {
	// Box3D wants positive values, so the sign is passed to the space's mixing callbacks through the id.
	b3SurfaceMaterial material = b3DefaultSurfaceMaterial();
	material.friction = Math::abs(friction);
	material.restitution = Math::abs(bounce);
	material.userMaterialId = (friction < 0.0f ? Box3DSpace3D::MATERIAL_ROUGH : 0) | (bounce < 0.0f ? Box3DSpace3D::MATERIAL_ABSORBENT : 0);
	if (linear_surface_velocity != Vector3()) {
		material.tangentVelocity = to_box3d(get_transform_unscaled().basis.xform_inv(linear_surface_velocity));
	}
	return material;
}

b3ShapeDef Box3DBody3D::_make_shape_def() const {
	b3ShapeDef def = b3DefaultShapeDef();
	def.baseMaterial = _make_material();
	def.filter = _make_filter();
	def.enableCustomFiltering = true;
	def.updateBodyMass = false;
	return def;
}

void Box3DBody3D::_shapes_committed() {
	_update_mass_properties();
	_update_linear_lock();
	wake_up();
}

void Box3DBody3D::_space_changing() {
	detached_linear_velocity = get_linear_velocity();
	detached_angular_velocity = get_angular_velocity();
	sleep_initially = is_sleeping();
	has_kinematic_target = false;

	for (Box3DJoint3D *joint : joints) {
		joint->destroy();
	}
	if (B3_IS_NON_NULL(linear_lock_id)) {
		b3DestroyJoint(linear_lock_id, false);
		linear_lock_id = b3_nullJointId;
	}

	// The areas keep track of which bodies are inside of them.
	space->body_removed(this);
	areas.clear();

	space_element.remove_from_list();
	if (pre_step_element.in_list()) {
		pre_step_element.remove_from_list();
	}
	if (call_queries_element.in_list()) {
		call_queries_element.remove_from_list();
	}
	if (changed_element.in_list()) {
		changed_element.remove_from_list();
	}
	contact_count = 0;
}

void Box3DBody3D::_space_changed() {
	space->add_body(&space_element);
	_update_mass_properties();
	areas_changed();
	_update_joints();
}

Vector3 Box3DBody3D::_get_free_rotation_axes() const {
	if (mode == PS3DE::BODY_MODE_RIGID_LINEAR) {
		return Vector3();
	}
	return Vector3(
			is_axis_locked(PS3DE::BODY_AXIS_ANGULAR_X) ? 0 : 1,
			is_axis_locked(PS3DE::BODY_AXIS_ANGULAR_Y) ? 0 : 1,
			is_axis_locked(PS3DE::BODY_AXIS_ANGULAR_Z) ? 0 : 1);
}

bool Box3DBody3D::_has_partial_angular_lock() const {
	const Vector3 free_axes = _get_free_rotation_axes();
	return is_rigid() && free_axes != Vector3() && free_axes != Vector3(1, 1, 1);
}

void Box3DBody3D::_lock_inertia(Basis &r_inertia) const {
	// Box3D can't lock single axes, but a body with an enormous inertia around them behaves the same.
	const Basis rotation = get_transform_unscaled().basis;
	const Vector3 free_axes = _get_free_rotation_axes();

	Basis inverse_inertia = rotation * r_inertia.inverse() * rotation.transposed();
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) {
			inverse_inertia.rows[i][j] *= free_axes[i] * free_axes[j];
		}
	}

	// The inertia is stored relative to the body, where a tilted body would lose the small numbers to rounding.
	bool aligned = true;
	for (int i = 0; i < 3; i++) {
		if (free_axes[i] == 0.0) {
			continue;
		}
		const Vector3 local_axis = rotation.rows[i].abs();
		aligned = aligned && local_axis[local_axis.max_axis_index()] > 0.99999;
	}

	const Vector3 diagonal = get_basis_diagonal(inverse_inertia);
	const real_t locked = diagonal[diagonal.max_axis_index()] * (aligned ? 0.0000001 : 0.0001);
	for (int i = 0; i < 3; i++) {
		if (free_axes[i] == 0.0) {
			inverse_inertia.rows[i][i] = locked;
		}
	}

	r_inertia = rotation.transposed() * inverse_inertia.inverse() * rotation;
}

void Box3DBody3D::_undo_locked_rotation() {
	// Even an enormous inertia yields a little. Left in, that adds up: gravity slowly tips over a body locked upright.
	const Quaternion after = to_godot(b3Body_GetRotation(body_id));
	const Quaternion turn = after * rotation_before_step.inverse();
	const Vector3 free_axes = _get_free_rotation_axes();
	const bool one_free_axis = free_axes.x + free_axes.y + free_axes.z == 1;
	const Vector3 axis = one_free_axis ? free_axes : Vector3(1, 1, 1) - free_axes;

	// The part of the turn around that axis.
	Quaternion twist(turn.x * axis.x, turn.y * axis.y, turn.z * axis.z, turn.w);
	if (twist.length_squared() < CMP_EPSILON2) {
		return;
	}
	twist.normalize();

	const Quaternion rotation = ((one_free_axis ? twist : turn * twist.inverse()) * rotation_before_step).normalized();
	if (rotation == after) {
		return;
	}
	const Vector3 center = to_godot(b3Body_GetWorldCenter(body_id));
	const Vector3 local_center = to_godot(b3Body_GetLocalCenter(body_id));
	b3Body_SetTransform(body_id, to_box3d_pos(center - rotation.xform(local_center)), to_box3d(rotation));
}

bool Box3DBody3D::_needs_pre_step() const {
	if (!in_space()) {
		return false;
	}
	if (is_kinematic()) {
		return has_kinematic_target;
	}
	if (!is_rigid()) {
		return false;
	}
	return _has_partial_angular_lock() || (!custom_integrator && (!uses_world_gravity || constant_force != Vector3() || constant_torque != Vector3()));
}

void Box3DBody3D::_update_pre_step() {
	const bool needed = _needs_pre_step();
	if (needed == pre_step_element.in_list()) {
		return;
	}
	if (needed) {
		space->add_pre_step_body(&pre_step_element);
	} else {
		pre_step_element.remove_from_list();
	}
}

void Box3DBody3D::_update_mass_properties() {
	if (!in_space()) {
		return;
	}

	if (!is_rigid()) {
		b3Body_ApplyMassFromShapes(body_id);
		return;
	}

	real_t shapes_mass = 0.0;
	Vector3 center_of_mass;
	for (const Box3DShapeInstance *instance : shapes) {
		const b3MassData data = instance->geometry.get_mass_data();
		shapes_mass += data.mass;
		center_of_mass += to_godot(data.center) * data.mass;
	}

	Basis total_inertia;
	if (shapes_mass > 0.0) {
		center_of_mass /= shapes_mass;
		total_inertia = Basis::from_scale(Vector3());
		for (const Box3DShapeInstance *instance : shapes) {
			const b3MassData data = instance->geometry.get_mass_data();
			if (data.mass > 0.0f) {
				total_inertia += to_godot(data.inertia) + get_offset_inertia(data.mass, to_godot(data.center) - center_of_mass);
			}
		}
	} else {
		shapes_mass = 1.0;
	}

	if (custom_center_of_mass) {
		total_inertia += get_offset_inertia(shapes_mass, center_of_mass_custom - center_of_mass);
		center_of_mass = center_of_mass_custom;
	}

	const real_t total_mass = mass > 0.0f ? (real_t)mass : shapes_mass;
	total_inertia *= total_mass / shapes_mass;

	for (int i = 0; i < 3; i++) {
		if (inertia[i] > 0.0) {
			for (int j = 0; j < 3; j++) {
				total_inertia.rows[i][j] = 0.0;
				total_inertia.rows[j][i] = 0.0;
			}
			total_inertia.rows[i][i] = inertia[i];
		}
	}

	if (_has_partial_angular_lock()) {
		_lock_inertia(total_inertia);
	}

	b3Body_SetFixedRotation(body_id, _get_free_rotation_axes() == Vector3());

	b3MassData data;
	data.mass = total_mass;
	data.center = to_box3d(center_of_mass);
	data.inertia = to_box3d_matrix(total_inertia);

	// Box3D keeps the velocity of the origin, but the velocity we expose is that of the center of mass.
	const b3Vec3 linear_velocity = b3Body_GetLinearVelocity(body_id);
	b3Body_SetMassData(body_id, data);
	b3Body_SetLinearVelocity(body_id, linear_velocity);
}

void Box3DBody3D::_update_environment() {
	if (!in_space()) {
		return;
	}

	total_gravity = Vector3();
	total_linear_damp = 0.0f;
	total_angular_damp = 0.0f;
	uses_world_gravity = true;

	const Vector3 position = get_position();

	bool gravity_done = false;
	bool linear_damp_done = linear_damp_mode == PS3DE::BODY_DAMP_MODE_REPLACE;
	bool angular_damp_done = angular_damp_mode == PS3DE::BODY_DAMP_MODE_REPLACE;

	for (const Box3DArea3D *area : areas) {
		if (!gravity_done) {
			uses_world_gravity = uses_world_gravity && area->get_gravity_mode() == PS3DE::AREA_SPACE_OVERRIDE_DISABLED;
			gravity_done = Box3DArea3D::apply_override(total_gravity, area->get_gravity_mode(), area->compute_gravity(position));
		}
		if (!linear_damp_done) {
			linear_damp_done = Box3DArea3D::apply_override(total_linear_damp, area->get_linear_damp_mode(), area->get_linear_damp());
		}
		if (!angular_damp_done) {
			angular_damp_done = Box3DArea3D::apply_override(total_angular_damp, area->get_angular_damp_mode(), area->get_angular_damp());
		}
	}

	const Box3DArea3D *default_area = space->get_default_area();
	uses_world_gravity = uses_world_gravity && !default_area->is_point_gravity();

	if (!gravity_done) {
		total_gravity += default_area->compute_gravity(position);
	}
	if (!linear_damp_done) {
		total_linear_damp += default_area->get_linear_damp();
	}
	if (!angular_damp_done) {
		total_angular_damp += default_area->get_angular_damp();
	}

	total_gravity *= gravity_scale;
	step_state_changed();
	total_linear_damp = linear_damp_mode == PS3DE::BODY_DAMP_MODE_REPLACE ? linear_damp : total_linear_damp + linear_damp;
	total_angular_damp = angular_damp_mode == PS3DE::BODY_DAMP_MODE_REPLACE ? angular_damp : total_angular_damp + angular_damp;

	b3Body_SetGravityScale(body_id, uses_world_gravity && !custom_integrator ? gravity_scale : 0.0f);
	b3Body_SetLinearDamping(body_id, custom_integrator ? 0.0f : MAX(total_linear_damp, 0.0f));
	b3Body_SetAngularDamping(body_id, custom_integrator ? 0.0f : MAX(total_angular_damp, 0.0f));

	_update_pre_step();
}

void Box3DBody3D::_update_material() {
	const b3SurfaceMaterial material = _make_material();
	for (const Box3DShapeInstance *instance : shapes) {
		if (B3_IS_NON_NULL(instance->id)) {
			b3Shape_SetSurfaceMaterial(instance->id, material);
		}
	}
}

void Box3DBody3D::_update_linear_lock() {
	if (!in_space()) {
		return;
	}

	if (B3_IS_NON_NULL(linear_lock_id)) {
		b3DestroyJoint(linear_lock_id, false);
		linear_lock_id = b3_nullJointId;
	}

	if ((locked_axes & LINEAR_AXES) == 0 || !is_rigid()) {
		return;
	}

	b3MotionLockJointDef def = b3DefaultMotionLockJointDef();
	def.base.bodyIdA = space->get_anchor_body_id();
	def.base.bodyIdB = body_id;
	def.base.localFrameA.p = b3ToVec3(b3Body_GetWorldCenter(body_id));
	def.base.localFrameB.p = b3Body_GetLocalCenter(body_id);
	def.base.collideConnected = true;
	def.lockLinearX = is_axis_locked(PS3DE::BODY_AXIS_LINEAR_X);
	def.lockLinearY = is_axis_locked(PS3DE::BODY_AXIS_LINEAR_Y);
	def.lockLinearZ = is_axis_locked(PS3DE::BODY_AXIS_LINEAR_Z);
	linear_lock_id = b3CreateMotionLockJoint(space->get_world_id(), &def);
}

void Box3DBody3D::_update_joints() {
	for (Box3DJoint3D *joint : joints) {
		joint->rebuild();
	}
}

void Box3DBody3D::_update_sleep_allowed() {
	if (in_space()) {
		b3Body_EnableSleep(body_id, sleep_allowed);
	}
}

void Box3DBody3D::_refilter() {
	// Box3D only tests its filters again when they change.
	const b3Filter filter = _make_filter();
	b3Filter other_filter = filter;
	other_filter.groupIndex = -1;
	for (const Box3DShapeInstance *instance : shapes) {
		if (B3_IS_NON_NULL(instance->id)) {
			b3Shape_SetFilter(instance->id, other_filter, true);
			b3Shape_SetFilter(instance->id, filter, true);
		}
	}
}

void Box3DBody3D::_add_contact(const b3ContactData &p_data) {
	const Box3DShapeInstance *instance_a = Box3DShapeInstance::from_id(p_data.shapeIdA);
	const Box3DShapeInstance *instance_b = Box3DShapeInstance::from_id(p_data.shapeIdB);

	const bool is_a = instance_a->object == this;
	const Box3DShapeInstance *instance = is_a ? instance_a : instance_b;
	const Box3DShapeInstance *collider_instance = is_a ? instance_b : instance_a;
	const Box3DBody3D *collider = collider_instance->object->as_body();
	ERR_FAIL_NULL(collider);

	const Vector3 center = get_center_of_mass();
	const Vector3 collider_center = collider->get_center_of_mass();

	for (int i = 0; i < p_data.manifoldCount; i++) {
		const b3Manifold &manifold = p_data.manifolds[i];
		const Vector3 normal = to_godot(is_a ? b3Neg(manifold.normal) : manifold.normal);

		for (int j = 0; j < manifold.pointCount; j++) {
			const b3ManifoldPoint &point = manifold.points[j];
			if (point.separation > 0.0f && point.totalNormalImpulse <= 0.0f) {
				// Close, but not touching.
				continue;
			}

			const float depth = -point.separation;

			Contact *contact = nullptr;
			if (contact_count < (int)contacts.size()) {
				contact = &contacts[contact_count++];
			} else {
				contact = &contacts[0];
				for (Contact &other_contact : contacts) {
					if (other_contact.depth < contact->depth) {
						contact = &other_contact;
					}
				}
				if (contact->depth >= depth) {
					continue;
				}
			}

			contact->normal = normal;
			contact->position = center + to_godot(is_a ? point.anchorA : point.anchorB);
			contact->collider_position = collider_center + to_godot(is_a ? point.anchorB : point.anchorA);
			contact->velocity = get_velocity_at_position(contact->position);
			contact->collider_velocity = collider->get_velocity_at_position(contact->collider_position);
			contact->impulse = normal * point.totalNormalImpulse;
			contact->collider_id = collider->get_instance_id();
			contact->collider_rid = collider->get_rid();
			contact->depth = depth;
			contact->shape_index = instance->index;
			contact->collider_shape_index = collider_instance->index;
		}
	}
}

void Box3DBody3D::update_contacts(LocalVector<b3ContactData> &r_buffer) {
	contact_count = 0;

	const int capacity = b3Body_GetContactCapacity(body_id);
	if (capacity == 0) {
		return;
	}

	r_buffer.resize(capacity);
	const int count = b3Body_GetContactData(body_id, r_buffer.ptr(), capacity);
	for (int i = 0; i < count; i++) {
		_add_contact(r_buffer[i]);
	}
}

void Box3DBody3D::set_transform(Transform3D p_transform) {
	if (_set_scale_from(p_transform)) {
		_update_joints();
	}

	if (!in_space()) {
		detached_transform = p_transform;
		return;
	}

	if (is_kinematic()) {
		// The body moves there during the next step, so that it pushes what's in the way.
		kinematic_target = p_transform;
		has_kinematic_target = true;
		step_state_changed();
		_update_pre_step();
	} else {
		const b3WorldTransform transform = to_box3d_world(p_transform);
		b3Body_SetTransform(body_id, transform.p, transform.q);
		if (_has_partial_angular_lock()) {
			_update_mass_properties();
		}
		_update_linear_lock();
	}

	wake_up();
}

Variant Box3DBody3D::get_state(PS3DE::BodyState p_state) const {
	switch (p_state) {
		case PS3DE::BODY_STATE_TRANSFORM: {
			return get_transform_scaled();
		}
		case PS3DE::BODY_STATE_LINEAR_VELOCITY: {
			return get_linear_velocity();
		}
		case PS3DE::BODY_STATE_ANGULAR_VELOCITY: {
			return get_angular_velocity();
		}
		case PS3DE::BODY_STATE_SLEEPING: {
			return is_sleeping();
		}
		case PS3DE::BODY_STATE_CAN_SLEEP: {
			return is_sleep_allowed();
		}
		default: {
			ERR_FAIL_V_MSG(Variant(), vformat("Unhandled body state: '%d'. This should not happen. Please report this.", p_state));
		}
	}
}

void Box3DBody3D::set_state(PS3DE::BodyState p_state, const Variant &p_value) {
	switch (p_state) {
		case PS3DE::BODY_STATE_TRANSFORM: {
			set_transform(p_value);
		} break;
		case PS3DE::BODY_STATE_LINEAR_VELOCITY: {
			set_linear_velocity(p_value);
		} break;
		case PS3DE::BODY_STATE_ANGULAR_VELOCITY: {
			set_angular_velocity(p_value);
		} break;
		case PS3DE::BODY_STATE_SLEEPING: {
			set_is_sleeping(p_value);
		} break;
		case PS3DE::BODY_STATE_CAN_SLEEP: {
			set_is_sleep_allowed(p_value);
		} break;
		default: {
			ERR_FAIL_MSG(vformat("Unhandled body state: '%d'. This should not happen. Please report this.", p_state));
		} break;
	}
}

Variant Box3DBody3D::get_param(PS3DE::BodyParameter p_param) const {
	switch (p_param) {
		case PS3DE::BODY_PARAM_BOUNCE: {
			return get_bounce();
		}
		case PS3DE::BODY_PARAM_FRICTION: {
			return get_friction();
		}
		case PS3DE::BODY_PARAM_MASS: {
			return get_mass();
		}
		case PS3DE::BODY_PARAM_INERTIA: {
			return get_inertia();
		}
		case PS3DE::BODY_PARAM_CENTER_OF_MASS: {
			return get_center_of_mass_custom();
		}
		case PS3DE::BODY_PARAM_GRAVITY_SCALE: {
			return get_gravity_scale();
		}
		case PS3DE::BODY_PARAM_LINEAR_DAMP_MODE: {
			return get_linear_damp_mode();
		}
		case PS3DE::BODY_PARAM_ANGULAR_DAMP_MODE: {
			return get_angular_damp_mode();
		}
		case PS3DE::BODY_PARAM_LINEAR_DAMP: {
			return get_linear_damp();
		}
		case PS3DE::BODY_PARAM_ANGULAR_DAMP: {
			return get_angular_damp();
		}
		default: {
			ERR_FAIL_V_MSG(Variant(), vformat("Unhandled body parameter: '%d'. This should not happen. Please report this.", p_param));
		}
	}
}

void Box3DBody3D::set_param(PS3DE::BodyParameter p_param, const Variant &p_value) {
	switch (p_param) {
		case PS3DE::BODY_PARAM_BOUNCE: {
			set_bounce(p_value);
		} break;
		case PS3DE::BODY_PARAM_FRICTION: {
			set_friction(p_value);
		} break;
		case PS3DE::BODY_PARAM_MASS: {
			set_mass(p_value);
		} break;
		case PS3DE::BODY_PARAM_INERTIA: {
			set_inertia(p_value);
		} break;
		case PS3DE::BODY_PARAM_CENTER_OF_MASS: {
			set_center_of_mass_custom(p_value);
		} break;
		case PS3DE::BODY_PARAM_GRAVITY_SCALE: {
			set_gravity_scale(p_value);
		} break;
		case PS3DE::BODY_PARAM_LINEAR_DAMP_MODE: {
			set_linear_damp_mode((DampMode)(int)p_value);
		} break;
		case PS3DE::BODY_PARAM_ANGULAR_DAMP_MODE: {
			set_angular_damp_mode((DampMode)(int)p_value);
		} break;
		case PS3DE::BODY_PARAM_LINEAR_DAMP: {
			set_linear_damp(p_value);
		} break;
		case PS3DE::BODY_PARAM_ANGULAR_DAMP: {
			set_angular_damp(p_value);
		} break;
		default: {
			ERR_FAIL_MSG(vformat("Unhandled body parameter: '%d'. This should not happen. Please report this.", p_param));
		} break;
	}
}

void Box3DBody3D::set_custom_integrator(bool p_enabled) {
	if (custom_integrator != p_enabled) {
		custom_integrator = p_enabled;
		_update_environment();
		wake_up();
	}
}

bool Box3DBody3D::is_sleeping() const {
	return in_space() ? !b3Body_IsAwake(body_id) : sleep_initially;
}

void Box3DBody3D::set_is_sleeping(bool p_enabled) {
	if (!in_space()) {
		sleep_initially = p_enabled;
	} else if (!is_static()) {
		b3Body_SetAwake(body_id, !p_enabled);
	}
}

void Box3DBody3D::set_is_sleep_allowed(bool p_enabled) {
	if (sleep_allowed != p_enabled) {
		sleep_allowed = p_enabled;
		_update_sleep_allowed();
		wake_up();
	}
}

Vector3 Box3DBody3D::get_center_of_mass() const {
	return in_space() ? to_godot(b3Body_GetWorldCenter(body_id)) : detached_transform.xform(center_of_mass_custom);
}

Vector3 Box3DBody3D::get_center_of_mass_relative() const {
	return get_center_of_mass() - get_position();
}

Vector3 Box3DBody3D::get_center_of_mass_local() const {
	return in_space() ? to_godot(b3Body_GetLocalCenter(body_id)) : center_of_mass_custom;
}

Basis Box3DBody3D::get_principal_inertia_axes() const {
	if (!in_space() || !is_rigid()) {
		return Basis();
	}
	Basis local_inertia = to_godot(b3Body_GetLocalRotationalInertia(body_id));
	return get_transform_unscaled().basis * local_inertia.diagonalize().transposed();
}

Vector3 Box3DBody3D::get_inverse_inertia() const {
	if (!in_space() || !is_rigid() || b3Body_IsFixedRotation(body_id)) {
		return Vector3();
	}
	Basis local_inertia = to_godot(b3Body_GetLocalRotationalInertia(body_id));
	(void)local_inertia.diagonalize();
	return get_basis_diagonal(local_inertia).inverse();
}

Basis Box3DBody3D::get_inverse_inertia_tensor() const {
	if (!in_space() || !is_rigid()) {
		return Basis();
	}
	return to_godot(b3Body_GetWorldInverseRotationalInertia(body_id));
}

Vector3 Box3DBody3D::get_linear_velocity() const {
	return in_space() ? to_godot(b3Body_GetLinearVelocity(body_id)) : detached_linear_velocity;
}

void Box3DBody3D::set_linear_velocity(const Vector3 &p_velocity) {
	if (!is_rigid()) {
		if (linear_surface_velocity == p_velocity) {
			return;
		}
		linear_surface_velocity = p_velocity;
		step_state_changed();
		_update_material();
		wake_up();
	} else if (!in_space()) {
		detached_linear_velocity = p_velocity;
	} else {
		wake_up();
		b3Body_SetLinearVelocity(body_id, to_box3d(p_velocity.limit_length(Box3DProjectSettings::max_linear_velocity)));
	}
}

Vector3 Box3DBody3D::get_angular_velocity() const {
	return in_space() ? to_godot(b3Body_GetAngularVelocity(body_id)) : detached_angular_velocity;
}

void Box3DBody3D::set_angular_velocity(const Vector3 &p_velocity) {
	if (!is_rigid()) {
		if (p_velocity != Vector3()) {
			WARN_PRINT_ONCE("Constant angular velocities on static and kinematic bodies are not supported when using Box3D. They won't move the bodies that touch them.");
		}
		angular_surface_velocity = p_velocity;
		step_state_changed();
	} else if (!in_space()) {
		detached_angular_velocity = p_velocity;
	} else {
		wake_up();
		b3Body_SetAngularVelocity(body_id, to_box3d(p_velocity * _get_free_rotation_axes()));
	}
}

void Box3DBody3D::set_axis_velocity(const Vector3 &p_axis_velocity) {
	const Vector3 axis = p_axis_velocity.normalized();
	Vector3 linear_velocity = get_linear_velocity();
	linear_velocity -= axis * axis.dot(linear_velocity);
	linear_velocity += p_axis_velocity;
	set_linear_velocity(linear_velocity);
}

Vector3 Box3DBody3D::get_velocity_at_position(const Vector3 &p_position) const {
	if (!in_space()) {
		return Vector3();
	}
	const Vector3 total_linear_velocity = get_linear_velocity() + linear_surface_velocity;
	const Vector3 total_angular_velocity = get_angular_velocity() + angular_surface_velocity;
	return total_linear_velocity + total_angular_velocity.cross(p_position - get_center_of_mass());
}

void Box3DBody3D::set_center_of_mass_custom(const Vector3 &p_center_of_mass) {
	if (custom_center_of_mass && p_center_of_mass == center_of_mass_custom) {
		return;
	}
	custom_center_of_mass = true;
	center_of_mass_custom = p_center_of_mass;
	_update_mass_properties();
	_update_linear_lock();
	wake_up();
}

void Box3DBody3D::set_max_contacts_reported(int p_count) {
	ERR_FAIL_INDEX(p_count, PS3DC::MAX_CONTACTS_REPORTED_3D_MAX);
	if ((int)contacts.size() != p_count) {
		contacts.resize(p_count);
		contact_count = MIN(contact_count, p_count);
		step_state_changed();
		wake_up();
	}
}

void Box3DBody3D::reset_mass_properties() {
	custom_center_of_mass = false;
	center_of_mass_custom.zero();
	inertia.zero();
	_update_mass_properties();
	_update_linear_lock();
}

void Box3DBody3D::apply_force(const Vector3 &p_force, const Vector3 &p_position) {
	ERR_FAIL_NOT_IN_SPACE("apply force to");
	commit_shapes();
	if (is_rigid() && !custom_integrator && p_force != Vector3()) {
		b3Body_ApplyForce(body_id, to_box3d(p_force), to_box3d_pos(get_position() + p_position), true);
	}
}

void Box3DBody3D::apply_central_force(const Vector3 &p_force) {
	ERR_FAIL_NOT_IN_SPACE("apply central force to");
	commit_shapes();
	if (is_rigid() && !custom_integrator && p_force != Vector3()) {
		b3Body_ApplyForceToCenter(body_id, to_box3d(p_force), true);
	}
}

void Box3DBody3D::apply_impulse(const Vector3 &p_impulse, const Vector3 &p_position) {
	ERR_FAIL_NOT_IN_SPACE("apply impulse to");
	commit_shapes();
	if (is_rigid() && p_impulse != Vector3()) {
		b3Body_ApplyLinearImpulse(body_id, to_box3d(p_impulse), to_box3d_pos(get_position() + p_position), true);
	}
}

void Box3DBody3D::apply_central_impulse(const Vector3 &p_impulse) {
	ERR_FAIL_NOT_IN_SPACE("apply central impulse to");
	commit_shapes();
	if (is_rigid() && p_impulse != Vector3()) {
		b3Body_ApplyLinearImpulseToCenter(body_id, to_box3d(p_impulse), true);
	}
}

void Box3DBody3D::apply_torque(const Vector3 &p_torque) {
	ERR_FAIL_NOT_IN_SPACE("apply torque to");
	commit_shapes();
	if (is_rigid() && !custom_integrator && p_torque != Vector3()) {
		b3Body_ApplyTorque(body_id, to_box3d(p_torque), true);
	}
}

void Box3DBody3D::apply_torque_impulse(const Vector3 &p_impulse) {
	ERR_FAIL_NOT_IN_SPACE("apply torque impulse to");
	commit_shapes();
	if (is_rigid() && p_impulse != Vector3()) {
		b3Body_ApplyAngularImpulse(body_id, to_box3d(p_impulse), true);
	}
}

void Box3DBody3D::add_constant_central_force(const Vector3 &p_force) {
	set_constant_force(constant_force + p_force);
}

void Box3DBody3D::add_constant_force(const Vector3 &p_force, const Vector3 &p_position) {
	set_constant_force(constant_force + p_force);
	set_constant_torque(constant_torque + (p_position - get_center_of_mass_relative()).cross(p_force));
}

void Box3DBody3D::add_constant_torque(const Vector3 &p_torque) {
	set_constant_torque(constant_torque + p_torque);
}

void Box3DBody3D::set_constant_force(const Vector3 &p_force) {
	if (constant_force != p_force) {
		constant_force = p_force;
		step_state_changed();
		_update_pre_step();
		wake_up();
	}
}

void Box3DBody3D::set_constant_torque(const Vector3 &p_torque) {
	if (constant_torque != p_torque) {
		constant_torque = p_torque;
		step_state_changed();
		_update_pre_step();
		wake_up();
	}
}

void Box3DBody3D::add_collision_exception(const RID &p_excepted_body) {
	exceptions.push_back(p_excepted_body);
	_refilter();
}

void Box3DBody3D::remove_collision_exception(const RID &p_excepted_body) {
	exceptions.erase(p_excepted_body);
	_refilter();
}

bool Box3DBody3D::can_interact_with(const Box3DBody3D &p_other) const {
	return (can_collide_with(p_other) || p_other.can_collide_with(*this)) && !has_collision_exception(p_other.rid) && !p_other.has_collision_exception(rid);
}

void Box3DBody3D::add_area(Box3DArea3D *p_area) {
	uint32_t i = 0;
	while (i < areas.size() && p_area->get_priority() <= areas[i]->get_priority()) {
		i++;
	}
	areas.insert(i, p_area);
	areas_changed();
}

void Box3DBody3D::remove_area(Box3DArea3D *p_area) {
	areas.erase(p_area);
	areas_changed();
}

void Box3DBody3D::areas_changed() {
	has_point_gravity = false;
	for (const Box3DArea3D *area : areas) {
		has_point_gravity = has_point_gravity || area->is_point_gravity();
	}

	const Vector3 previous_total_gravity = total_gravity;
	_update_environment();
	if (!total_gravity.is_equal_approx(previous_total_gravity)) {
		wake_up();
	}
}

void Box3DBody3D::add_joint(Box3DJoint3D *p_joint) {
	joints.push_back(p_joint);
	wake_up();
}

void Box3DBody3D::remove_joint(Box3DJoint3D *p_joint) {
	joints.erase(p_joint);
	wake_up();
}

void Box3DBody3D::pre_step(float p_step) {
	if (is_kinematic()) {
		const b3WorldTransform target = to_box3d_world(kinematic_target);
		const b3WorldTransform current = b3Body_GetTransform(body_id);
		if (to_godot(target.p) == to_godot(current.p) && to_godot(target.q) == to_godot(current.q)) {
			b3Body_SetLinearVelocity(body_id, b3Vec3_zero);
			b3Body_SetAngularVelocity(body_id, b3Vec3_zero);
			has_kinematic_target = false;
			step_state_changed();
			_update_pre_step();
		} else {
			b3Body_SetTargetTransform(body_id, target, p_step, true);
		}
		if (linear_surface_velocity != Vector3()) {
			_update_material();
		}
		return;
	}

	if (is_sleeping()) {
		return;
	}

	if (_has_partial_angular_lock()) {
		rotation_before_step = to_godot(b3Body_GetRotation(body_id));
		has_rotation_before_step = true;
		const Vector3 free_axes = _get_free_rotation_axes();
		if (free_axes.x + free_axes.y + free_axes.z == 2) {
			_update_mass_properties();
		}
	}

	if (!custom_integrator) {
		if (has_point_gravity || space->get_default_area()->is_point_gravity()) {
			_update_environment();
		}
		Vector3 force = constant_force;
		if (!uses_world_gravity) {
			force += total_gravity * b3Body_GetMass(body_id);
		}
		b3Body_ApplyForceToCenter(body_id, to_box3d(force), false);
		b3Body_ApplyTorque(body_id, to_box3d(constant_torque), false);
	}
}

void Box3DBody3D::post_step(const b3BodyMoveEvent &p_event) {
	if (is_kinematic()) {
		if (has_kinematic_target) {
			// The substeps add up to almost the target.
			const b3WorldTransform target = to_box3d_world(kinematic_target);
			b3Body_SetTransform(body_id, target.p, target.q);
		}
	} else if (_has_partial_angular_lock()) {
		if (has_rotation_before_step) {
			_undo_locked_rotation();
		}
		if (!p_event.fellAsleep) {
			const Vector3 angular_velocity = get_angular_velocity();
			b3Body_SetAngularVelocity(body_id, to_box3d(angular_velocity * _get_free_rotation_axes()));
		}
	}
	has_rotation_before_step = false;

	if (_should_call_queries() && !call_queries_element.in_list()) {
		space->add_call_queries_body(&call_queries_element);
	}
}

void Box3DBody3D::_call_query(Callable &r_callback, const Variant &p_userdata, const char *p_name) {
	if (r_callback.is_null()) {
		return;
	}

	const Variant direct_state_variant = get_direct_state();
	const Variant *args[2] = { &direct_state_variant, &p_userdata };
	const int argc = p_userdata.get_type() != Variant::NIL ? 2 : 1;

	// The callback may replace itself.
	const Callable callback = r_callback;
	Callable::CallError ce;
	Variant ret;
	callback.callp(args, argc, ret, ce);

	if (unlikely(ce.error != Callable::CallError::CALL_OK)) {
		if (ce.error == Callable::CallError::CALL_ERROR_INSTANCE_IS_NULL) {
			// The object is gone. Godot Physics silently skips these too.
			r_callback = Callable();
		} else {
			ERR_PRINT_ONCE(vformat("Failed to call %s callback for '%s'. It returned the following error: '%s'.", p_name, to_string(), Variant::get_callable_error_text(callback, args, argc, ce)));
		}
	}
}

void Box3DBody3D::call_queries() {
	_call_query(custom_integration_callback, custom_integration_userdata, "force integration");
	_call_query(state_sync_callback, Variant(), "state synchronization");
}

bool Box3DBody3D::StepState::matches(const StepState &p_other) const {
	if (contacts.size() != p_other.contacts.size()) {
		return false;
	}
	for (uint32_t i = 0; i < contacts.size(); i++) {
		const Contact &a = contacts[i];
		const Contact &b = p_other.contacts[i];
		if (a.normal != b.normal || a.position != b.position || a.collider_position != b.collider_position || a.velocity != b.velocity || a.collider_velocity != b.collider_velocity || a.impulse != b.impulse || a.collider_id != b.collider_id || a.collider_rid != b.collider_rid || a.depth != b.depth || a.shape_index != b.shape_index || a.collider_shape_index != b.collider_shape_index) {
			return false;
		}
	}
	return kinematic_target == p_other.kinematic_target && linear_surface_velocity == p_other.linear_surface_velocity && angular_surface_velocity == p_other.angular_surface_velocity && constant_force == p_other.constant_force && constant_torque == p_other.constant_torque && total_gravity == p_other.total_gravity && mode == p_other.mode && friction == p_other.friction && has_kinematic_target == p_other.has_kinematic_target;
}

void Box3DBody3D::step_state_changed() {
	if (in_space() && !changed_element.in_list()) {
		space->add_changed_body(&changed_element);
	}
}

void Box3DBody3D::save_step_state(StepState &r_state) const {
	r_state.contacts.resize(contact_count);
	for (int i = 0; i < contact_count; i++) {
		r_state.contacts[i] = contacts[i];
	}
	r_state.kinematic_target = kinematic_target;
	r_state.linear_surface_velocity = linear_surface_velocity;
	r_state.angular_surface_velocity = angular_surface_velocity;
	r_state.constant_force = constant_force;
	r_state.constant_torque = constant_torque;
	r_state.total_gravity = total_gravity;
	r_state.mode = mode;
	r_state.friction = friction;
	r_state.has_kinematic_target = has_kinematic_target;
}

void Box3DBody3D::restore_step_state(const StepState &p_state) {
	contact_count = MIN(p_state.contacts.size(), contacts.size());
	for (int i = 0; i < contact_count; i++) {
		contacts[i] = p_state.contacts[i];
	}
	if (contact_count < (int)p_state.contacts.size()) {
		step_state_changed(); // It reports fewer by now.
	}
	kinematic_target = p_state.kinematic_target;
	linear_surface_velocity = p_state.linear_surface_velocity;
	angular_surface_velocity = p_state.angular_surface_velocity;
	constant_force = p_state.constant_force;
	constant_torque = p_state.constant_torque;
	total_gravity = p_state.total_gravity;
	friction = p_state.friction;
	has_kinematic_target = p_state.has_kinematic_target;
	_update_pre_step();
}

Box3DPhysicsDirectBodyState3D *Box3DBody3D::get_direct_state() {
	if (direct_state == nullptr) {
		direct_state = memnew(Box3DPhysicsDirectBodyState3D(this));
	}
	commit_shapes();
	return direct_state;
}

void Box3DBody3D::set_mode(PS3DE::BodyMode p_mode) {
	if (p_mode == mode) {
		return;
	}

	mode = p_mode;
	linear_surface_velocity = Vector3();
	angular_surface_velocity = Vector3();
	has_kinematic_target = false;

	if (!in_space()) {
		if (!is_rigid()) {
			detached_linear_velocity = Vector3();
			detached_angular_velocity = Vector3();
		}
		return;
	}

	space->body_mode_changed();
	if (!is_rigid()) {
		b3Body_SetLinearVelocity(body_id, b3Vec3_zero);
		b3Body_SetAngularVelocity(body_id, b3Vec3_zero);
	}
	b3Body_SetType(body_id, _get_body_type());

	// Which geometry can be simulated depends on the type of the body.
	_shapes_dirtied();

	_update_mass_properties();
	_update_linear_lock();
	_update_environment();
	_update_pre_step();
	_update_material();
	wake_up();
}

void Box3DBody3D::set_ccd_enabled(bool p_enabled) {
	ccd_enabled = p_enabled;
	if (in_space()) {
		b3Body_SetBullet(body_id, p_enabled);
	}
}

void Box3DBody3D::set_mass(float p_mass) {
	if (p_mass != mass) {
		mass = p_mass;
		_update_mass_properties();
	}
}

void Box3DBody3D::set_inertia(const Vector3 &p_inertia) {
	if (p_inertia != inertia) {
		inertia = p_inertia;
		_update_mass_properties();
	}
}

void Box3DBody3D::set_bounce(float p_bounce) {
	if (p_bounce != bounce) {
		bounce = p_bounce;
		_update_material();
	}
}

void Box3DBody3D::set_friction(float p_friction) {
	if (p_friction != friction) {
		friction = p_friction;
		step_state_changed();
		_update_material();
	}
}

void Box3DBody3D::set_gravity_scale(float p_scale) {
	if (p_scale != gravity_scale) {
		gravity_scale = p_scale;
		_update_environment();
		wake_up();
	}
}

void Box3DBody3D::set_linear_damp(float p_damp) {
	linear_damp = MAX(p_damp, 0.0f);
	_update_environment();
}

void Box3DBody3D::set_angular_damp(float p_damp) {
	angular_damp = MAX(p_damp, 0.0f);
	_update_environment();
}

void Box3DBody3D::set_linear_damp_mode(DampMode p_mode) {
	linear_damp_mode = p_mode;
	_update_environment();
}

void Box3DBody3D::set_angular_damp_mode(DampMode p_mode) {
	angular_damp_mode = p_mode;
	_update_environment();
}

void Box3DBody3D::set_axis_lock(PS3DE::BodyAxis p_axis, bool p_enabled) {
	const uint32_t previous_locked_axes = locked_axes;
	if (p_enabled) {
		locked_axes |= (uint32_t)p_axis;
	} else {
		locked_axes &= ~(uint32_t)p_axis;
	}

	if (previous_locked_axes != locked_axes) {
		_update_mass_properties();
		_update_linear_lock();
		_update_pre_step();
		wake_up();
	}
}
