/**************************************************************************/
/*  box3d_body_3d.h                                                       */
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

#include "core/variant/callable.h"
#include "servers/physics_3d/physics_server_3d_enums.h"

class Box3DJoint3D;
class Box3DPhysicsDirectBodyState3D;

class Box3DBody3D final : public Box3DCollisionObject3D {
public:
	typedef PS3DE::BodyDampMode DampMode;

	struct Contact {
		Vector3 normal;
		Vector3 position;
		Vector3 collider_position;
		Vector3 velocity;
		Vector3 collider_velocity;
		Vector3 impulse;
		ObjectID collider_id;
		RID collider_rid;
		float depth = 0.0f;
		int shape_index = 0;
		int collider_shape_index = 0;
	};

	// What steps read and change besides Box3D's own state of the body.
	struct StepState {
		LocalVector<Contact> contacts;
		Transform3D kinematic_target;
		Vector3 linear_surface_velocity;
		Vector3 angular_surface_velocity;
		Vector3 constant_force;
		Vector3 constant_torque;
		Vector3 total_gravity;
		PS3DE::BodyMode mode = PS3DE::BODY_MODE_RIGID;
		float friction = 1.0f;
		bool has_kinematic_target = false;

		bool matches(const StepState &p_other) const;
	};

private:
	SelfList<Box3DBody3D> space_element;
	SelfList<Box3DBody3D> pre_step_element;
	SelfList<Box3DBody3D> call_queries_element;
	SelfList<Box3DBody3D> changed_element;

	LocalVector<RID> exceptions;
	LocalVector<Contact> contacts;
	LocalVector<Box3DArea3D *> areas;
	LocalVector<Box3DJoint3D *> joints;

	Variant custom_integration_userdata;

	Transform3D kinematic_target;
	Quaternion rotation_before_step;

	Vector3 detached_linear_velocity;
	Vector3 detached_angular_velocity;

	Vector3 inertia;
	Vector3 center_of_mass_custom;
	Vector3 constant_force;
	Vector3 constant_torque;
	Vector3 linear_surface_velocity;
	Vector3 angular_surface_velocity;
	Vector3 total_gravity;

	Callable state_sync_callback;
	Callable custom_integration_callback;

	Box3DPhysicsDirectBodyState3D *direct_state = nullptr;

	b3JointId linear_lock_id = b3_nullJointId;

	PS3DE::BodyMode mode = PS3DE::BODY_MODE_RIGID;

	DampMode linear_damp_mode = PS3DE::BODY_DAMP_MODE_COMBINE;
	DampMode angular_damp_mode = PS3DE::BODY_DAMP_MODE_COMBINE;

	float mass = 1.0f;
	float friction = 1.0f;
	float bounce = 0.0f;
	float gravity_scale = 1.0f;
	float linear_damp = 0.0f;
	float angular_damp = 0.0f;
	float total_linear_damp = 0.0f;
	float total_angular_damp = 0.0f;
	float collision_priority = 1.0f;

	int contact_count = 0;
	int state_index = 0;

	uint32_t locked_axes = 0;

	bool sleep_allowed = true;
	bool sleep_initially = false;
	bool ccd_enabled = false;
	bool custom_center_of_mass = false;
	bool custom_integrator = false;
	bool has_kinematic_target = false;
	bool has_rotation_before_step = false;
	bool uses_world_gravity = true;
	bool has_point_gravity = false;

	virtual b3BodyDef _make_body_def() const override;
	virtual b3ShapeDef _make_shape_def() const override;

	virtual void _shapes_committed() override;
	virtual void _space_changing() override;
	virtual void _space_changed() override;

	b3BodyType _get_body_type() const;
	b3SurfaceMaterial _make_material() const;

	Vector3 _get_free_rotation_axes() const;
	bool _has_partial_angular_lock() const;
	void _undo_locked_rotation();
	void _lock_inertia(Basis &r_inertia) const;

	bool _needs_pre_step() const;
	void _update_pre_step();
	void _update_mass_properties();
	void _update_environment();
	void _update_material();
	void _update_linear_lock();
	void _update_joints();
	void _update_sleep_allowed();
	void _add_contact(const b3ContactData &p_data);
	void _refilter();

	bool _should_call_queries() const { return !state_sync_callback.is_null() || !custom_integration_callback.is_null(); }
	void _call_query(Callable &r_callback, const Variant &p_userdata, const char *p_name);

public:
	Box3DBody3D();
	virtual ~Box3DBody3D() override;

	void set_transform(Transform3D p_transform);

	Variant get_state(PS3DE::BodyState p_state) const;
	void set_state(PS3DE::BodyState p_state, const Variant &p_value);

	Variant get_param(PS3DE::BodyParameter p_param) const;
	void set_param(PS3DE::BodyParameter p_param, const Variant &p_value);

	void set_state_sync_callback(const Callable &p_callback) { state_sync_callback = p_callback; }
	void set_custom_integration_callback(const Callable &p_callback, const Variant &p_userdata) {
		custom_integration_callback = p_callback;
		custom_integration_userdata = p_userdata;
	}

	bool has_custom_integrator() const { return custom_integrator; }
	void set_custom_integrator(bool p_enabled);

	bool is_sleeping() const;
	void set_is_sleeping(bool p_enabled);
	void wake_up() { set_is_sleeping(false); }

	bool is_sleep_allowed() const { return sleep_allowed; }
	void set_is_sleep_allowed(bool p_enabled);

	Vector3 get_center_of_mass() const;
	Vector3 get_center_of_mass_relative() const;
	Vector3 get_center_of_mass_local() const;

	Basis get_principal_inertia_axes() const;
	Vector3 get_inverse_inertia() const;
	Basis get_inverse_inertia_tensor() const;

	Vector3 get_linear_velocity() const;
	void set_linear_velocity(const Vector3 &p_velocity);

	Vector3 get_angular_velocity() const;
	void set_angular_velocity(const Vector3 &p_velocity);

	void set_axis_velocity(const Vector3 &p_axis_velocity);

	virtual Vector3 get_velocity_at_position(const Vector3 &p_position) const override;

	Vector3 get_center_of_mass_custom() const { return center_of_mass_custom; }
	void set_center_of_mass_custom(const Vector3 &p_center_of_mass);

	int get_max_contacts_reported() const { return contacts.size(); }
	void set_max_contacts_reported(int p_count);
	bool reports_contacts() const { return !contacts.is_empty(); }

	int get_contact_count() const { return contact_count; }
	const Contact &get_contact(int p_index) const { return contacts[p_index]; }

	void reset_mass_properties();

	void apply_force(const Vector3 &p_force, const Vector3 &p_position);
	void apply_central_force(const Vector3 &p_force);
	void apply_impulse(const Vector3 &p_impulse, const Vector3 &p_position);
	void apply_central_impulse(const Vector3 &p_impulse);
	void apply_torque(const Vector3 &p_torque);
	void apply_torque_impulse(const Vector3 &p_impulse);

	void add_constant_central_force(const Vector3 &p_force);
	void add_constant_force(const Vector3 &p_force, const Vector3 &p_position);
	void add_constant_torque(const Vector3 &p_torque);

	Vector3 get_constant_force() const { return constant_force; }
	void set_constant_force(const Vector3 &p_force);

	Vector3 get_constant_torque() const { return constant_torque; }
	void set_constant_torque(const Vector3 &p_torque);

	void add_collision_exception(const RID &p_excepted_body);
	void remove_collision_exception(const RID &p_excepted_body);
	bool has_collision_exception(const RID &p_excepted_body) const { return exceptions.has(p_excepted_body); }
	const LocalVector<RID> &get_collision_exceptions() const { return exceptions; }

	bool can_interact_with(const Box3DBody3D &p_other) const;

	void add_area(Box3DArea3D *p_area);
	void remove_area(Box3DArea3D *p_area);
	void areas_changed();
	void default_area_changed() { _update_environment(); }

	void add_joint(Box3DJoint3D *p_joint);
	void remove_joint(Box3DJoint3D *p_joint);

	void pre_step(float p_step);
	void post_step(const b3BodyMoveEvent &p_event);
	// Runs on several threads at once: it may only write to this body.
	void update_contacts(LocalVector<b3ContactData> &r_buffer);
	void call_queries();

	// Has to follow every change of what's in a StepState, or saves miss it.
	void step_state_changed();
	void save_step_state(StepState &r_state) const;
	void restore_step_state(const StepState &p_state);
	// Hands the current state to the node.
	void sync_state() { _call_query(state_sync_callback, Variant(), "state synchronization"); }

	// The place in the states the space saves.
	int get_state_index() const { return state_index; }
	void set_state_index(int p_index) { state_index = p_index; }

	Box3DPhysicsDirectBodyState3D *get_direct_state();

	PS3DE::BodyMode get_mode() const { return mode; }
	void set_mode(PS3DE::BodyMode p_mode);

	bool is_static() const { return mode == PS3DE::BODY_MODE_STATIC; }
	bool is_kinematic() const { return mode == PS3DE::BODY_MODE_KINEMATIC; }
	bool is_rigid() const { return mode == PS3DE::BODY_MODE_RIGID || mode == PS3DE::BODY_MODE_RIGID_LINEAR; }

	bool is_ccd_enabled() const { return ccd_enabled; }
	void set_ccd_enabled(bool p_enabled);

	float get_mass() const { return mass; }
	void set_mass(float p_mass);

	Vector3 get_inertia() const { return inertia; }
	void set_inertia(const Vector3 &p_inertia);

	float get_bounce() const { return bounce; }
	void set_bounce(float p_bounce);

	float get_friction() const { return friction; }
	void set_friction(float p_friction);

	float get_gravity_scale() const { return gravity_scale; }
	void set_gravity_scale(float p_scale);

	Vector3 get_total_gravity() const { return total_gravity; }
	float get_total_linear_damp() const { return total_linear_damp; }
	float get_total_angular_damp() const { return total_angular_damp; }

	float get_linear_damp() const { return linear_damp; }
	void set_linear_damp(float p_damp);

	float get_angular_damp() const { return angular_damp; }
	void set_angular_damp(float p_damp);

	DampMode get_linear_damp_mode() const { return linear_damp_mode; }
	void set_linear_damp_mode(DampMode p_mode);

	DampMode get_angular_damp_mode() const { return angular_damp_mode; }
	void set_angular_damp_mode(DampMode p_mode);

	float get_collision_priority() const { return collision_priority; }
	void set_collision_priority(float p_priority) { collision_priority = p_priority; }

	bool is_axis_locked(PS3DE::BodyAxis p_axis) const { return (locked_axes & (uint32_t)p_axis) != 0; }
	void set_axis_lock(PS3DE::BodyAxis p_axis, bool p_enabled);
};
