/**************************************************************************/
/*  box3d_joint_3d.h                                                      */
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

#include "core/math/transform_3d.h"
#include "core/templates/local_vector.h"
#include "core/templates/rid.h"
#include "core/templates/self_list.h"
#include "servers/physics_3d/physics_server_3d_enums.h"

#include <box3d/box3d.h>

class Box3DBody3D;
class Box3DSpace3D;

class Box3DJoint3D {
	SelfList<Box3DJoint3D> dirty_element;

	LocalVector<b3JointId> joint_ids;

	RID rid;

	int solver_priority = 1;
	bool collision_disabled = false;
	bool body_missing = false;

	template <typename TDef>
	TDef _init_def(TDef p_def, const Transform3D &p_frame_a, const Transform3D &p_frame_b) const;

protected:
	Box3DBody3D *body_a = nullptr;
	Box3DBody3D *body_b = nullptr;

	Transform3D local_ref_a;
	Transform3D local_ref_b;

	// The frames are relative to the bodies and have no scale.
	virtual void _build(const Transform3D &p_frame_a, const Transform3D &p_frame_b) {}

	void _add_weld(const Transform3D &p_frame_a, const Transform3D &p_frame_b);
	void _add_ball(const Transform3D &p_frame_a, const Transform3D &p_frame_b);
	// Keeps the origins within the given distance.
	void _add_rope(const Transform3D &p_frame_a, const Transform3D &p_frame_b, double p_length);
	void _add_linear_lock(const Transform3D &p_frame_a, const Transform3D &p_frame_b, const bool (&p_axes)[3]);

	// The limits are symmetrical, and negative if there are none. Angles and speeds are counter-clockwise.
	// Turns about the X axis.
	void _add_hinge(const Transform3D &p_frame_a, const Transform3D &p_frame_b, double p_limit, bool p_motor, double p_motor_speed, double p_motor_torque);
	// Moves along the X axis.
	void _add_slider(const Transform3D &p_frame_a, const Transform3D &p_frame_b, double p_limit, bool p_motor, double p_motor_speed, double p_motor_force);
	// Twists about the X axis and swings about the others.
	void _add_cone_twist(const Transform3D &p_frame_a, const Transform3D &p_frame_b, double p_swing_limit, double p_twist_limit);
	// Only leaves rotation about the X axis.
	void _add_swing_lock(const Transform3D &p_frame_a, const Transform3D &p_frame_b);

	void _changed();
	void _warn_unsupported(const char *p_what) const;

public:
	Box3DJoint3D() :
			dirty_element(this) {}
	Box3DJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Transform3D &p_local_ref_a, const Transform3D &p_local_ref_b);
	virtual ~Box3DJoint3D();

	virtual PS3DE::JointType get_type() const { return PS3DE::JOINT_TYPE_MAX; }

	RID get_rid() const { return rid; }
	void set_rid(const RID &p_rid) { rid = p_rid; }

	Box3DSpace3D *get_space() const;

	// Has no effect, since Box3D has no joint priorities.
	int get_solver_priority() const { return solver_priority; }
	void set_solver_priority(int p_priority) { solver_priority = p_priority; }

	bool is_collision_disabled() const { return collision_disabled; }
	void set_collision_disabled(bool p_disabled);

	void body_freed(Box3DBody3D *p_body);

	void destroy();
	// Takes effect with the next step.
	void rebuild();
	void commit();
};

class Box3DPinJoint3D final : public Box3DJoint3D {
	virtual void _build(const Transform3D &p_frame_a, const Transform3D &p_frame_b) override;

public:
	Box3DPinJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Vector3 &p_local_a, const Vector3 &p_local_b);

	virtual PS3DE::JointType get_type() const override { return PS3DE::JOINT_TYPE_PIN; }

	Vector3 get_local_a() const { return local_ref_a.origin; }
	void set_local_a(const Vector3 &p_local_a);

	Vector3 get_local_b() const { return local_ref_b.origin; }
	void set_local_b(const Vector3 &p_local_b);

	double get_param(PS3DE::PinJointParam p_param) const;
	void set_param(PS3DE::PinJointParam p_param, double p_value);
};

class Box3DHingeJoint3D final : public Box3DJoint3D {
	double limit_lower = 0.0;
	double limit_upper = 0.0;
	double motor_target_velocity = 0.0;
	double motor_max_impulse = 0.0;
	bool limit_enabled = false;
	bool motor_enabled = false;

	virtual void _build(const Transform3D &p_frame_a, const Transform3D &p_frame_b) override;

public:
	Box3DHingeJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Transform3D &p_local_ref_a, const Transform3D &p_local_ref_b);

	virtual PS3DE::JointType get_type() const override { return PS3DE::JOINT_TYPE_HINGE; }

	double get_param(PS3DE::HingeJointParam p_param) const;
	void set_param(PS3DE::HingeJointParam p_param, double p_value);

	bool get_flag(PS3DE::HingeJointFlag p_flag) const;
	void set_flag(PS3DE::HingeJointFlag p_flag, bool p_enabled);
};

class Box3DSliderJoint3D final : public Box3DJoint3D {
	double limit_lower = 0.0;
	double limit_upper = 0.0;

	virtual void _build(const Transform3D &p_frame_a, const Transform3D &p_frame_b) override;

public:
	Box3DSliderJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Transform3D &p_local_ref_a, const Transform3D &p_local_ref_b);

	virtual PS3DE::JointType get_type() const override { return PS3DE::JOINT_TYPE_SLIDER; }

	double get_param(PS3DE::SliderJointParam p_param) const;
	void set_param(PS3DE::SliderJointParam p_param, double p_value);
};

class Box3DConeTwistJoint3D final : public Box3DJoint3D {
	double swing_span = 0.0;
	double twist_span = 0.0;

	virtual void _build(const Transform3D &p_frame_a, const Transform3D &p_frame_b) override;

public:
	Box3DConeTwistJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Transform3D &p_local_ref_a, const Transform3D &p_local_ref_b);

	virtual PS3DE::JointType get_type() const override { return PS3DE::JOINT_TYPE_CONE_TWIST; }

	double get_param(PS3DE::ConeTwistJointParam p_param) const;
	void set_param(PS3DE::ConeTwistJointParam p_param, double p_value);
};

// Box3D has no such joint, so this one combines others. Springs aren't supported, motors only when it's a hinge or a
// slider, and limits on more than one axis are round instead of rectangular.
class Box3DGeneric6DOFJoint3D final : public Box3DJoint3D {
	double params[3][PS3DE::G6DOF_JOINT_MAX] = {};
	bool flags[3][PS3DE::G6DOF_JOINT_FLAG_MAX] = {};

	Quaternion angular_target_rotation;

	virtual void _build(const Transform3D &p_frame_a, const Transform3D &p_frame_b) override;

public:
	Box3DGeneric6DOFJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Transform3D &p_local_ref_a, const Transform3D &p_local_ref_b);

	virtual PS3DE::JointType get_type() const override { return PS3DE::JOINT_TYPE_6DOF; }

	double get_param(Vector3::Axis p_axis, PS3DE::G6DOFJointAxisParam p_param) const;
	void set_param(Vector3::Axis p_axis, PS3DE::G6DOFJointAxisParam p_param, double p_value);

	bool get_flag(Vector3::Axis p_axis, PS3DE::G6DOFJointAxisFlag p_flag) const;
	void set_flag(Vector3::Axis p_axis, PS3DE::G6DOFJointAxisFlag p_flag, bool p_enabled);

	Quaternion get_angular_target_rotation() const { return angular_target_rotation; }
	void set_angular_target_rotation(const Quaternion &p_target_rotation);
};
