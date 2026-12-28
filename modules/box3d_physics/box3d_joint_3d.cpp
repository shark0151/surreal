/**************************************************************************/
/*  box3d_joint_3d.cpp                                                    */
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

#include "box3d_joint_3d.h"

#include "box3d_body_3d.h"
#include "box3d_project_settings.h"
#include "box3d_space_3d.h"
#include "box3d_type_conversions.h"

#include "core/config/engine.h"

// Angular limits can't reach all the way around.
constexpr double MAX_ANGLE = 0.99 * Math::PI;

constexpr double MAX_FORCE = 1.0e30;

static double estimate_physics_step() {
	const Engine *engine = Engine::get_singleton();
	return engine->get_effective_time_scale() / engine->get_user_physics_ticks_per_second();
}

// Makes the given axis the X axis, and keeps the order of the axes.
static Transform3D with_axis_first(const Transform3D &p_frame, int p_axis) {
	const Basis &basis = p_frame.basis;
	return Transform3D(Basis(basis.get_column(p_axis), basis.get_column((p_axis + 1) % 3), basis.get_column((p_axis + 2) % 3)), p_frame.origin);
}

// Box3D turns about the Z axis.
static Transform3D x_to_z(const Transform3D &p_frame) {
	return with_axis_first(p_frame, Vector3::AXIS_Y);
}

static Transform3D z_to_x(const Transform3D &p_frame) {
	return with_axis_first(p_frame, Vector3::AXIS_Z);
}

template <typename TDef>
TDef Box3DJoint3D::_init_def(TDef p_def, const Transform3D &p_frame_a, const Transform3D &p_frame_b) const {
	p_def.base.bodyIdA = body_a != nullptr ? body_a->get_body_id() : get_space()->get_anchor_body_id();
	p_def.base.bodyIdB = body_b != nullptr ? body_b->get_body_id() : get_space()->get_anchor_body_id();
	p_def.base.localFrameA = to_box3d(p_frame_a);
	p_def.base.localFrameB = to_box3d(p_frame_b);
	p_def.base.collideConnected = !collision_disabled;
	return p_def;
}

void Box3DJoint3D::_add_weld(const Transform3D &p_frame_a, const Transform3D &p_frame_b) {
	const b3WeldJointDef def = _init_def(b3DefaultWeldJointDef(), p_frame_a, p_frame_b);
	joint_ids.push_back(b3CreateWeldJoint(get_space()->get_world_id(), &def));
}

void Box3DJoint3D::_add_ball(const Transform3D &p_frame_a, const Transform3D &p_frame_b) {
	_add_cone_twist(p_frame_a, p_frame_b, -1.0, -1.0);
}

void Box3DJoint3D::_add_rope(const Transform3D &p_frame_a, const Transform3D &p_frame_b, double p_length) {
	b3DistanceJointDef def = _init_def(b3DefaultDistanceJointDef(), p_frame_a, p_frame_b);
	// Without a spring, even one without stiffness, the distance is fixed.
	def.enableSpring = true;
	def.enableLimit = true;
	def.minLength = 0.0f;
	def.maxLength = (float)p_length;
	joint_ids.push_back(b3CreateDistanceJoint(get_space()->get_world_id(), &def));
}

void Box3DJoint3D::_add_linear_lock(const Transform3D &p_frame_a, const Transform3D &p_frame_b, const bool (&p_axes)[3]) {
	b3MotionLockJointDef def = _init_def(b3DefaultMotionLockJointDef(), p_frame_a, p_frame_b);
	def.lockLinearX = p_axes[0];
	def.lockLinearY = p_axes[1];
	def.lockLinearZ = p_axes[2];
	joint_ids.push_back(b3CreateMotionLockJoint(get_space()->get_world_id(), &def));
}

void Box3DJoint3D::_add_hinge(const Transform3D &p_frame_a, const Transform3D &p_frame_b, double p_limit, bool p_motor, double p_motor_speed, double p_motor_torque) {
	b3RevoluteJointDef def = _init_def(b3DefaultRevoluteJointDef(), x_to_z(p_frame_a), x_to_z(p_frame_b));
	def.enableLimit = p_limit >= 0.0 && p_limit <= MAX_ANGLE;
	if (def.enableLimit) {
		def.lowerAngle = (float)-p_limit;
		def.upperAngle = (float)p_limit;
	}
	def.enableMotor = p_motor;
	def.motorSpeed = (float)p_motor_speed;
	def.maxMotorTorque = (float)MIN(p_motor_torque, MAX_FORCE);
	joint_ids.push_back(b3CreateRevoluteJoint(get_space()->get_world_id(), &def));
}

void Box3DJoint3D::_add_slider(const Transform3D &p_frame_a, const Transform3D &p_frame_b, double p_limit, bool p_motor, double p_motor_speed, double p_motor_force) {
	b3PrismaticJointDef def = _init_def(b3DefaultPrismaticJointDef(), p_frame_a, p_frame_b);
	def.enableLimit = p_limit >= 0.0;
	if (def.enableLimit) {
		def.lowerTranslation = (float)-p_limit;
		def.upperTranslation = (float)p_limit;
	}
	def.enableMotor = p_motor;
	def.motorSpeed = (float)p_motor_speed;
	def.maxMotorForce = (float)MIN(p_motor_force, MAX_FORCE);
	joint_ids.push_back(b3CreatePrismaticJoint(get_space()->get_world_id(), &def));
}

void Box3DJoint3D::_add_cone_twist(const Transform3D &p_frame_a, const Transform3D &p_frame_b, double p_swing_limit, double p_twist_limit) {
	b3SphericalJointDef def = _init_def(b3DefaultSphericalJointDef(), x_to_z(p_frame_a), x_to_z(p_frame_b));
	def.enableConeLimit = p_swing_limit >= 0.0 && p_swing_limit < Math::PI;
	if (def.enableConeLimit) {
		def.coneAngle = (float)p_swing_limit;
	}
	def.enableTwistLimit = p_twist_limit >= 0.0 && p_twist_limit <= MAX_ANGLE;
	if (def.enableTwistLimit) {
		def.lowerTwistAngle = (float)-p_twist_limit;
		def.upperTwistAngle = (float)p_twist_limit;
	}
	joint_ids.push_back(b3CreateSphericalJoint(get_space()->get_world_id(), &def));
}

void Box3DJoint3D::_add_swing_lock(const Transform3D &p_frame_a, const Transform3D &p_frame_b) {
	b3MotionLockJointDef def = _init_def(b3DefaultMotionLockJointDef(), x_to_z(p_frame_a), x_to_z(p_frame_b));
	def.lockAngularXY = true;
	joint_ids.push_back(b3CreateMotionLockJoint(get_space()->get_world_id(), &def));
}

void Box3DJoint3D::_changed() {
	rebuild();
	if (body_a != nullptr) {
		body_a->wake_up();
	}
	if (body_b != nullptr) {
		body_b->wake_up();
	}
}

void Box3DJoint3D::_warn_unsupported(const char *p_what) const {
	WARN_PRINT(vformat("%s not supported when using Box3D, and will be ignored. This joint connects '%s' and '%s'.", p_what, body_a != nullptr ? body_a->to_string() : "<World>", body_b != nullptr ? body_b->to_string() : "<World>"));
}

Box3DJoint3D::Box3DJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Transform3D &p_local_ref_a, const Transform3D &p_local_ref_b) :
		dirty_element(this),
		rid(p_old_joint.rid),
		solver_priority(p_old_joint.solver_priority),
		collision_disabled(p_old_joint.collision_disabled),
		body_a(p_body_a),
		body_b(p_body_b),
		local_ref_a(p_local_ref_a),
		local_ref_b(p_local_ref_b) {
	if (body_a != nullptr) {
		body_a->add_joint(this);
	}
	if (body_b != nullptr) {
		body_b->add_joint(this);
	}

	if (body_b == nullptr && Box3DProjectSettings::joint_world_node == BOX3D_JOINT_WORLD_NODE_A) {
		// The joint nodes always leave out B, no matter which of the two isn't set.
		SWAP(body_a, body_b);
		SWAP(local_ref_a, local_ref_b);
	}
}

Box3DJoint3D::~Box3DJoint3D() {
	destroy();
	if (body_a != nullptr) {
		body_a->remove_joint(this);
	}
	if (body_b != nullptr) {
		body_b->remove_joint(this);
	}
}

Box3DSpace3D *Box3DJoint3D::get_space() const {
	if (body_missing || (body_a == nullptr && body_b == nullptr)) {
		return nullptr;
	}
	if (body_a == nullptr) {
		return body_b->get_space();
	}
	if (body_b == nullptr) {
		return body_a->get_space();
	}

	Box3DSpace3D *space_a = body_a->get_space();
	Box3DSpace3D *space_b = body_b->get_space();
	if (space_a == nullptr || space_b == nullptr) {
		return nullptr;
	}
	ERR_FAIL_COND_V_MSG(space_a != space_b, nullptr, vformat("Joint was found to connect bodies in different physics spaces. This joint will effectively be disabled. This joint connects '%s' and '%s'.", body_a->to_string(), body_b->to_string()));
	return space_a;
}

void Box3DJoint3D::set_collision_disabled(bool p_disabled) {
	if (collision_disabled == p_disabled) {
		return;
	}
	collision_disabled = p_disabled;
	_changed();
}

void Box3DJoint3D::body_freed(Box3DBody3D *p_body) {
	destroy();
	body_missing = true;
	if (body_a == p_body) {
		body_a = nullptr;
	}
	if (body_b == p_body) {
		body_b = nullptr;
	}
}

void Box3DJoint3D::destroy() {
	if (dirty_element.in_list()) {
		dirty_element.remove_from_list();
	}
	for (const b3JointId &id : joint_ids) {
		if (b3Joint_IsValid(id)) {
			b3DestroyJoint(id, true);
		}
	}
	joint_ids.clear();
}

void Box3DJoint3D::rebuild() {
	destroy();
	Box3DSpace3D *space = get_space();
	if (space != nullptr && get_type() != PS3DE::JOINT_TYPE_MAX) {
		space->add_dirty_joint(&dirty_element);
	}
}

void Box3DJoint3D::commit() {
	dirty_element.remove_from_list();

	Transform3D frame_a = local_ref_a;
	Transform3D frame_b = local_ref_b;
	frame_a.basis.orthonormalize();
	frame_b.basis.orthonormalize();
	if (body_a != nullptr) {
		frame_a.origin *= body_a->get_scale();
	}
	if (body_b != nullptr) {
		frame_b.origin *= body_b->get_scale();
	}
	_build(frame_a, frame_b);
}

constexpr double PIN_DEFAULTS[] = { 0.3, 1.0, 0.0 };

Box3DPinJoint3D::Box3DPinJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Vector3 &p_local_a, const Vector3 &p_local_b) :
		Box3DJoint3D(p_old_joint, p_body_a, p_body_b, Transform3D(Basis(), p_local_a), Transform3D(Basis(), p_local_b)) {
	rebuild();
}

void Box3DPinJoint3D::_build(const Transform3D &p_frame_a, const Transform3D &p_frame_b) {
	_add_ball(p_frame_a, p_frame_b);
}

void Box3DPinJoint3D::set_local_a(const Vector3 &p_local_a) {
	local_ref_a.origin = p_local_a;
	_changed();
}

void Box3DPinJoint3D::set_local_b(const Vector3 &p_local_b) {
	local_ref_b.origin = p_local_b;
	_changed();
}

double Box3DPinJoint3D::get_param(PS3DE::PinJointParam p_param) const {
	ERR_FAIL_INDEX_V((int)p_param, (int)std_size(PIN_DEFAULTS), 0.0);
	return PIN_DEFAULTS[p_param];
}

void Box3DPinJoint3D::set_param(PS3DE::PinJointParam p_param, double p_value) {
	ERR_FAIL_INDEX((int)p_param, (int)std_size(PIN_DEFAULTS));
	if (!Math::is_equal_approx(p_value, PIN_DEFAULTS[p_param])) {
		_warn_unsupported("Pin joint bias, damping and impulse clamp are");
	}
}

Box3DHingeJoint3D::Box3DHingeJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Transform3D &p_local_ref_a, const Transform3D &p_local_ref_b) :
		Box3DJoint3D(p_old_joint, p_body_a, p_body_b, p_local_ref_a, p_local_ref_b) {
	rebuild();
}

void Box3DHingeJoint3D::_build(const Transform3D &p_frame_a, const Transform3D &p_frame_b) {
	// Godot's angles are clockwise.
	Transform3D frame_a = z_to_x(p_frame_a);
	const Transform3D frame_b = z_to_x(p_frame_b);
	double limit = -1.0;
	if (limit_enabled && limit_lower <= limit_upper) {
		limit = (limit_upper - limit_lower) / 2.0;
		frame_a.basis = frame_a.basis * Basis(Vector3(1, 0, 0), -(limit_lower + limit_upper) / 2.0);
	}

	if (limit == 0.0) {
		_add_weld(frame_a, frame_b);
	} else {
		_add_hinge(frame_a, frame_b, limit, motor_enabled, -motor_target_velocity, motor_max_impulse / estimate_physics_step());
	}
}

double Box3DHingeJoint3D::get_param(PS3DE::HingeJointParam p_param) const {
	switch (p_param) {
		case PS3DE::HINGE_JOINT_LIMIT_UPPER: {
			return limit_upper;
		}
		case PS3DE::HINGE_JOINT_LIMIT_LOWER: {
			return limit_lower;
		}
		case PS3DE::HINGE_JOINT_MOTOR_TARGET_VELOCITY: {
			return motor_target_velocity;
		}
		case PS3DE::HINGE_JOINT_MOTOR_MAX_IMPULSE: {
			return motor_max_impulse;
		}
		case PS3DE::HINGE_JOINT_BIAS:
		case PS3DE::HINGE_JOINT_LIMIT_BIAS: {
			return 0.3;
		}
		case PS3DE::HINGE_JOINT_LIMIT_SOFTNESS: {
			return 0.9;
		}
		case PS3DE::HINGE_JOINT_LIMIT_RELAXATION: {
			return 1.0;
		}
		default: {
			ERR_FAIL_V_MSG(0.0, vformat("Unhandled hinge joint parameter: '%d'. This should not happen. Please report this.", p_param));
		}
	}
}

void Box3DHingeJoint3D::set_param(PS3DE::HingeJointParam p_param, double p_value) {
	switch (p_param) {
		case PS3DE::HINGE_JOINT_LIMIT_UPPER: {
			limit_upper = p_value;
		} break;
		case PS3DE::HINGE_JOINT_LIMIT_LOWER: {
			limit_lower = p_value;
		} break;
		case PS3DE::HINGE_JOINT_MOTOR_TARGET_VELOCITY: {
			motor_target_velocity = p_value;
		} break;
		case PS3DE::HINGE_JOINT_MOTOR_MAX_IMPULSE: {
			motor_max_impulse = p_value;
		} break;
		default: {
			if (!Math::is_equal_approx(p_value, get_param(p_param))) {
				_warn_unsupported("Hinge joint bias, softness and relaxation are");
			}
			return;
		}
	}
	_changed();
}

bool Box3DHingeJoint3D::get_flag(PS3DE::HingeJointFlag p_flag) const {
	switch (p_flag) {
		case PS3DE::HINGE_JOINT_FLAG_USE_LIMIT: {
			return limit_enabled;
		}
		case PS3DE::HINGE_JOINT_FLAG_ENABLE_MOTOR: {
			return motor_enabled;
		}
		default: {
			ERR_FAIL_V_MSG(false, vformat("Unhandled hinge joint flag: '%d'. This should not happen. Please report this.", p_flag));
		}
	}
}

void Box3DHingeJoint3D::set_flag(PS3DE::HingeJointFlag p_flag, bool p_enabled) {
	switch (p_flag) {
		case PS3DE::HINGE_JOINT_FLAG_USE_LIMIT: {
			limit_enabled = p_enabled;
		} break;
		case PS3DE::HINGE_JOINT_FLAG_ENABLE_MOTOR: {
			motor_enabled = p_enabled;
		} break;
		default: {
			ERR_FAIL_MSG(vformat("Unhandled hinge joint flag: '%d'. This should not happen. Please report this.", p_flag));
		}
	}
	_changed();
}

Box3DSliderJoint3D::Box3DSliderJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Transform3D &p_local_ref_a, const Transform3D &p_local_ref_b) :
		Box3DJoint3D(p_old_joint, p_body_a, p_body_b, p_local_ref_a, p_local_ref_b) {
	rebuild();
}

void Box3DSliderJoint3D::_build(const Transform3D &p_frame_a, const Transform3D &p_frame_b) {
	if (limit_lower > limit_upper) {
		_add_slider(p_frame_a, p_frame_b, -1.0, false, 0.0, 0.0);
		return;
	}

	const Transform3D frame_a = p_frame_a.translated_local(Vector3((limit_lower + limit_upper) / 2.0, 0, 0));
	if (limit_lower == limit_upper) {
		_add_weld(frame_a, p_frame_b);
	} else {
		_add_slider(frame_a, p_frame_b, (limit_upper - limit_lower) / 2.0, false, 0.0, 0.0);
	}
}

double Box3DSliderJoint3D::get_param(PS3DE::SliderJointParam p_param) const {
	switch (p_param) {
		case PS3DE::SLIDER_JOINT_LINEAR_LIMIT_UPPER: {
			return limit_upper;
		}
		case PS3DE::SLIDER_JOINT_LINEAR_LIMIT_LOWER: {
			return limit_lower;
		}
		case PS3DE::SLIDER_JOINT_LINEAR_LIMIT_SOFTNESS:
		case PS3DE::SLIDER_JOINT_LINEAR_LIMIT_DAMPING:
		case PS3DE::SLIDER_JOINT_LINEAR_MOTION_SOFTNESS:
		case PS3DE::SLIDER_JOINT_LINEAR_ORTHOGONAL_SOFTNESS:
		case PS3DE::SLIDER_JOINT_LINEAR_ORTHOGONAL_DAMPING:
		case PS3DE::SLIDER_JOINT_ANGULAR_LIMIT_SOFTNESS:
		case PS3DE::SLIDER_JOINT_ANGULAR_MOTION_SOFTNESS:
		case PS3DE::SLIDER_JOINT_ANGULAR_MOTION_DAMPING:
		case PS3DE::SLIDER_JOINT_ANGULAR_ORTHOGONAL_SOFTNESS:
		case PS3DE::SLIDER_JOINT_ANGULAR_ORTHOGONAL_DAMPING: {
			return 1.0;
		}
		case PS3DE::SLIDER_JOINT_LINEAR_LIMIT_RESTITUTION:
		case PS3DE::SLIDER_JOINT_LINEAR_MOTION_RESTITUTION:
		case PS3DE::SLIDER_JOINT_LINEAR_ORTHOGONAL_RESTITUTION:
		case PS3DE::SLIDER_JOINT_ANGULAR_LIMIT_RESTITUTION:
		case PS3DE::SLIDER_JOINT_ANGULAR_MOTION_RESTITUTION:
		case PS3DE::SLIDER_JOINT_ANGULAR_ORTHOGONAL_RESTITUTION: {
			return 0.7;
		}
		case PS3DE::SLIDER_JOINT_LINEAR_MOTION_DAMPING:
		case PS3DE::SLIDER_JOINT_ANGULAR_LIMIT_UPPER:
		case PS3DE::SLIDER_JOINT_ANGULAR_LIMIT_LOWER:
		case PS3DE::SLIDER_JOINT_ANGULAR_LIMIT_DAMPING: {
			return 0.0;
		}
		default: {
			ERR_FAIL_V_MSG(0.0, vformat("Unhandled slider joint parameter: '%d'. This should not happen. Please report this.", p_param));
		}
	}
}

void Box3DSliderJoint3D::set_param(PS3DE::SliderJointParam p_param, double p_value) {
	switch (p_param) {
		case PS3DE::SLIDER_JOINT_LINEAR_LIMIT_UPPER: {
			limit_upper = p_value;
		} break;
		case PS3DE::SLIDER_JOINT_LINEAR_LIMIT_LOWER: {
			limit_lower = p_value;
		} break;
		default: {
			if (!Math::is_equal_approx(p_value, get_param(p_param))) {
				_warn_unsupported("Slider joint angular limits, softness, restitution and damping are");
			}
			return;
		}
	}
	_changed();
}

Box3DConeTwistJoint3D::Box3DConeTwistJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Transform3D &p_local_ref_a, const Transform3D &p_local_ref_b) :
		Box3DJoint3D(p_old_joint, p_body_a, p_body_b, p_local_ref_a, p_local_ref_b) {
	rebuild();
}

void Box3DConeTwistJoint3D::_build(const Transform3D &p_frame_a, const Transform3D &p_frame_b) {
	_add_cone_twist(p_frame_a, p_frame_b, swing_span, twist_span);
}

double Box3DConeTwistJoint3D::get_param(PS3DE::ConeTwistJointParam p_param) const {
	switch (p_param) {
		case PS3DE::CONE_TWIST_JOINT_SWING_SPAN: {
			return swing_span;
		}
		case PS3DE::CONE_TWIST_JOINT_TWIST_SPAN: {
			return twist_span;
		}
		case PS3DE::CONE_TWIST_JOINT_BIAS: {
			return 0.3;
		}
		case PS3DE::CONE_TWIST_JOINT_SOFTNESS: {
			return 0.8;
		}
		case PS3DE::CONE_TWIST_JOINT_RELAXATION: {
			return 1.0;
		}
		default: {
			ERR_FAIL_V_MSG(0.0, vformat("Unhandled cone twist joint parameter: '%d'. This should not happen. Please report this.", p_param));
		}
	}
}

void Box3DConeTwistJoint3D::set_param(PS3DE::ConeTwistJointParam p_param, double p_value) {
	switch (p_param) {
		case PS3DE::CONE_TWIST_JOINT_SWING_SPAN: {
			swing_span = p_value;
		} break;
		case PS3DE::CONE_TWIST_JOINT_TWIST_SPAN: {
			twist_span = p_value;
		} break;
		default: {
			if (!Math::is_equal_approx(p_value, get_param(p_param))) {
				_warn_unsupported("Cone twist joint bias, softness and relaxation are");
			}
			return;
		}
	}
	_changed();
}

Box3DGeneric6DOFJoint3D::Box3DGeneric6DOFJoint3D(const Box3DJoint3D &p_old_joint, Box3DBody3D *p_body_a, Box3DBody3D *p_body_b, const Transform3D &p_local_ref_a, const Transform3D &p_local_ref_b) :
		Box3DJoint3D(p_old_joint, p_body_a, p_body_b, p_local_ref_a, p_local_ref_b) {
	for (double (&axis_params)[PS3DE::G6DOF_JOINT_MAX] : params) {
		axis_params[PS3DE::G6DOF_JOINT_LINEAR_LIMIT_SOFTNESS] = 0.7;
		axis_params[PS3DE::G6DOF_JOINT_LINEAR_RESTITUTION] = 0.5;
		axis_params[PS3DE::G6DOF_JOINT_LINEAR_DAMPING] = 1.0;
		axis_params[PS3DE::G6DOF_JOINT_ANGULAR_LIMIT_SOFTNESS] = 0.5;
		axis_params[PS3DE::G6DOF_JOINT_ANGULAR_DAMPING] = 1.0;
		axis_params[PS3DE::G6DOF_JOINT_ANGULAR_ERP] = 0.5;
		axis_params[PS3DE::G6DOF_JOINT_LINEAR_MOTOR_FORCE_LIMIT] = FLT_MAX;
		axis_params[PS3DE::G6DOF_JOINT_ANGULAR_MOTOR_FORCE_LIMIT] = FLT_MAX;
		axis_params[PS3DE::G6DOF_JOINT_LINEAR_DRIVE_FORCE_LIMIT] = FLT_MAX;
		axis_params[PS3DE::G6DOF_JOINT_ANGULAR_DRIVE_TORQUE_LIMIT] = FLT_MAX;
	}
	rebuild();
}

void Box3DGeneric6DOFJoint3D::_build(const Transform3D &p_frame_a, const Transform3D &p_frame_b) {
	// Which way each axis can move, with the limits around the middle.
	struct Motion {
		double limits[3] = { -1.0, -1.0, -1.0 };
		bool locked[3] = {};
		Vector3 middle;
		int locked_count = 0;
		int limited_count = 0;
		int unlocked_axis = 0;
		bool has_motor = false;

		void set_axis(int p_axis, bool p_enabled, double p_lower, double p_upper) {
			if (!p_enabled || p_lower > p_upper) {
				unlocked_axis = p_axis;
				return;
			}
			limits[p_axis] = (p_upper - p_lower) / 2.0;
			middle[p_axis] = (p_lower + p_upper) / 2.0;
			locked[p_axis] = p_lower == p_upper;
			if (locked[p_axis]) {
				locked_count++;
			} else {
				limited_count++;
				unlocked_axis = p_axis;
			}
		}
	};

	Motion linear;
	Motion angular;
	for (int i = 0; i < 3; i++) {
		linear.set_axis(i, flags[i][PS3DE::G6DOF_JOINT_FLAG_ENABLE_LINEAR_LIMIT], params[i][PS3DE::G6DOF_JOINT_LINEAR_LOWER_LIMIT], params[i][PS3DE::G6DOF_JOINT_LINEAR_UPPER_LIMIT]);
		angular.set_axis(i, flags[i][PS3DE::G6DOF_JOINT_FLAG_ENABLE_ANGULAR_LIMIT], params[i][PS3DE::G6DOF_JOINT_ANGULAR_LOWER_LIMIT], params[i][PS3DE::G6DOF_JOINT_ANGULAR_UPPER_LIMIT]);
		linear.has_motor = linear.has_motor || flags[i][PS3DE::G6DOF_JOINT_FLAG_ENABLE_LINEAR_MOTOR];
		angular.has_motor = angular.has_motor || flags[i][PS3DE::G6DOF_JOINT_FLAG_ENABLE_ANGULAR_MOTOR];
	}

	// Turning B instead of A leaves the linear axes alone. Godot's angles are clockwise.
	const Transform3D frame_a = p_frame_a.translated_local(linear.middle);
	const Transform3D frame_b = Transform3D(p_frame_b.basis * Basis::from_euler(-angular.middle, EulerOrder::ZYX).transposed(), p_frame_b.origin);

	const int linear_axis = linear.unlocked_axis;
	const int angular_axis = angular.unlocked_axis;

	if (linear.locked_count == 3 && angular.locked_count == 3) {
		_add_weld(frame_a, frame_b);
		return;
	}

	if (linear.locked_count == 3 && angular.locked_count == 2) {
		const double *axis_params = params[angular_axis];
		_add_hinge(with_axis_first(frame_a, angular_axis), with_axis_first(frame_b, angular_axis), angular.limits[angular_axis],
				flags[angular_axis][PS3DE::G6DOF_JOINT_FLAG_ENABLE_ANGULAR_MOTOR], -axis_params[PS3DE::G6DOF_JOINT_ANGULAR_MOTOR_TARGET_VELOCITY], axis_params[PS3DE::G6DOF_JOINT_ANGULAR_MOTOR_FORCE_LIMIT]);
		return;
	}

	if (linear.locked_count == 2 && angular.locked_count == 3) {
		const double *axis_params = params[linear_axis];
		_add_slider(with_axis_first(frame_a, linear_axis), with_axis_first(frame_b, linear_axis), linear.limits[linear_axis],
				flags[linear_axis][PS3DE::G6DOF_JOINT_FLAG_ENABLE_LINEAR_MOTOR], axis_params[PS3DE::G6DOF_JOINT_LINEAR_MOTOR_TARGET_VELOCITY], axis_params[PS3DE::G6DOF_JOINT_LINEAR_MOTOR_FORCE_LIMIT]);
		return;
	}

	if (linear.has_motor || angular.has_motor) {
		_warn_unsupported("Motors on 6DOF joints that aren't a hinge or a slider are");
	}

	if (linear.locked_count == 3) {
		int twist_axis = Vector3::AXIS_X;
		for (int i = 0; i < 3; i++) {
			if (angular.locked[i]) {
				twist_axis = i;
			}
		}

		const double swing_limit_a = angular.limits[(twist_axis + 1) % 3];
		const double swing_limit_b = angular.limits[(twist_axis + 2) % 3];
		double swing_limit = -1.0;
		if (swing_limit_a >= 0.0 && swing_limit_b >= 0.0) {
			swing_limit = MAX(swing_limit_a, swing_limit_b);
		} else if (swing_limit_a >= 0.0 || swing_limit_b >= 0.0) {
			_warn_unsupported("6DOF joints that swing freely about one axis but not the other are");
		}
		_add_cone_twist(with_axis_first(frame_a, twist_axis), with_axis_first(frame_b, twist_axis), swing_limit, angular.limits[twist_axis]);
		return;
	}

	if (linear.locked_count > 0) {
		_add_linear_lock(frame_a, frame_b, linear.locked);
	}
	if (linear.locked_count + linear.limited_count == 3) {
		_add_rope(frame_a, frame_b, MAX(linear.limits[0], MAX(linear.limits[1], linear.limits[2])));
	} else if (linear.limited_count > 0) {
		_warn_unsupported("6DOF joints with both linear limits and free linear axes are");
	}

	if (angular.locked_count == 3) {
		_add_swing_lock(frame_a, frame_b);
		_add_swing_lock(with_axis_first(frame_a, Vector3::AXIS_Y), with_axis_first(frame_b, Vector3::AXIS_Y));
	} else if (angular.locked_count == 2) {
		_add_swing_lock(with_axis_first(frame_a, angular_axis), with_axis_first(frame_b, angular_axis));
	}
	if (angular.limited_count > 0 || angular.locked_count == 1) {
		_warn_unsupported("6DOF joints with both linear motion and angular limits are");
	}
}

double Box3DGeneric6DOFJoint3D::get_param(Vector3::Axis p_axis, PS3DE::G6DOFJointAxisParam p_param) const {
	ERR_FAIL_INDEX_V((int)p_axis, 3, 0.0);
	ERR_FAIL_INDEX_V((int)p_param, (int)PS3DE::G6DOF_JOINT_MAX, 0.0);
	return params[p_axis][p_param];
}

void Box3DGeneric6DOFJoint3D::set_param(Vector3::Axis p_axis, PS3DE::G6DOFJointAxisParam p_param, double p_value) {
	ERR_FAIL_INDEX((int)p_axis, 3);
	ERR_FAIL_INDEX((int)p_param, (int)PS3DE::G6DOF_JOINT_MAX);
	params[p_axis][p_param] = p_value;
	_changed();
}

bool Box3DGeneric6DOFJoint3D::get_flag(Vector3::Axis p_axis, PS3DE::G6DOFJointAxisFlag p_flag) const {
	ERR_FAIL_INDEX_V((int)p_axis, 3, false);
	ERR_FAIL_INDEX_V((int)p_flag, (int)PS3DE::G6DOF_JOINT_FLAG_MAX, false);
	return flags[p_axis][p_flag];
}

void Box3DGeneric6DOFJoint3D::set_flag(Vector3::Axis p_axis, PS3DE::G6DOFJointAxisFlag p_flag, bool p_enabled) {
	ERR_FAIL_INDEX((int)p_axis, 3);
	ERR_FAIL_INDEX((int)p_flag, (int)PS3DE::G6DOF_JOINT_FLAG_MAX);
	if (p_enabled && (p_flag == PS3DE::G6DOF_JOINT_FLAG_ENABLE_LINEAR_SPRING || p_flag == PS3DE::G6DOF_JOINT_FLAG_ENABLE_ANGULAR_SPRING)) {
		_warn_unsupported("6DOF joint springs are");
	}
	flags[p_axis][p_flag] = p_enabled;
	_changed();
}

void Box3DGeneric6DOFJoint3D::set_angular_target_rotation(const Quaternion &p_target_rotation) {
	angular_target_rotation = p_target_rotation;
	_warn_unsupported("6DOF joint springs are");
}
