/**************************************************************************/
/*  box3d_area_3d.cpp                                                     */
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

#include "box3d_area_3d.h"

#include "box3d_body_3d.h"
#include "box3d_space_3d.h"

Box3DArea3D::Box3DArea3D() :
		Box3DCollisionObject3D(OBJECT_TYPE_AREA) {
}

b3BodyDef Box3DArea3D::_make_body_def() const {
	return b3DefaultBodyDef();
}

b3ShapeDef Box3DArea3D::_make_shape_def() const {
	// The sensors are only there for queries. Their events would neither include static bodies nor other areas.
	b3ShapeDef def = b3DefaultShapeDef();
	def.filter = _make_filter();
	def.isSensor = true;
	def.enableSensorEvents = false;
	def.updateBodyMass = false;
	return def;
}

void Box3DArea3D::_space_changing() {
	_set_affected_bodies(LocalVector<Box3DBody3D *>());
	body_overlaps.clear();
	area_overlaps.clear();
	reported_body_overlaps.clear();
	reported_area_overlaps.clear();
	space->remove_area(this);
}

void Box3DArea3D::_space_changed() {
	space->add_area(this);
}

bool Box3DArea3D::_has_overrides() const {
	return gravity_mode != PS3DE::AREA_SPACE_OVERRIDE_DISABLED || linear_damp_mode != PS3DE::AREA_SPACE_OVERRIDE_DISABLED || angular_damp_mode != PS3DE::AREA_SPACE_OVERRIDE_DISABLED;
}

void Box3DArea3D::_set_affected_bodies(const LocalVector<Box3DBody3D *> &p_bodies) {
	const LocalVector<Box3DBody3D *> previous_bodies(affected_bodies);
	affected_bodies = p_bodies;
	for (Box3DBody3D *body : previous_bodies) {
		if (!affected_bodies.has(body)) {
			body->remove_area(this);
		}
	}
	for (Box3DBody3D *body : affected_bodies) {
		if (!previous_bodies.has(body)) {
			body->add_area(this);
		}
	}
}

void Box3DArea3D::_environment_changed() {
	if (is_default_area()) {
		space->default_area_changed();
		return;
	}
	for (Box3DBody3D *body : affected_bodies) {
		body->areas_changed();
	}
}

bool Box3DArea3D::is_default_area() const {
	return space != nullptr && space->get_default_area() == this;
}

void Box3DArea3D::set_transform(Transform3D p_transform) {
	_set_scale_from(p_transform);

	if (!in_space()) {
		detached_transform = p_transform;
		return;
	}

	const b3WorldTransform transform = to_box3d_world(p_transform);
	b3Body_SetTransform(body_id, transform.p, transform.q);
	if (point_gravity) {
		_environment_changed();
	}
}

Variant Box3DArea3D::get_param(PS3DE::AreaParameter p_param) const {
	switch (p_param) {
		case PS3DE::AREA_PARAM_GRAVITY_OVERRIDE_MODE: {
			return gravity_mode;
		}
		case PS3DE::AREA_PARAM_GRAVITY: {
			return gravity;
		}
		case PS3DE::AREA_PARAM_GRAVITY_VECTOR: {
			return gravity_vector;
		}
		case PS3DE::AREA_PARAM_GRAVITY_IS_POINT: {
			return point_gravity;
		}
		case PS3DE::AREA_PARAM_GRAVITY_POINT_UNIT_DISTANCE: {
			return point_gravity_distance;
		}
		case PS3DE::AREA_PARAM_LINEAR_DAMP_OVERRIDE_MODE: {
			return linear_damp_mode;
		}
		case PS3DE::AREA_PARAM_LINEAR_DAMP: {
			return linear_damp;
		}
		case PS3DE::AREA_PARAM_ANGULAR_DAMP_OVERRIDE_MODE: {
			return angular_damp_mode;
		}
		case PS3DE::AREA_PARAM_ANGULAR_DAMP: {
			return angular_damp;
		}
		case PS3DE::AREA_PARAM_PRIORITY: {
			return priority;
		}
		case PS3DE::AREA_PARAM_WIND_FORCE_MAGNITUDE: {
			return wind_pressure;
		}
		case PS3DE::AREA_PARAM_WIND_SOURCE: {
			return wind_source;
		}
		case PS3DE::AREA_PARAM_WIND_DIRECTION: {
			return wind_direction;
		}
		case PS3DE::AREA_PARAM_WIND_ATTENUATION_FACTOR: {
			return wind_attenuation_factor;
		}
		default: {
			ERR_FAIL_V_MSG(Variant(), vformat("Unhandled area parameter: '%d'. This should not happen. Please report this.", p_param));
		}
	}
}

void Box3DArea3D::set_param(PS3DE::AreaParameter p_param, const Variant &p_value) {
	switch (p_param) {
		case PS3DE::AREA_PARAM_GRAVITY_OVERRIDE_MODE: {
			gravity_mode = (OverrideMode)(int)p_value;
		} break;
		case PS3DE::AREA_PARAM_GRAVITY: {
			gravity = p_value;
		} break;
		case PS3DE::AREA_PARAM_GRAVITY_VECTOR: {
			gravity_vector = p_value;
		} break;
		case PS3DE::AREA_PARAM_GRAVITY_IS_POINT: {
			point_gravity = p_value;
		} break;
		case PS3DE::AREA_PARAM_GRAVITY_POINT_UNIT_DISTANCE: {
			point_gravity_distance = p_value;
		} break;
		case PS3DE::AREA_PARAM_LINEAR_DAMP_OVERRIDE_MODE: {
			linear_damp_mode = (OverrideMode)(int)p_value;
		} break;
		case PS3DE::AREA_PARAM_LINEAR_DAMP: {
			linear_damp = p_value;
		} break;
		case PS3DE::AREA_PARAM_ANGULAR_DAMP_OVERRIDE_MODE: {
			angular_damp_mode = (OverrideMode)(int)p_value;
		} break;
		case PS3DE::AREA_PARAM_ANGULAR_DAMP: {
			angular_damp = p_value;
		} break;
		case PS3DE::AREA_PARAM_PRIORITY: {
			const float new_priority = p_value;
			if (new_priority != priority) {
				// Bodies keep their areas sorted by priority.
				const LocalVector<Box3DBody3D *> bodies(affected_bodies);
				_set_affected_bodies(LocalVector<Box3DBody3D *>());
				priority = new_priority;
				_set_affected_bodies(bodies);
			}
		} break;
		case PS3DE::AREA_PARAM_WIND_FORCE_MAGNITUDE: {
			wind_pressure = p_value;
		} break;
		case PS3DE::AREA_PARAM_WIND_SOURCE: {
			wind_source = p_value;
		} break;
		case PS3DE::AREA_PARAM_WIND_DIRECTION: {
			wind_direction = p_value;
		} break;
		case PS3DE::AREA_PARAM_WIND_ATTENUATION_FACTOR: {
			wind_attenuation_factor = p_value;
		} break;
		default: {
			ERR_FAIL_MSG(vformat("Unhandled area parameter: '%d'. This should not happen. Please report this.", p_param));
		} break;
	}

	_environment_changed();
}

void Box3DArea3D::set_body_monitor_callback(const Callable &p_callback) {
	if (p_callback != body_monitor_callback) {
		body_monitor_callback = p_callback;
		reported_body_overlaps.clear();
	}
}

void Box3DArea3D::set_area_monitor_callback(const Callable &p_callback) {
	if (p_callback != area_monitor_callback) {
		area_monitor_callback = p_callback;
		reported_area_overlaps.clear();
	}
}

Vector3 Box3DArea3D::compute_gravity(const Vector3 &p_position) const {
	if (!point_gravity) {
		return gravity_vector * gravity;
	}

	const Vector3 to_point = get_transform_scaled().xform(gravity_vector) - p_position;
	const real_t distance_sq = MAX(to_point.length_squared(), (real_t)CMP_EPSILON);
	const Vector3 direction = to_point / Math::sqrt(distance_sq);

	if (point_gravity_distance == 0.0f) {
		return direction * gravity;
	}

	return direction * (gravity * point_gravity_distance * point_gravity_distance / distance_sq);
}

void Box3DArea3D::update_overlaps() {
	const bool monitors_bodies = !body_monitor_callback.is_null();
	const bool monitors_areas = !area_monitor_callback.is_null();
	const bool has_overrides = _has_overrides();

	body_overlaps.clear();
	area_overlaps.clear();
	LocalVector<Box3DBody3D *> bodies;

	if (monitors_bodies || monitors_areas || has_overrides) {
		const b3WorldTransform transform = get_box3d_transform();
		LocalVector<Box3DShapeInstance *> candidates;

		for (const Box3DShapeInstance *instance : shapes) {
			if (!instance->geometry.is_valid()) {
				continue;
			}

			candidates.clear();
			space->query_aabb(Box3DNarrowPhase::get_aabb(instance->geometry, transform, 0.0f), collision_mask, candidates);

			for (const Box3DShapeInstance *candidate : candidates) {
				Box3DCollisionObject3D *object = candidate->object;
				if (object == this) {
					continue;
				}
				if (object->is_area() && (!monitors_areas || !object->as_area()->is_monitorable())) {
					continue;
				}
				if (!Box3DNarrowPhase::overlap(instance->geometry, transform, candidate->geometry, object->get_box3d_transform())) {
					continue;
				}

				const Overlap overlap{ object->get_rid(), candidate->index, instance->index };
				if (object->is_area()) {
					area_overlaps.insert(overlap, object->get_instance_id());
				} else {
					body_overlaps.insert(overlap, object->get_instance_id());
					Box3DBody3D *body = object->as_body();
					if (has_overrides && !body->is_static() && !bodies.has(body)) {
						bodies.push_back(body);
					}
				}
			}
		}
	}

	_set_affected_bodies(bodies);
}

void Box3DArea3D::object_removed(Box3DCollisionObject3D *p_object) {
	// No need to tell the body, as it's leaving the space.
	if (p_object->is_body()) {
		affected_bodies.erase(p_object->as_body());
	}

	Overlaps &overlaps = p_object->is_body() ? body_overlaps : area_overlaps;
	LocalVector<Overlap> removed;
	for (const KeyValue<Overlap, ObjectID> &E : overlaps) {
		if (E.key.rid == p_object->get_rid()) {
			removed.push_back(E.key);
		}
	}
	for (const Overlap &overlap : removed) {
		overlaps.erase(overlap);
	}
}

void Box3DArea3D::_report_event(Callable &r_callback, PS3DE::AreaBodyStatus p_status, const Overlap &p_overlap, ObjectID p_instance_id) {
	if (r_callback.is_null()) {
		return;
	}

	const Variant arg1 = p_status;
	const Variant arg2 = p_overlap.rid;
	const Variant arg3 = p_instance_id;
	const Variant arg4 = p_overlap.other_shape;
	const Variant arg5 = p_overlap.self_shape;
	const Variant *args[5] = { &arg1, &arg2, &arg3, &arg4, &arg5 };

	// The callback may replace itself.
	const Callable callback = r_callback;
	Callable::CallError ce;
	Variant ret;
	callback.callp(args, 5, ret, ce);

	if (unlikely(ce.error != Callable::CallError::CALL_OK)) {
		if (ce.error == Callable::CallError::CALL_ERROR_INSTANCE_IS_NULL) {
			// The object is gone. Godot Physics silently skips these too.
			r_callback = Callable();
		} else {
			ERR_PRINT_ONCE(vformat("Failed to call area monitor callback for '%s'. It returned the following error: '%s'.", to_string(), Variant::get_callable_error_text(callback, args, 5, ce)));
		}
	}
}

void Box3DArea3D::_flush_events(const Overlaps &p_overlaps, Overlaps &r_reported_overlaps, Callable &r_callback) {
	if (r_callback.is_null()) {
		return;
	}

	// The callbacks may change the overlaps, so gather the events first.
	LocalVector<KeyValue<Overlap, ObjectID>> removed;
	LocalVector<KeyValue<Overlap, ObjectID>> added;

	for (const KeyValue<Overlap, ObjectID> &E : r_reported_overlaps) {
		if (!p_overlaps.has(E.key)) {
			removed.push_back(E);
		}
	}
	for (const KeyValue<Overlap, ObjectID> &E : p_overlaps) {
		if (!r_reported_overlaps.has(E.key)) {
			added.push_back(E);
		}
	}

	if (removed.is_empty() && added.is_empty()) {
		return;
	}
	r_reported_overlaps = p_overlaps;

	for (const KeyValue<Overlap, ObjectID> &E : added) {
		_report_event(r_callback, PS3DE::AREA_BODY_ADDED, E.key, E.value);
	}
	for (const KeyValue<Overlap, ObjectID> &E : removed) {
		_report_event(r_callback, PS3DE::AREA_BODY_REMOVED, E.key, E.value);
	}
}

void Box3DArea3D::call_queries() {
	_flush_events(body_overlaps, reported_body_overlaps, body_monitor_callback);
	_flush_events(area_overlaps, reported_area_overlaps, area_monitor_callback);
}
