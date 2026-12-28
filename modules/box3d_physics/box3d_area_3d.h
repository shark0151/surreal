/**************************************************************************/
/*  box3d_area_3d.h                                                       */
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

#include "core/templates/hash_map.h"
#include "core/variant/callable.h"
#include "servers/physics_3d/physics_server_3d_enums.h"

class Box3DArea3D final : public Box3DCollisionObject3D {
public:
	typedef PS3DE::AreaSpaceOverrideMode OverrideMode;

private:
	struct Overlap {
		RID rid;
		int other_shape = 0;
		int self_shape = 0;

		bool operator==(const Overlap &p_other) const { return rid == p_other.rid && other_shape == p_other.other_shape && self_shape == p_other.self_shape; }

		uint32_t hash() const {
			uint32_t h = hash_one_uint64(rid.get_id());
			h = hash_murmur3_one_32(other_shape, h);
			h = hash_murmur3_one_32(self_shape, h);
			return hash_fmix32(h);
		}
	};

	typedef HashMap<Overlap, ObjectID> Overlaps;

	Overlaps body_overlaps;
	Overlaps area_overlaps;

	// What the callbacks have been told about so far.
	Overlaps reported_body_overlaps;
	Overlaps reported_area_overlaps;

	// The bodies that this area affects the gravity or damping of.
	LocalVector<Box3DBody3D *> affected_bodies;

	Callable body_monitor_callback;
	Callable area_monitor_callback;

	Vector3 gravity_vector = Vector3(0, -1, 0);
	Vector3 wind_source;
	Vector3 wind_direction;

	float gravity = 9.8f;
	float point_gravity_distance = 0.0f;
	float linear_damp = 0.1f;
	float angular_damp = 0.1f;
	float priority = 0.0f;
	float wind_pressure = 0.0f;
	float wind_attenuation_factor = 0.0f;

	OverrideMode gravity_mode = PS3DE::AREA_SPACE_OVERRIDE_DISABLED;
	OverrideMode linear_damp_mode = PS3DE::AREA_SPACE_OVERRIDE_DISABLED;
	OverrideMode angular_damp_mode = PS3DE::AREA_SPACE_OVERRIDE_DISABLED;

	bool monitorable = false;
	bool point_gravity = false;

	virtual b3BodyDef _make_body_def() const override;
	virtual b3ShapeDef _make_shape_def() const override;

	virtual void _space_changing() override;
	virtual void _space_changed() override;

	bool _has_overrides() const;
	void _set_affected_bodies(const LocalVector<Box3DBody3D *> &p_bodies);
	void _environment_changed();

	void _flush_events(const Overlaps &p_overlaps, Overlaps &r_reported_overlaps, Callable &r_callback);
	void _report_event(Callable &r_callback, PS3DE::AreaBodyStatus p_status, const Overlap &p_overlap, ObjectID p_instance_id);

public:
	Box3DArea3D();

	bool is_default_area() const;

	void set_transform(Transform3D p_transform);

	Variant get_param(PS3DE::AreaParameter p_param) const;
	void set_param(PS3DE::AreaParameter p_param, const Variant &p_value);

	void set_body_monitor_callback(const Callable &p_callback);
	void set_area_monitor_callback(const Callable &p_callback);

	bool is_monitorable() const { return monitorable; }
	void set_monitorable(bool p_monitorable) { monitorable = p_monitorable; }

	OverrideMode get_gravity_mode() const { return gravity_mode; }
	OverrideMode get_linear_damp_mode() const { return linear_damp_mode; }
	OverrideMode get_angular_damp_mode() const { return angular_damp_mode; }

	bool is_point_gravity() const { return point_gravity; }
	float get_linear_damp() const { return linear_damp; }
	float get_angular_damp() const { return angular_damp; }
	float get_priority() const { return priority; }

	Vector3 compute_gravity(const Vector3 &p_position) const;

	virtual Vector3 get_velocity_at_position(const Vector3 &p_position) const override { return Vector3(); }

	// Finds out what's inside of the area.
	void update_overlaps();
	void object_removed(Box3DCollisionObject3D *p_object);

	void call_queries();

	// Returns true if no other area can change the value anymore.
	template <typename TValue>
	static bool apply_override(TValue &r_value, OverrideMode p_mode, const TValue &p_area_value) {
		switch (p_mode) {
			case PS3DE::AREA_SPACE_OVERRIDE_COMBINE: {
				r_value += p_area_value;
				return false;
			}
			case PS3DE::AREA_SPACE_OVERRIDE_COMBINE_REPLACE: {
				r_value += p_area_value;
				return true;
			}
			case PS3DE::AREA_SPACE_OVERRIDE_REPLACE: {
				r_value = p_area_value;
				return true;
			}
			case PS3DE::AREA_SPACE_OVERRIDE_REPLACE_COMBINE: {
				r_value = p_area_value;
				return false;
			}
			default: {
				return false;
			}
		}
	}
};
