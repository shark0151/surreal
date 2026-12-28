/**************************************************************************/
/*  box3d_shape_3d.h                                                      */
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

#include "box3d_geometry.h"

#include "core/templates/hash_map.h"
#include "core/templates/rid.h"
#include "core/variant/variant.h"
#include "servers/physics_3d/physics_server_3d_enums.h"

class Box3DCollisionObject3D;

class Box3DShape3D {
	RID rid;
	PS3DE::ShapeType type = PS3DE::SHAPE_CUSTOM;

	HashMap<Box3DCollisionObject3D *, int> ref_counts_by_owner;

	float margin = 0.04f;
	float solver_bias = 0.0f;

	Vector3 half_extents;
	float radius = 0.0f;
	float height = 0.0f;
	Plane plane;
	PackedVector3Array vertices;
	bool back_face_collision = false;
	bool slide_on_slope = false;

	LocalVector<real_t> heights;
	int width = 0;
	int depth = 0;

	// The last hull or mesh that was built. Most shapes are only ever used with one transform.
	mutable Box3DGeometry cached_geometry;
	mutable Transform3D cached_transform;

	Vector3 _make_scale_uniform(const Vector3 &p_scale) const;

	void _build_box(const Transform3D &p_transform, const Vector3 &p_scale, Box3DGeometry &r_geometry) const;
	void _build_capsule(const Transform3D &p_transform, const Vector3 &p_scale, Box3DGeometry &r_geometry) const;
	void _build_cylinder(const Transform3D &p_transform, const Vector3 &p_scale, Box3DGeometry &r_geometry) const;
	void _build_convex_polygon(const Transform3D &p_transform, Box3DGeometry &r_geometry) const;
	void _build_concave_polygon(const Transform3D &p_transform, Box3DGeometry &r_geometry) const;
	void _build_height_map(const Transform3D &p_transform, Box3DGeometry &r_geometry) const;

	void _changed();

public:
	explicit Box3DShape3D(PS3DE::ShapeType p_type) :
			type(p_type) {}

	RID get_rid() const { return rid; }
	void set_rid(const RID &p_rid) { rid = p_rid; }

	PS3DE::ShapeType get_type() const { return type; }

	void add_owner(Box3DCollisionObject3D *p_owner);
	void remove_owner(Box3DCollisionObject3D *p_owner);
	void remove_self();

	Variant get_data() const;
	void set_data(const Variant &p_data);

	float get_margin() const { return margin; }
	void set_margin(float p_margin) { margin = p_margin; }

	float get_solver_bias() const { return solver_bias; }
	void set_solver_bias(float p_bias) { solver_bias = p_bias; }

	// The transform may be scaled. The result is empty if the shape can't be built.
	Box3DGeometry build(const Transform3D &p_transform) const;

	String to_string() const;
};
