/**************************************************************************/
/*  box3d_geometry.h                                                      */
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

#include "box3d_type_conversions.h"

#include "core/math/plane.h"
#include "core/object/ref_counted.h"
#include "core/templates/local_vector.h"

#include <box3d/collision.h>

class Box3DHull : public RefCounted {
	GDSOFTCLASS(Box3DHull, RefCounted);

public:
	b3HullData *data = nullptr;

	static Ref<Box3DHull> create(b3HullData *p_data);
	~Box3DHull();
};

class Box3DMesh : public RefCounted {
	GDSOFTCLASS(Box3DMesh, RefCounted);

	// Box3D sorts the triangles, so faces are looked up by their vertex indices.
	LocalVector<b3MeshTriangle> source_triangles;
	mutable LocalVector<int32_t> source_indices;

	int source_face_count = 0;

	int _get_source_index(int p_triangle_index) const;

public:
	b3MeshData *data = nullptr;

	static Ref<Box3DMesh> create(const LocalVector<Vector3> &p_triangle_vertices, const Transform3D &p_transform, bool p_back_faces);
	~Box3DMesh();

	int get_face_index(int p_triangle_index) const;
	// Whether it's the other side of a face, which only exists when those collide.
	bool is_back_face(int p_triangle_index) const;
};

// A shape with its transform and scale baked in, in the space of the body it belongs to.
struct Box3DGeometry {
	enum Type {
		TYPE_NONE,
		TYPE_SPHERE,
		TYPE_CAPSULE,
		TYPE_HULL,
		TYPE_MESH,
		TYPE_PLANE,
	};

	Type type = TYPE_NONE;

	b3Sphere sphere = {};
	b3Capsule capsule = {};
	Ref<Box3DHull> hull;
	Ref<Box3DMesh> mesh;
	Plane plane;

	bool is_valid() const { return type != TYPE_NONE; }
	bool is_convex() const { return type == TYPE_SPHERE || type == TYPE_CAPSULE || type == TYPE_HULL; }

	b3ShapeProxy get_proxy() const;
	b3Vec3 get_center() const;
	b3AABB get_aabb(const b3Transform &p_transform) const;

	// With a density of one.
	b3MassData get_mass_data() const;
};

struct Box3DContactPoint {
	Vector3 point_a;
	Vector3 point_b;
	Vector3 normal; // From A to B.
	real_t separation = 0.0;
	int triangle_index = -1;
};

// Queries between two geometries that the Box3D world queries don't cover. Two concave shapes never touch.
class Box3DNarrowPhase {
public:
	static b3AABB get_aabb(const Box3DGeometry &p_geometry, const b3WorldTransform &p_transform, float p_margin);

	static bool overlap(const Box3DGeometry &p_a, const b3WorldTransform &p_transform_a, const Box3DGeometry &p_b, const b3WorldTransform &p_transform_b, float p_margin = 0.0f);

	// Appends every contact point closer than the given separation.
	static void collide(const Box3DGeometry &p_a, const b3WorldTransform &p_transform_a, const Box3DGeometry &p_b, const b3WorldTransform &p_transform_b, float p_max_separation, LocalVector<Box3DContactPoint> &r_points);

	// Moves A by the given motion. Returns true if it's stopped by B, with the fraction at which it gets within the margin.
	static bool cast(const Box3DGeometry &p_a, const b3WorldTransform &p_transform_a, const Vector3 &p_motion, const Box3DGeometry &p_b, const b3WorldTransform &p_transform_b, float p_margin, bool p_ignore_overlap, float &r_fraction);

	static bool contains_point(const Box3DGeometry &p_geometry, const b3WorldTransform &p_transform, const Vector3 &p_point);

	static bool closest_point(const Box3DGeometry &p_geometry, const b3WorldTransform &p_transform, const Vector3 &p_point, Vector3 &r_closest, real_t &r_distance);

	// Like `b3RayCastMesh`, but passing through back faces.
	static bool ray_cast_front_faces(const Box3DGeometry &p_geometry, const b3WorldTransform &p_transform, const Vector3 &p_from, const Vector3 &p_to, real_t &r_fraction, Vector3 &r_normal, int &r_triangle_index);
};
