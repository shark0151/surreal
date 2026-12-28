/**************************************************************************/
/*  box3d_shape_3d.cpp                                                    */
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

#include "box3d_shape_3d.h"

#include "box3d_collision_object_3d.h"
#include "box3d_project_settings.h"

// The most that fits a Box3D hull.
constexpr int CYLINDER_SIDES = 32;

// Box3D treats shorter capsules as spheres.
constexpr float MIN_CAPSULE_LENGTH = 0.005f;

Vector3 Box3DShape3D::_make_scale_uniform(const Vector3 &p_scale) const {
	const Vector3 scale = p_scale.abs();
	const real_t average = (scale.x + scale.y + scale.z) / 3.0;
	const Vector3 uniform_scale(average, average, average);
	if (!scale.is_equal_approx(uniform_scale)) {
		ERR_PRINT_ONCE(vformat("A non-uniform scale of %v is not supported by %s when using Box3D. The scale will instead be treated as %v.", p_scale, to_string(), uniform_scale));
	}
	return uniform_scale;
}

void Box3DShape3D::_build_box(const Transform3D &p_transform, const Vector3 &p_scale, Box3DGeometry &r_geometry) const {
	const Vector3 scaled_half_extents = half_extents * p_scale.abs();
	const b3BoxHull hull = b3MakeTransformedBoxHull(scaled_half_extents.x, scaled_half_extents.y, scaled_half_extents.z, to_box3d(p_transform));

	r_geometry.type = Box3DGeometry::TYPE_HULL;
	r_geometry.hull = Box3DHull::create(b3CloneHull(&hull.base));
}

void Box3DShape3D::_build_capsule(const Transform3D &p_transform, const Vector3 &p_scale, Box3DGeometry &r_geometry) const {
	const real_t uniform_scale = _make_scale_uniform(p_scale).x;
	const float half_length = (height * 0.5f - radius) * uniform_scale;
	const float scaled_radius = radius * uniform_scale;

	if (half_length * 2.0f <= MIN_CAPSULE_LENGTH) {
		r_geometry.type = Box3DGeometry::TYPE_SPHERE;
		r_geometry.sphere = b3Sphere{ to_box3d(p_transform.origin), scaled_radius };
		return;
	}

	r_geometry.type = Box3DGeometry::TYPE_CAPSULE;
	r_geometry.capsule.center1 = to_box3d(p_transform.xform(Vector3(0, -half_length, 0)));
	r_geometry.capsule.center2 = to_box3d(p_transform.xform(Vector3(0, half_length, 0)));
	r_geometry.capsule.radius = scaled_radius;
}

void Box3DShape3D::_build_cylinder(const Transform3D &p_transform, const Vector3 &p_scale, Box3DGeometry &r_geometry) const {
	const Vector3 scale = p_scale.abs();
	b3HullData *cylinder = b3CreateCylinder(height * scale.y, radius, -0.5f * height * scale.y, CYLINDER_SIDES);
	ERR_FAIL_NULL_MSG(cylinder, vformat("Failed to build %s.", to_string()));

	r_geometry.type = Box3DGeometry::TYPE_HULL;
	r_geometry.hull = Box3DHull::create(b3CloneAndTransformHull(cylinder, to_box3d(p_transform), b3Vec3{ (float)scale.x, 1.0f, (float)scale.z }));
	b3DestroyHull(cylinder);
}

void Box3DShape3D::_build_convex_polygon(const Transform3D &p_transform, Box3DGeometry &r_geometry) const {
	if (vertices.is_empty()) {
		return;
	}

	LocalVector<b3Vec3> points;
	points.reserve(vertices.size());
	for (const Vector3 &vertex : vertices) {
		points.push_back(to_box3d(p_transform.xform(vertex)));
	}

	b3HullData *data = b3CreateHull(points.ptr(), points.size(), B3_MAX_HULL_VERTICES);
	ERR_FAIL_NULL_MSG(data, vformat("Failed to build %s. Its points have to span a volume.", to_string()));

	r_geometry.type = Box3DGeometry::TYPE_HULL;
	r_geometry.hull = Box3DHull::create(data);
}

void Box3DShape3D::_build_concave_polygon(const Transform3D &p_transform, Box3DGeometry &r_geometry) const {
	if (vertices.is_empty()) {
		return;
	}
	ERR_FAIL_COND_MSG(vertices.size() % 3 != 0, vformat("Failed to build %s. It must have a vertex count that is divisible by 3.", to_string()));

	// The front of a triangle is the clockwise side in Godot, and the counterclockwise side in Box3D.
	LocalVector<Vector3> triangle_vertices;
	triangle_vertices.resize(vertices.size());
	for (int i = 0; i < vertices.size(); i += 3) {
		triangle_vertices[i + 0] = vertices[i + 0];
		triangle_vertices[i + 1] = vertices[i + 2];
		triangle_vertices[i + 2] = vertices[i + 1];
	}

	r_geometry.mesh = Box3DMesh::create(triangle_vertices, p_transform, back_face_collision);
	if (r_geometry.mesh.is_valid()) {
		r_geometry.type = Box3DGeometry::TYPE_MESH;
	}
}

void Box3DShape3D::_build_height_map(const Transform3D &p_transform, Box3DGeometry &r_geometry) const {
	if (heights.is_empty()) {
		return;
	}
	ERR_FAIL_COND_MSG(width < 2 || depth < 2 || (int)heights.size() != width * depth, vformat("Failed to build %s. The number of heights has to match its width and depth, which both have to be at least 2.", to_string()));

	const Vector3 offset(-0.5 * (width - 1), 0.0, -0.5 * (depth - 1));

	LocalVector<Vector3> triangle_vertices;
	triangle_vertices.reserve((width - 1) * (depth - 1) * 6);

	const auto add_triangle = [&](int p_x0, int p_z0, int p_x1, int p_z1, int p_x2, int p_z2) {
		const Vector3 a = offset + Vector3(p_x0, heights[p_z0 * width + p_x0], p_z0);
		const Vector3 b = offset + Vector3(p_x1, heights[p_z1 * width + p_x1], p_z1);
		const Vector3 c = offset + Vector3(p_x2, heights[p_z2 * width + p_x2], p_z2);
		// A missing height makes a hole.
		if (Math::is_nan(a.y) || Math::is_nan(b.y) || Math::is_nan(c.y)) {
			return;
		}
		triangle_vertices.push_back(a);
		triangle_vertices.push_back(b);
		triangle_vertices.push_back(c);
	};

	for (int z = 0; z < depth - 1; z++) {
		for (int x = 0; x < width - 1; x++) {
			add_triangle(x, z, x, z + 1, x + 1, z);
			add_triangle(x + 1, z, x, z + 1, x + 1, z + 1);
		}
	}

	if (triangle_vertices.is_empty()) {
		return;
	}

	r_geometry.mesh = Box3DMesh::create(triangle_vertices, p_transform, false);
	if (r_geometry.mesh.is_valid()) {
		r_geometry.type = Box3DGeometry::TYPE_MESH;
	}
}

void Box3DShape3D::_changed() {
	cached_geometry = Box3DGeometry();
	for (const KeyValue<Box3DCollisionObject3D *, int> &E : ref_counts_by_owner) {
		E.key->shape_changed(this);
	}
}

void Box3DShape3D::add_owner(Box3DCollisionObject3D *p_owner) {
	ref_counts_by_owner[p_owner]++;
}

void Box3DShape3D::remove_owner(Box3DCollisionObject3D *p_owner) {
	if (--ref_counts_by_owner[p_owner] <= 0) {
		ref_counts_by_owner.erase(p_owner);
	}
}

void Box3DShape3D::remove_self() {
	// `remove_owner` will be called while iterating, so iterate over a copy.
	const HashMap<Box3DCollisionObject3D *, int> ref_counts_by_owner_copy(ref_counts_by_owner);
	for (const KeyValue<Box3DCollisionObject3D *, int> &E : ref_counts_by_owner_copy) {
		E.key->remove_shape(this);
	}
}

Variant Box3DShape3D::get_data() const {
	switch (type) {
		case PS3DE::SHAPE_WORLD_BOUNDARY: {
			return plane;
		}
		case PS3DE::SHAPE_SEPARATION_RAY: {
			Dictionary data;
			data["length"] = height;
			data["slide_on_slope"] = slide_on_slope;
			return data;
		}
		case PS3DE::SHAPE_SPHERE: {
			return radius;
		}
		case PS3DE::SHAPE_BOX: {
			return half_extents;
		}
		case PS3DE::SHAPE_CAPSULE:
		case PS3DE::SHAPE_CYLINDER: {
			Dictionary data;
			data["height"] = height;
			data["radius"] = radius;
			return data;
		}
		case PS3DE::SHAPE_CONVEX_POLYGON: {
			return vertices;
		}
		case PS3DE::SHAPE_CONCAVE_POLYGON: {
			Dictionary data;
			data["faces"] = vertices;
			data["backface_collision"] = back_face_collision;
			return data;
		}
		case PS3DE::SHAPE_HEIGHTMAP: {
#ifdef REAL_T_IS_DOUBLE
			PackedFloat64Array packed_heights;
#else
			PackedFloat32Array packed_heights;
#endif
			packed_heights.resize(heights.size());
			for (uint32_t i = 0; i < heights.size(); i++) {
				packed_heights.set(i, heights[i]);
			}
			Dictionary data;
			data["width"] = width;
			data["depth"] = depth;
			data["heights"] = packed_heights;
			return data;
		}
		default: {
			ERR_FAIL_V_MSG(Variant(), vformat("Unhandled shape type: '%d'. This should not happen. Please report this.", type));
		}
	}
}

void Box3DShape3D::set_data(const Variant &p_data) {
	switch (type) {
		case PS3DE::SHAPE_WORLD_BOUNDARY: {
			ERR_FAIL_COND(p_data.get_type() != Variant::PLANE);
			const Plane new_plane = p_data;
			if (new_plane == plane) {
				return;
			}
			plane = new_plane;
		} break;
		case PS3DE::SHAPE_SEPARATION_RAY: {
			ERR_FAIL_COND(p_data.get_type() != Variant::DICTIONARY);
			const Dictionary data = p_data;
			height = data.get("length", 0.0);
			slide_on_slope = data.get("slide_on_slope", false);
		} break;
		case PS3DE::SHAPE_SPHERE: {
			ERR_FAIL_COND(p_data.get_type() != Variant::FLOAT);
			const float new_radius = p_data;
			if (new_radius == radius) {
				return;
			}
			radius = new_radius;
		} break;
		case PS3DE::SHAPE_BOX: {
			ERR_FAIL_COND(p_data.get_type() != Variant::VECTOR3);
			const Vector3 new_half_extents = p_data;
			if (new_half_extents == half_extents) {
				return;
			}
			half_extents = new_half_extents;
		} break;
		case PS3DE::SHAPE_CAPSULE:
		case PS3DE::SHAPE_CYLINDER: {
			ERR_FAIL_COND(p_data.get_type() != Variant::DICTIONARY);
			const Dictionary data = p_data;
			const Variant maybe_height = data.get("height", Variant());
			ERR_FAIL_COND(maybe_height.get_type() != Variant::FLOAT);
			const Variant maybe_radius = data.get("radius", Variant());
			ERR_FAIL_COND(maybe_radius.get_type() != Variant::FLOAT);

			const float new_height = maybe_height;
			const float new_radius = maybe_radius;
			if (new_height == height && new_radius == radius) {
				return;
			}
			height = new_height;
			radius = new_radius;
		} break;
		case PS3DE::SHAPE_CONVEX_POLYGON: {
			ERR_FAIL_COND(p_data.get_type() != Variant::PACKED_VECTOR3_ARRAY);
			vertices = p_data;
		} break;
		case PS3DE::SHAPE_CONCAVE_POLYGON: {
			ERR_FAIL_COND(p_data.get_type() != Variant::DICTIONARY);
			const Dictionary data = p_data;
			const Variant maybe_faces = data.get("faces", Variant());
			ERR_FAIL_COND(maybe_faces.get_type() != Variant::PACKED_VECTOR3_ARRAY);
			const Variant maybe_back_face_collision = data.get("backface_collision", Variant());
			ERR_FAIL_COND(maybe_back_face_collision.get_type() != Variant::BOOL);

			vertices = maybe_faces;
			back_face_collision = maybe_back_face_collision;
		} break;
		case PS3DE::SHAPE_HEIGHTMAP: {
			ERR_FAIL_COND(p_data.get_type() != Variant::DICTIONARY);
			const Dictionary data = p_data;
			const Variant maybe_heights = data.get("heights", Variant());
#ifdef REAL_T_IS_DOUBLE
			ERR_FAIL_COND(maybe_heights.get_type() != Variant::PACKED_FLOAT64_ARRAY);
			const PackedFloat64Array packed_heights = maybe_heights;
#else
			ERR_FAIL_COND(maybe_heights.get_type() != Variant::PACKED_FLOAT32_ARRAY);
			const PackedFloat32Array packed_heights = maybe_heights;
#endif
			const Variant maybe_width = data.get("width", Variant());
			ERR_FAIL_COND(maybe_width.get_type() != Variant::INT);
			const Variant maybe_depth = data.get("depth", Variant());
			ERR_FAIL_COND(maybe_depth.get_type() != Variant::INT);

			heights.resize(packed_heights.size());
			for (int i = 0; i < packed_heights.size(); i++) {
				heights[i] = packed_heights[i];
			}
			width = maybe_width;
			depth = maybe_depth;
		} break;
		default: {
			ERR_FAIL_MSG(vformat("Unhandled shape type: '%d'. This should not happen. Please report this.", type));
		}
	}

	_changed();
}

Box3DGeometry Box3DShape3D::build(const Transform3D &p_transform) const {
	if (cached_geometry.is_valid() && cached_transform == p_transform) {
		return cached_geometry;
	}

	Box3DGeometry geometry;

	ERR_FAIL_COND_V_MSG(p_transform.basis.determinant() == 0.0f, geometry, vformat("Failed to build %s. None of the axes of its transform may have a scale of zero.", to_string()));

	Transform3D rigid_transform = p_transform;
	const Vector3 scale = box3d_decompose_scale(rigid_transform.basis);

	switch (type) {
		case PS3DE::SHAPE_WORLD_BOUNDARY: {
			const Plane transformed_plane = p_transform.xform(plane).normalized();
			ERR_FAIL_COND_V_MSG(transformed_plane.normal == Vector3(), geometry, vformat("Failed to build %s. The plane's normal must not be zero.", to_string()));
			geometry.type = Box3DGeometry::TYPE_PLANE;
			geometry.plane = transformed_plane;
		} break;
		case PS3DE::SHAPE_SEPARATION_RAY: {
			WARN_PRINT_ONCE("Separation ray shapes are not supported when using Box3D. They won't collide with anything.");
		} break;
		case PS3DE::SHAPE_SPHERE: {
			ERR_FAIL_COND_V_MSG(radius <= 0.0f, geometry, vformat("Failed to build %s. Its radius must be greater than 0.", to_string()));
			geometry.type = Box3DGeometry::TYPE_SPHERE;
			geometry.sphere = b3Sphere{ to_box3d(p_transform.origin), radius * (float)_make_scale_uniform(scale).x };
		} break;
		case PS3DE::SHAPE_BOX: {
			_build_box(rigid_transform, scale, geometry);
		} break;
		case PS3DE::SHAPE_CAPSULE: {
			ERR_FAIL_COND_V_MSG(radius <= 0.0f || height < radius * 2.0f, geometry, vformat("Failed to build %s. Its radius must be greater than 0, and its height at least double its radius.", to_string()));
			_build_capsule(rigid_transform, scale, geometry);
		} break;
		case PS3DE::SHAPE_CYLINDER: {
			ERR_FAIL_COND_V_MSG(radius <= 0.0f || height <= 0.0f, geometry, vformat("Failed to build %s. Its radius and height must be greater than 0.", to_string()));
			_build_cylinder(rigid_transform, scale, geometry);
		} break;
		case PS3DE::SHAPE_CONVEX_POLYGON: {
			_build_convex_polygon(p_transform, geometry);
		} break;
		case PS3DE::SHAPE_CONCAVE_POLYGON: {
			_build_concave_polygon(p_transform, geometry);
		} break;
		case PS3DE::SHAPE_HEIGHTMAP: {
			_build_height_map(p_transform, geometry);
		} break;
		default: {
		} break;
	}

	if (geometry.type == Box3DGeometry::TYPE_HULL && geometry.hull.is_null()) {
		geometry.type = Box3DGeometry::TYPE_NONE;
	}

	if (geometry.type == Box3DGeometry::TYPE_HULL || geometry.type == Box3DGeometry::TYPE_MESH) {
		cached_geometry = geometry;
		cached_transform = p_transform;
	}

	return geometry;
}

String Box3DShape3D::to_string() const {
	static const char *type_names[] = {
		"world boundary",
		"separation ray",
		"sphere",
		"box",
		"capsule",
		"cylinder",
		"convex polygon",
		"concave polygon",
		"height map",
	};
	String owners;
	for (const KeyValue<Box3DCollisionObject3D *, int> &E : ref_counts_by_owner) {
		owners += (owners.is_empty() ? " of '" : "', '") + E.key->to_string();
	}
	return vformat("%s shape%s", type < (int)std_size(type_names) ? type_names[type] : "custom", owners.is_empty() ? "" : owners + "'");
}
