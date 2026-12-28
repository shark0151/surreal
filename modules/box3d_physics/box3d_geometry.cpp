/**************************************************************************/
/*  box3d_geometry.cpp                                                    */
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

#include "box3d_geometry.h"

#include "box3d_project_settings.h"

#include "core/math/face3.h"
#include "core/templates/hash_map.h"

// How close a cast shape gets before it counts as touching.
constexpr float CAST_TOLERANCE = 0.00005f;
constexpr int MAX_CAST_ITERATIONS = 32;

constexpr int MAX_MANIFOLD_POINTS = 32;

Ref<Box3DHull> Box3DHull::create(b3HullData *p_data) {
	if (p_data == nullptr) {
		return Ref<Box3DHull>();
	}
	Ref<Box3DHull> hull;
	hull.instantiate();
	hull->data = p_data;
	return hull;
}

Box3DHull::~Box3DHull() {
	b3DestroyHull(data);
}

Ref<Box3DMesh> Box3DMesh::create(const LocalVector<Vector3> &p_triangle_vertices, const Transform3D &p_transform, bool p_back_faces) {
	const int face_count = p_triangle_vertices.size() / 3;
	const bool flipped = p_transform.basis.determinant() < 0.0f;

	LocalVector<b3Vec3> vertices;
	LocalVector<b3MeshTriangle> triangles;
	triangles.reserve(face_count);

	// Box3D finds the edges shared by triangles through their vertex indices.
	HashMap<Vector3, int32_t> vertex_indices;
	vertex_indices.reserve(face_count);

	for (int i = 0; i < face_count; i++) {
		int32_t indices[3];
		for (int j = 0; j < 3; j++) {
			const Vector3 &vertex = p_triangle_vertices[i * 3 + j];
			const HashMap<Vector3, int32_t>::Iterator found = vertex_indices.find(vertex);
			if (found) {
				indices[j] = found->value;
			} else {
				indices[j] = vertices.size();
				vertex_indices.insert(vertex, indices[j]);
				vertices.push_back(to_box3d(p_transform.xform(vertex)));
			}
		}
		if (flipped) {
			SWAP(indices[1], indices[2]);
		}
		triangles.push_back(b3MeshTriangle{ indices[0], indices[1], indices[2] });
	}

	if (p_back_faces) {
		// The back side gets its own vertices, so that it doesn't share edges with the front.
		const int32_t vertex_count = vertices.size();
		vertices.resize(vertex_count * 2);
		for (int32_t i = 0; i < vertex_count; i++) {
			vertices[vertex_count + i] = vertices[i];
		}
		for (int i = 0; i < face_count; i++) {
			const b3MeshTriangle triangle = triangles[i];
			triangles.push_back(b3MeshTriangle{ triangle.index1 + vertex_count, triangle.index3 + vertex_count, triangle.index2 + vertex_count });
		}
	}

	b3MeshDef def = {};
	def.vertices = vertices.ptr();
	def.stride = sizeof(b3Vec3);
	def.vertexCount = vertices.size();
	def.indices = &triangles[0].index1;
	def.triangleCount = triangles.size();
	def.identifyEdges = true;

	b3MeshData *data = b3CreateMesh(&def, nullptr, 0);
	if (data == nullptr) {
		return Ref<Box3DMesh>();
	}

	Ref<Box3DMesh> mesh;
	mesh.instantiate();
	mesh->data = data;
	mesh->source_triangles = std::move(triangles);
	mesh->source_face_count = face_count;
	return mesh;
}

Box3DMesh::~Box3DMesh() {
	b3DestroyMesh(data);
}

int Box3DMesh::_get_source_index(int p_triangle_index) const {
	ERR_FAIL_INDEX_V(p_triangle_index, data->triangleCount, -1);

	if (source_indices.is_empty()) {
		HashMap<Vector3i, int32_t> sources;
		sources.reserve(source_triangles.size());
		for (uint32_t i = 0; i < source_triangles.size(); i++) {
			const b3MeshTriangle &triangle = source_triangles[i];
			sources.insert(Vector3i(triangle.index1, triangle.index2, triangle.index3), i);
		}

		const b3MeshTriangle *triangles = b3GetMeshTriangles(data);
		source_indices.resize(data->triangleCount);
		for (int i = 0; i < data->triangleCount; i++) {
			const HashMap<Vector3i, int32_t>::Iterator found = sources.find(Vector3i(triangles[i].index1, triangles[i].index2, triangles[i].index3));
			source_indices[i] = found ? found->value : -1;
		}
	}

	return source_indices[p_triangle_index];
}

int Box3DMesh::get_face_index(int p_triangle_index) const {
	const int index = _get_source_index(p_triangle_index);
	return index < source_face_count ? index : index - source_face_count;
}

bool Box3DMesh::is_back_face(int p_triangle_index) const {
	return (int)source_triangles.size() > source_face_count && _get_source_index(p_triangle_index) >= source_face_count;
}

b3ShapeProxy Box3DGeometry::get_proxy() const {
	switch (type) {
		case TYPE_SPHERE: {
			return b3ShapeProxy{ &sphere.center, 1, sphere.radius };
		}
		case TYPE_CAPSULE: {
			return b3ShapeProxy{ &capsule.center1, 2, capsule.radius };
		}
		case TYPE_HULL: {
			return b3ShapeProxy{ b3GetHullPoints(hull->data), hull->data->vertexCount, 0.0f };
		}
		default: {
			ERR_FAIL_V_MSG(b3ShapeProxy(), "Only convex geometry has a proxy.");
		}
	}
}

b3Vec3 Box3DGeometry::get_center() const {
	switch (type) {
		case TYPE_SPHERE: {
			return sphere.center;
		}
		case TYPE_CAPSULE: {
			return b3Lerp(capsule.center1, capsule.center2, 0.5f);
		}
		case TYPE_HULL: {
			return hull->data->center;
		}
		default: {
			return b3Vec3_zero;
		}
	}
}

b3AABB Box3DGeometry::get_aabb(const b3Transform &p_transform) const {
	switch (type) {
		case TYPE_SPHERE: {
			return b3ComputeSphereAABB(&sphere, p_transform);
		}
		case TYPE_CAPSULE: {
			return b3ComputeCapsuleAABB(&capsule, p_transform);
		}
		case TYPE_HULL: {
			return b3ComputeHullAABB(hull->data, p_transform);
		}
		case TYPE_MESH: {
			return b3ComputeMeshAABB(mesh->data, p_transform, b3Vec3_one);
		}
		case TYPE_PLANE: {
			const float half_size = Box3DProjectSettings::world_boundary_shape_size * 0.5f;
			const b3Vec3 center = b3TransformPoint(p_transform, to_box3d(plane.get_center()));
			const b3Vec3 extents = { half_size, half_size, half_size };
			return b3AABB{ b3Sub(center, extents), b3Add(center, extents) };
		}
		default: {
			return b3AABB{ p_transform.p, p_transform.p };
		}
	}
}

b3MassData Box3DGeometry::get_mass_data() const {
	switch (type) {
		case TYPE_SPHERE: {
			return b3ComputeSphereMass(&sphere, 1.0f);
		}
		case TYPE_CAPSULE: {
			return b3ComputeCapsuleMass(&capsule, 1.0f);
		}
		case TYPE_HULL: {
			return b3ComputeHullMass(hull->data, 1.0f);
		}
		default: {
			return b3MassData();
		}
	}
}

namespace {

struct Triangle {
	b3Vec3 vertices[3];
	b3Plane plane;
	int index = 0;
};

struct TriangleQuery {
	LocalVector<Triangle> *triangles = nullptr;
	b3Transform transform;
};

bool collect_triangle(b3Vec3 p_a, b3Vec3 p_b, b3Vec3 p_c, int p_index, void *p_context) {
	TriangleQuery *query = static_cast<TriangleQuery *>(p_context);

	Triangle triangle;
	triangle.vertices[0] = b3TransformPoint(query->transform, p_a);
	triangle.vertices[1] = b3TransformPoint(query->transform, p_b);
	triangle.vertices[2] = b3TransformPoint(query->transform, p_c);
	triangle.plane.normal = b3Normalize(b3Cross(b3Sub(triangle.vertices[1], triangle.vertices[0]), b3Sub(triangle.vertices[2], triangle.vertices[0])));
	triangle.plane.offset = b3Dot(triangle.plane.normal, triangle.vertices[0]);
	triangle.index = p_index;
	query->triangles->push_back(triangle);

	return true;
}

// Triangles of the mesh that overlap the bounds, both in the frame of the shape the mesh is tested against.
void query_triangles(const Box3DGeometry &p_mesh, const b3Transform &p_mesh_transform, const b3AABB &p_bounds, LocalVector<Triangle> &r_triangles) {
	TriangleQuery query;
	query.triangles = &r_triangles;
	query.transform = p_mesh_transform;

	const b3Mesh mesh = { p_mesh.mesh->data, b3Vec3_one };
	b3QueryMesh(&mesh, b3AABB_Transform(b3InvertTransform(p_mesh_transform), p_bounds), collect_triangle, &query);
}

float plane_separation(const b3Plane &p_plane, const b3Vec3 &p_point) {
	return b3Dot(p_plane.normal, p_point) - p_plane.offset;
}

b3Plane transform_plane(const Plane &p_plane, const b3Transform &p_transform) {
	b3Plane plane;
	plane.normal = b3RotateVector(p_transform.q, to_box3d(p_plane.normal));
	plane.offset = b3Dot(plane.normal, b3TransformPoint(p_transform, to_box3d(p_plane.get_center())));
	return plane;
}

float proxy_plane_separation(const b3ShapeProxy &p_proxy, const b3Plane &p_plane) {
	float separation = FLT_MAX;
	for (int i = 0; i < p_proxy.count; i++) {
		separation = MIN(separation, plane_separation(p_plane, p_proxy.points[i]));
	}
	return separation - p_proxy.radius;
}

b3DistanceOutput proxy_distance(const b3ShapeProxy &p_a, const b3ShapeProxy &p_b, const b3Transform &p_b_to_a, b3SimplexCache &r_cache) {
	b3DistanceInput input;
	input.proxyA = p_a;
	input.proxyB = p_b;
	input.transform = p_b_to_a;
	input.useRadii = true;
	return b3ShapeDistance(&input, &r_cache, nullptr, 0);
}

b3TriangleFeature get_triangle_feature(const b3SimplexCache &p_cache) {
	static constexpr b3TriangleFeature features[8] = {
		b3_featureNone,
		b3_featureVertex1,
		b3_featureVertex2,
		b3_featureEdge1,
		b3_featureVertex3,
		b3_featureEdge3,
		b3_featureEdge2,
		b3_featureTriangleFace,
	};

	int mask = 0;
	for (int i = 0; i < p_cache.count; i++) {
		mask |= 1 << p_cache.indexA[i];
	}
	return features[mask & 7];
}

// Inside of a flat or concave surface, a shape can only be pushed along the face. Without this, shapes would catch
// on the edges between triangles.
bool is_internal_feature(const b3MeshData *p_mesh, const Triangle &p_triangle, b3TriangleFeature p_feature, const b3Vec3 &p_normal) {
	const uint8_t *edge_flags = b3GetMeshFlags(p_mesh);
	const uint8_t *vertex_flags = b3GetMeshVertexFlags(p_mesh);
	if (edge_flags == nullptr) {
		return false;
	}

	switch (p_feature) {
		case b3_featureEdge1:
		case b3_featureEdge2:
		case b3_featureEdge3: {
			return (edge_flags[p_triangle.index] & (b3_concaveEdge1 << (p_feature - b3_featureEdge1))) != 0;
		}
		case b3_featureVertex1:
		case b3_featureVertex2:
		case b3_featureVertex3: {
			const b3MeshTriangle &triangle = b3GetMeshTriangles(p_mesh)[p_triangle.index];
			const int32_t indices[3] = { triangle.index1, triangle.index2, triangle.index3 };
			return vertex_flags != nullptr && vertex_flags[indices[p_feature - b3_featureVertex1]] != 0;
		}
		case b3_featureHullFace: {
			// The hull is pushed out over the edge that its face normal points across.
			int best_edge = -1;
			float best_dot = 0.05f;
			for (int i = 0; i < 3; i++) {
				const b3Vec3 edge = b3Sub(p_triangle.vertices[(i + 1) % 3], p_triangle.vertices[i]);
				const float dot = b3Dot(b3Normalize(b3Cross(edge, p_triangle.plane.normal)), p_normal);
				if (dot > best_dot) {
					best_dot = dot;
					best_edge = i;
				}
			}
			return best_edge >= 0 && (edge_flags[p_triangle.index] & (b3_concaveEdge1 << best_edge)) != 0;
		}
		default: {
			return false;
		}
	}
}

struct PointCollector {
	LocalVector<Box3DContactPoint> &points;
	const b3WorldTransform &transform; // Of the frame the local points are in.
	bool swapped = false;
	float max_separation = 0.0f;

	void add(const b3Vec3 &p_point_a, const b3Vec3 &p_point_b, const b3Vec3 &p_normal, float p_separation, int p_triangle_index) {
		if (p_separation > max_separation) {
			return;
		}

		Box3DContactPoint point;
		point.point_a = to_godot(b3TransformWorldPoint(transform, p_point_a));
		point.point_b = to_godot(b3TransformWorldPoint(transform, p_point_b));
		point.normal = to_godot(b3RotateVector(transform.q, p_normal));
		point.separation = p_separation;
		point.triangle_index = p_triangle_index;
		if (swapped) {
			SWAP(point.point_a, point.point_b);
			point.normal = -point.normal;
		}
		points.push_back(point);
	}

	// Box3D's points are halfway between the two surfaces.
	void add_mid_point(const b3Vec3 &p_point, const b3Vec3 &p_normal, float p_separation, int p_triangle_index) {
		add(b3MulSub(p_point, 0.5f * p_separation, p_normal), b3MulAdd(p_point, 0.5f * p_separation, p_normal), p_normal, p_separation, p_triangle_index);
	}
};

void collide_convex(const Box3DGeometry &p_a, const Box3DGeometry &p_b, const b3Transform &p_b_to_a, PointCollector &r_collector) {
	b3LocalManifoldPoint points[MAX_MANIFOLD_POINTS];
	b3LocalManifold manifold = {};
	manifold.points = points;

	b3SimplexCache simplex_cache = {};
	b3SATCache sat_cache = {};

	const Box3DGeometry *first = &p_a;
	const Box3DGeometry *second = &p_b;
	b3Transform second_to_first = p_b_to_a;

	// Box3D wants the more complex shape first.
	const bool swapped = p_a.type < p_b.type;
	if (swapped) {
		SWAP(first, second);
		second_to_first = b3InvertTransform(p_b_to_a);
	}

	if (first->type == Box3DGeometry::TYPE_HULL) {
		if (second->type == Box3DGeometry::TYPE_HULL) {
			b3CollideHulls(&manifold, MAX_MANIFOLD_POINTS, first->hull->data, second->hull->data, second_to_first, &sat_cache);
		} else if (second->type == Box3DGeometry::TYPE_CAPSULE) {
			b3CollideHullAndCapsule(&manifold, MAX_MANIFOLD_POINTS, first->hull->data, &second->capsule, second_to_first, &simplex_cache);
		} else {
			b3CollideHullAndSphere(&manifold, MAX_MANIFOLD_POINTS, first->hull->data, &second->sphere, second_to_first, &simplex_cache);
		}
	} else if (first->type == Box3DGeometry::TYPE_CAPSULE) {
		if (second->type == Box3DGeometry::TYPE_CAPSULE) {
			b3CollideCapsules(&manifold, MAX_MANIFOLD_POINTS, &first->capsule, &second->capsule, second_to_first);
		} else {
			b3CollideCapsuleAndSphere(&manifold, MAX_MANIFOLD_POINTS, &first->capsule, &second->sphere, second_to_first);
		}
	} else {
		b3CollideSpheres(&manifold, MAX_MANIFOLD_POINTS, &first->sphere, &second->sphere, second_to_first);
	}

	for (int i = 0; i < manifold.pointCount; i++) {
		b3Vec3 point = manifold.points[i].point;
		b3Vec3 normal = manifold.normal;
		if (swapped) {
			point = b3TransformPoint(p_b_to_a, point);
			normal = b3Neg(b3RotateVector(p_b_to_a.q, normal));
		}
		r_collector.add_mid_point(point, normal, manifold.points[i].separation, -1);
	}

	if (manifold.pointCount == 0 && r_collector.max_separation > 0.0f) {
		// The manifolds stop at the speculative distance.
		b3SimplexCache cache = {};
		const b3DistanceOutput output = proxy_distance(p_a.get_proxy(), p_b.get_proxy(), p_b_to_a, cache);
		if (output.distance > 0.0f) {
			r_collector.add(output.pointA, output.pointB, output.normal, output.distance, -1);
		}
	}
}

void collide_convex_and_mesh(const Box3DGeometry &p_a, const Box3DGeometry &p_b, const b3Transform &p_b_to_a, PointCollector &r_collector) {
	const float margin = MAX(r_collector.max_separation, 0.0f);
	const b3AABB bounds = b3AABB_Inflate(p_a.get_aabb(b3Transform_identity), margin);

	LocalVector<Triangle> triangles;
	query_triangles(p_b, p_b_to_a, bounds, triangles);

	const b3Vec3 center = p_a.get_center();

	for (const Triangle &triangle : triangles) {
		if (plane_separation(triangle.plane, center) < 0.0f) {
			continue;
		}

		b3LocalManifoldPoint points[MAX_MANIFOLD_POINTS];
		b3LocalManifold manifold = {};
		manifold.points = points;

		b3SimplexCache simplex_cache = {};
		b3SATCache sat_cache = {};

		switch (p_a.type) {
			case Box3DGeometry::TYPE_SPHERE: {
				b3CollideTriangleAndSphere(&manifold, MAX_MANIFOLD_POINTS, triangle.vertices, &p_a.sphere);
			} break;
			case Box3DGeometry::TYPE_CAPSULE: {
				b3CollideTriangleAndCapsule(&manifold, MAX_MANIFOLD_POINTS, triangle.vertices, &p_a.capsule, &simplex_cache);
			} break;
			default: {
				b3CollideTriangleAndHull(&manifold, MAX_MANIFOLD_POINTS, triangle.vertices[0], triangle.vertices[1], triangle.vertices[2], p_a.hull->data, &sat_cache, true);
			} break;
		}

		if (manifold.pointCount > 0) {
			const bool internal = is_internal_feature(p_b.mesh->data, triangle, manifold.feature, manifold.normal);
			const b3Vec3 normal = internal ? triangle.plane.normal : manifold.normal;
			for (int i = 0; i < manifold.pointCount; i++) {
				r_collector.add_mid_point(manifold.points[i].point, b3Neg(normal), manifold.points[i].separation, triangle.index);
			}
		} else if (margin > 0.0f) {
			b3SimplexCache cache = {};
			const b3DistanceOutput output = proxy_distance(b3ShapeProxy{ triangle.vertices, 3, 0.0f }, p_a.get_proxy(), b3Transform_identity, cache);
			if (output.distance > 0.0f) {
				const bool internal = is_internal_feature(p_b.mesh->data, triangle, get_triangle_feature(cache), output.normal);
				const b3Vec3 normal = internal ? triangle.plane.normal : output.normal;
				r_collector.add(output.pointB, output.pointA, b3Neg(normal), output.distance, triangle.index);
			}
		}
	}
}

void collide_convex_and_plane(const Box3DGeometry &p_a, const Box3DGeometry &p_b, const b3Transform &p_b_to_a, PointCollector &r_collector) {
	constexpr int MAX_POINTS = 4;

	const b3Plane plane = transform_plane(p_b.plane, p_b_to_a);
	const b3ShapeProxy proxy = p_a.get_proxy();

	float separations[MAX_POINTS];
	int indices[MAX_POINTS];
	int count = 0;

	for (int i = 0; i < proxy.count; i++) {
		const float separation = plane_separation(plane, proxy.points[i]) - proxy.radius;
		int slot = count;
		if (count == MAX_POINTS) {
			slot = 0;
			for (int j = 1; j < MAX_POINTS; j++) {
				if (separations[j] > separations[slot]) {
					slot = j;
				}
			}
			if (separation >= separations[slot]) {
				continue;
			}
		} else {
			count++;
		}
		separations[slot] = separation;
		indices[slot] = i;
	}

	for (int i = 0; i < count; i++) {
		const b3Vec3 point_a = b3MulSub(proxy.points[indices[i]], proxy.radius, plane.normal);
		const b3Vec3 point_b = b3MulSub(point_a, separations[i], plane.normal);
		r_collector.add(point_a, point_b, b3Neg(plane.normal), separations[i], -1);
	}
}

// Conservative advancement. Fails if the shapes start out touching.
bool cast_proxies(const b3ShapeProxy &p_a, const b3ShapeProxy &p_b, const b3Transform &p_b_to_a, const b3Vec3 &p_motion, bool &r_touching, float &r_fraction) {
	b3SimplexCache cache = {};
	b3Transform transform = p_b_to_a;
	float fraction = 0.0f;

	r_touching = false;

	for (int i = 0; i < MAX_CAST_ITERATIONS; i++) {
		const b3DistanceOutput output = proxy_distance(p_a, p_b, transform, cache);
		if (output.distance <= CAST_TOLERANCE) {
			if (i == 0) {
				r_touching = true;
				return false;
			}
			break;
		}

		const float approach = b3Dot(output.normal, p_motion);
		if (approach <= 0.0f) {
			return false;
		}

		fraction += (output.distance - 0.5f * CAST_TOLERANCE) / approach;
		if (fraction >= 1.0f) {
			return false;
		}

		transform.p = b3MulSub(p_b_to_a.p, fraction, p_motion);
	}

	r_fraction = fraction;
	return true;
}

} // namespace

b3AABB Box3DNarrowPhase::get_aabb(const Box3DGeometry &p_geometry, const b3WorldTransform &p_transform, float p_margin) {
	const b3AABB local_bounds = p_geometry.get_aabb(b3Transform{ b3Vec3_zero, p_transform.q });
	return b3AABB_Inflate(b3OffsetAABB(local_bounds, p_transform.p), p_margin);
}

bool Box3DNarrowPhase::overlap(const Box3DGeometry &p_a, const b3WorldTransform &p_transform_a, const Box3DGeometry &p_b, const b3WorldTransform &p_transform_b, float p_margin) {
	if (!p_a.is_valid() || !p_b.is_valid()) {
		return false;
	}

	if (!p_a.is_convex()) {
		return p_b.is_convex() && overlap(p_b, p_transform_b, p_a, p_transform_a, p_margin);
	}

	const b3Transform b_to_a = b3InvMulWorldTransforms(p_transform_a, p_transform_b);
	const b3ShapeProxy proxy = p_a.get_proxy();

	switch (p_b.type) {
		case Box3DGeometry::TYPE_PLANE: {
			return proxy_plane_separation(proxy, transform_plane(p_b.plane, b_to_a)) <= p_margin;
		}
		case Box3DGeometry::TYPE_MESH: {
			LocalVector<Triangle> triangles;
			query_triangles(p_b, b_to_a, b3AABB_Inflate(p_a.get_aabb(b3Transform_identity), p_margin), triangles);
			for (const Triangle &triangle : triangles) {
				b3SimplexCache cache = {};
				if (proxy_distance(b3ShapeProxy{ triangle.vertices, 3, 0.0f }, proxy, b3Transform_identity, cache).distance <= p_margin) {
					return true;
				}
			}
			return false;
		}
		default: {
			b3SimplexCache cache = {};
			return proxy_distance(proxy, p_b.get_proxy(), b_to_a, cache).distance <= p_margin;
		}
	}
}

void Box3DNarrowPhase::collide(const Box3DGeometry &p_a, const b3WorldTransform &p_transform_a, const Box3DGeometry &p_b, const b3WorldTransform &p_transform_b, float p_max_separation, LocalVector<Box3DContactPoint> &r_points) {
	const bool swapped = !p_a.is_convex();
	const Box3DGeometry &a = swapped ? p_b : p_a;
	const Box3DGeometry &b = swapped ? p_a : p_b;
	const b3WorldTransform &transform_a = swapped ? p_transform_b : p_transform_a;
	const b3WorldTransform &transform_b = swapped ? p_transform_a : p_transform_b;

	if (!a.is_convex() || !b.is_valid()) {
		return;
	}

	const b3Transform b_to_a = b3InvMulWorldTransforms(transform_a, transform_b);
	PointCollector collector{ r_points, transform_a, swapped, p_max_separation };

	switch (b.type) {
		case Box3DGeometry::TYPE_PLANE: {
			collide_convex_and_plane(a, b, b_to_a, collector);
		} break;
		case Box3DGeometry::TYPE_MESH: {
			collide_convex_and_mesh(a, b, b_to_a, collector);
		} break;
		default: {
			collide_convex(a, b, b_to_a, collector);
		} break;
	}
}

bool Box3DNarrowPhase::cast(const Box3DGeometry &p_a, const b3WorldTransform &p_transform_a, const Vector3 &p_motion, const Box3DGeometry &p_b, const b3WorldTransform &p_transform_b, float p_margin, bool p_ignore_overlap, float &r_fraction) {
	if (!p_a.is_convex()) {
		return p_b.is_convex() && cast(p_b, p_transform_b, -p_motion, p_a, p_transform_a, p_margin, p_ignore_overlap, r_fraction);
	}
	if (!p_b.is_valid()) {
		return false;
	}

	const b3Transform b_to_a = b3InvMulWorldTransforms(p_transform_a, p_transform_b);
	const b3Vec3 motion = b3InvRotateVector(p_transform_a.q, to_box3d(p_motion));
	const float motion_epsilon = 0.0001f * b3Length(motion);
	b3ShapeProxy proxy = p_a.get_proxy();
	proxy.radius += p_margin;

	bool touching = false;
	bool hit = false;

	switch (p_b.type) {
		case Box3DGeometry::TYPE_PLANE: {
			const b3Plane plane = transform_plane(p_b.plane, b_to_a);
			const float separation = proxy_plane_separation(proxy, plane);
			const float approach = -b3Dot(plane.normal, motion);
			if (separation <= CAST_TOLERANCE) {
				touching = true;
			} else if (approach > 0.0f && separation <= approach) {
				hit = true;
				r_fraction = separation / approach;
			}
		} break;
		case Box3DGeometry::TYPE_MESH: {
			b3AABB bounds = p_a.get_aabb(b3Transform_identity);
			bounds = b3AABB_Union(bounds, b3AABB{ b3Add(bounds.lowerBound, motion), b3Add(bounds.upperBound, motion) });

			LocalVector<Triangle> triangles;
			query_triangles(p_b, b_to_a, b3AABB_Inflate(bounds, p_margin + CAST_TOLERANCE), triangles);

			const b3Vec3 center = p_a.get_center();
			for (const Triangle &triangle : triangles) {
				if (b3Dot(triangle.plane.normal, motion) >= -motion_epsilon || plane_separation(triangle.plane, center) < 0.0f) {
					continue;
				}

				bool triangle_touching = false;
				float fraction = 1.0f;
				if (cast_proxies(proxy, b3ShapeProxy{ triangle.vertices, 3, 0.0f }, b3Transform_identity, motion, triangle_touching, fraction)) {
					if (!hit || fraction < r_fraction) {
						r_fraction = fraction;
					}
					hit = true;
				}
				touching = touching || triangle_touching;
			}
		} break;
		default: {
			hit = cast_proxies(proxy, p_b.get_proxy(), b_to_a, motion, touching, r_fraction);
		} break;
	}

	if (touching && !p_ignore_overlap) {
		// A shape that already touches is only stopped if it moves further in.
		LocalVector<Box3DContactPoint> points;
		collide(p_a, p_transform_a, p_b, p_transform_b, p_margin + CAST_TOLERANCE, points);
		for (const Box3DContactPoint &point : points) {
			if (point.normal.dot(p_motion) > motion_epsilon) {
				r_fraction = 0.0f;
				return true;
			}
		}
	}

	return hit;
}

bool Box3DNarrowPhase::contains_point(const Box3DGeometry &p_geometry, const b3WorldTransform &p_transform, const Vector3 &p_point) {
	const b3Vec3 point = b3InvTransformWorldPoint(p_transform, to_box3d_pos(p_point));

	switch (p_geometry.type) {
		case Box3DGeometry::TYPE_SPHERE: {
			return b3Distance(point, p_geometry.sphere.center) <= p_geometry.sphere.radius;
		}
		case Box3DGeometry::TYPE_CAPSULE: {
			return b3Distance(point, b3PointToSegmentDistance(p_geometry.capsule.center1, p_geometry.capsule.center2, point)) <= p_geometry.capsule.radius;
		}
		case Box3DGeometry::TYPE_HULL: {
			const b3Plane *planes = b3GetHullPlanes(p_geometry.hull->data);
			for (int i = 0; i < p_geometry.hull->data->faceCount; i++) {
				if (plane_separation(planes[i], point) > 0.0f) {
					return false;
				}
			}
			return true;
		}
		case Box3DGeometry::TYPE_PLANE: {
			return p_geometry.plane.distance_to(to_godot(point)) <= 0.0f;
		}
		default: {
			return false;
		}
	}
}

bool Box3DNarrowPhase::closest_point(const Box3DGeometry &p_geometry, const b3WorldTransform &p_transform, const Vector3 &p_point, Vector3 &r_closest, real_t &r_distance) {
	const b3Vec3 point = b3InvTransformWorldPoint(p_transform, to_box3d_pos(p_point));

	if (contains_point(p_geometry, p_transform, p_point)) {
		r_closest = p_point;
		r_distance = 0.0;
		return true;
	}

	b3Vec3 closest = b3Vec3_zero;

	switch (p_geometry.type) {
		case Box3DGeometry::TYPE_SPHERE:
		case Box3DGeometry::TYPE_CAPSULE:
		case Box3DGeometry::TYPE_HULL: {
			b3SimplexCache cache = {};
			closest = proxy_distance(p_geometry.get_proxy(), b3ShapeProxy{ &point, 1, 0.0f }, b3Transform_identity, cache).pointA;
		} break;
		case Box3DGeometry::TYPE_MESH: {
			const b3MeshData *mesh = p_geometry.mesh->data;
			const b3Vec3 *vertices = b3GetMeshVertices(mesh);
			const b3MeshTriangle *triangles = b3GetMeshTriangles(mesh);
			float closest_distance_sq = FLT_MAX;
			for (int i = 0; i < mesh->triangleCount; i++) {
				const Face3 face(to_godot(vertices[triangles[i].index1]), to_godot(vertices[triangles[i].index2]), to_godot(vertices[triangles[i].index3]));
				const b3Vec3 candidate = to_box3d(face.get_closest_point_to(to_godot(point)));
				const float distance_sq = b3DistanceSquared(candidate, point);
				if (distance_sq < closest_distance_sq) {
					closest_distance_sq = distance_sq;
					closest = candidate;
				}
			}
		} break;
		case Box3DGeometry::TYPE_PLANE: {
			closest = to_box3d(p_geometry.plane.project(to_godot(point)));
		} break;
		default: {
			return false;
		}
	}

	r_closest = to_godot(b3TransformWorldPoint(p_transform, closest));
	r_distance = b3Distance(closest, point);
	return true;
}

bool Box3DNarrowPhase::ray_cast_front_faces(const Box3DGeometry &p_geometry, const b3WorldTransform &p_transform, const Vector3 &p_from, const Vector3 &p_to, real_t &r_fraction, Vector3 &r_normal, int &r_triangle_index) {
	constexpr int MAX_LAYERS = 64;
	constexpr float STEP_FRACTION = 0.00001f;

	if (p_geometry.type != Box3DGeometry::TYPE_MESH) {
		return false;
	}

	const b3Mesh mesh = { p_geometry.mesh->data, b3Vec3_one };
	const b3Vec3 from = b3InvTransformWorldPoint(p_transform, to_box3d_pos(p_from));
	const b3Vec3 to = b3InvTransformWorldPoint(p_transform, to_box3d_pos(p_to));

	// Goes on from every back face that's in the way.
	float start = 0.0f;
	for (int i = 0; i < MAX_LAYERS && start < 1.0f; i++) {
		b3RayCastInput input;
		input.origin = b3Lerp(from, to, start);
		input.translation = b3Sub(to, input.origin);
		input.maxFraction = 1.0f;

		const b3CastOutput output = b3RayCastMesh(&mesh, &input);
		if (!output.hit) {
			return false;
		}

		start += (1.0f - start) * output.fraction;
		if (!p_geometry.mesh->is_back_face(output.triangleIndex)) {
			r_fraction = start;
			r_normal = to_godot(b3RotateVector(p_transform.q, output.normal));
			r_triangle_index = output.triangleIndex;
			return true;
		}
		start += STEP_FRACTION;
	}

	return false;
}
