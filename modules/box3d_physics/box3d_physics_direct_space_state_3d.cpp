/**************************************************************************/
/*  box3d_physics_direct_space_state_3d.cpp                               */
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

#include "box3d_physics_direct_space_state_3d.h"

#include "box3d_area_3d.h"
#include "box3d_body_3d.h"
#include "box3d_physics_server_3d.h"
#include "box3d_project_settings.h"
#include "box3d_shape_3d.h"
#include "box3d_space_3d.h"

// How far past the first contact the unsafe position of a cast is, which has to be enough to overlap.
constexpr float UNSAFE_DISTANCE = 0.001f;

constexpr float MIN_MOTION_MARGIN = 0.0001f;

#define ERR_FAIL_STEPPING_V(m_retval, m_name) \
	ERR_FAIL_COND_V_MSG(space->is_stepping(), m_retval, m_name " must not be called while the physics space is being stepped.")

template <typename TResult>
static void fill_shape_result(TResult &r_result, const Box3DShapeInstance &p_instance) {
	r_result.rid = p_instance.object->get_rid();
	r_result.collider_id = p_instance.object->get_instance_id();
	r_result.shape = p_instance.index;
}

static b3AABB get_swept_aabb(const Box3DGeometry &p_geometry, const b3WorldTransform &p_transform, const Vector3 &p_motion, float p_margin) {
	const b3AABB start = Box3DNarrowPhase::get_aabb(p_geometry, p_transform, p_margin);
	const b3Vec3 motion = to_box3d(p_motion);
	return b3AABB_Union(start, b3AABB{ b3Add(start.lowerBound, motion), b3Add(start.upperBound, motion) });
}

static float get_unsafe_fraction(float p_safe_fraction, const Vector3 &p_motion) {
	const real_t length = p_motion.length();
	return length > 0.0 ? MIN(p_safe_fraction + UNSAFE_DISTANCE / (float)length, 1.0f) : 1.0f;
}

bool Box3DPhysicsDirectSpaceState3D::_make_query_shape(const PS3DT::ShapeParameters &p_parameters, QueryShape &r_shape) const {
	const Box3DShape3D *shape = Box3DPhysicsServer3D::get_singleton()->get_shape(p_parameters.shape_rid);
	ERR_FAIL_NULL_V(shape, false);
	ERR_FAIL_COND_V_MSG(p_parameters.transform.basis.determinant() == 0.0f, false, "A shape query was passed an invalid transform. None of its axes may have a scale of zero.");

	Transform3D transform = p_parameters.transform;
	const Vector3 scale = box3d_decompose_scale(transform.basis);

	r_shape.geometry = shape->build(Transform3D(Basis::from_scale(scale)));
	r_shape.transform = to_box3d_world(transform);
	ERR_FAIL_COND_V_MSG(!r_shape.geometry.is_convex(), false, vformat("Only convex shapes can be used for shape queries when using Box3D. This was a %s.", shape->to_string()));
	return true;
}

void Box3DPhysicsDirectSpaceState3D::_find_shapes(const b3AABB &p_aabb, uint32_t p_collision_mask, bool p_collide_with_bodies, bool p_collide_with_areas, const HashSet<RID> &p_exclude, LocalVector<Box3DShapeInstance *> &r_instances) const {
	LocalVector<Box3DShapeInstance *> instances;
	space->query_aabb(p_aabb, p_collision_mask, instances);

	for (Box3DShapeInstance *instance : instances) {
		const Box3DCollisionObject3D *object = instance->object;
		if ((object->is_area() ? p_collide_with_areas : p_collide_with_bodies) && !p_exclude.has(object->get_rid())) {
			r_instances.push_back(instance);
		}
	}
}

void Box3DPhysicsDirectSpaceState3D::_find_shapes(const QueryShape &p_shape, const PS3DT::ShapeParameters &p_parameters, const Vector3 &p_motion, LocalVector<Box3DShapeInstance *> &r_instances) const {
	const b3AABB aabb = get_swept_aabb(p_shape.geometry, p_shape.transform, p_motion, p_parameters.margin);
	_find_shapes(aabb, p_parameters.collision_mask, p_parameters.collide_with_bodies, p_parameters.collide_with_areas, p_parameters.exclude, r_instances);
}

void Box3DPhysicsDirectSpaceState3D::_find_motion_shapes(const Box3DBody3D &p_body, const b3AABB &p_aabb, const PS3DT::MotionParameters &p_parameters, LocalVector<Box3DShapeInstance *> &r_instances) const {
	LocalVector<Box3DShapeInstance *> instances;
	space->query_aabb(p_aabb, p_body.get_collision_mask(), instances);

	for (Box3DShapeInstance *instance : instances) {
		const Box3DBody3D *body = instance->object->as_body();
		if (body == nullptr || body == &p_body) {
			continue;
		}
		if (p_parameters.exclude_bodies.has(body->get_rid()) || p_parameters.exclude_objects.has(body->get_instance_id())) {
			continue;
		}
		if (p_body.has_collision_exception(body->get_rid()) || body->has_collision_exception(p_body.get_rid())) {
			continue;
		}
		r_instances.push_back(instance);
	}
}

void Box3DPhysicsDirectSpaceState3D::_collide_shape(const QueryShape &p_shape, const PS3DT::ShapeParameters &p_parameters, LocalVector<ShapeContact> &r_contacts) const {
	LocalVector<Box3DShapeInstance *> instances;
	_find_shapes(p_shape, p_parameters, Vector3(), instances);

	LocalVector<Box3DContactPoint> points;
	for (const Box3DShapeInstance *instance : instances) {
		points.clear();
		Box3DNarrowPhase::collide(p_shape.geometry, p_shape.transform, instance->geometry, instance->object->get_box3d_transform(), p_parameters.margin, points);
		for (const Box3DContactPoint &point : points) {
			r_contacts.push_back(ShapeContact{ point, instance, nullptr });
		}
	}

	struct DepthComparator {
		bool operator()(const ShapeContact &p_a, const ShapeContact &p_b) const { return p_a.point.separation < p_b.point.separation; }
	};
	r_contacts.sort_custom<DepthComparator>();
}

void Box3DPhysicsDirectSpaceState3D::_collide_body(const Box3DBody3D &p_body, const b3WorldTransform &p_transform, const PS3DT::MotionParameters &p_parameters, float p_margin, LocalVector<ShapeContact> &r_contacts) const {
	LocalVector<Box3DShapeInstance *> instances;
	LocalVector<Box3DContactPoint> points;

	for (const Box3DShapeInstance *local_instance : p_body.get_shape_instances()) {
		if (!local_instance->geometry.is_valid()) {
			continue;
		}

		instances.clear();
		_find_motion_shapes(p_body, Box3DNarrowPhase::get_aabb(local_instance->geometry, p_transform, p_margin), p_parameters, instances);

		for (const Box3DShapeInstance *instance : instances) {
			points.clear();
			Box3DNarrowPhase::collide(local_instance->geometry, p_transform, instance->geometry, instance->object->get_box3d_transform(), p_margin, points);
			for (const Box3DContactPoint &point : points) {
				r_contacts.push_back(ShapeContact{ point, instance, local_instance });
			}
		}
	}

	struct DepthComparator {
		bool operator()(const ShapeContact &p_a, const ShapeContact &p_b) const { return p_a.point.separation < p_b.point.separation; }
	};
	r_contacts.sort_custom<DepthComparator>();
}

bool Box3DPhysicsDirectSpaceState3D::intersect_ray(const PS3DT::RayParameters &p_parameters, PS3DT::RayResult &r_result) {
	ERR_FAIL_STEPPING_V(false, "intersect_ray");

	if (p_parameters.collision_mask == 0) {
		return false;
	}

	space->commit_shapes();

	struct RayQuery {
		const PS3DT::RayParameters &parameters;
		const Box3DShapeInstance *instance = nullptr;
		Vector3 normal;
		real_t fraction = 1.0;
		int triangle_index = -1;

		// The ones whose closest hit is a back face, which might hide a front face.
		LocalVector<const Box3DShapeInstance *> back_face_hits;

		bool accepts(const Box3DShapeInstance &p_instance) const {
			const Box3DCollisionObject3D *object = p_instance.object;
			if (!(object->is_area() ? parameters.collide_with_areas : parameters.collide_with_bodies)) {
				return false;
			}
			return (!parameters.pick_ray || object->is_pickable()) && !parameters.exclude.has(object->get_rid());
		}

		static float add_hit(b3ShapeId p_shape_id, b3Pos p_point, b3Vec3 p_normal, float p_fraction, uint64_t p_material_id, int p_triangle_index, int p_child_index, void *p_context) {
			constexpr float IGNORE = -1.0f;

			RayQuery &query = *static_cast<RayQuery *>(p_context);
			const Box3DShapeInstance *instance = Box3DShapeInstance::from_id(p_shape_id);
			if (!query.accepts(*instance)) {
				return IGNORE;
			}

			// There is no normal if the ray starts inside of the shape.
			if (b3LengthSquared(p_normal) == 0.0f && !query.parameters.hit_from_inside) {
				return IGNORE;
			}

			if (instance->geometry.type == Box3DGeometry::TYPE_MESH && !query.parameters.hit_back_faces && instance->geometry.mesh->is_back_face(p_triangle_index)) {
				query.back_face_hits.push_back(instance);
				return IGNORE;
			}

			query.add_closest(*instance, p_fraction, to_godot(p_normal), p_triangle_index);
			return p_fraction;
		}

		void add_closest(const Box3DShapeInstance &p_instance, real_t p_fraction, const Vector3 &p_normal, int p_triangle_index) {
			if (instance == nullptr || p_fraction < fraction) {
				instance = &p_instance;
				normal = p_normal;
				fraction = p_fraction;
				triangle_index = p_triangle_index;
			}
		}
	};

	RayQuery query{ p_parameters };
	const Vector3 motion = p_parameters.to - p_parameters.from;
	b3World_CastRay(space->get_world_id(), to_box3d_pos(p_parameters.from), to_box3d(motion), Box3DSpace3D::make_query_filter(p_parameters.collision_mask), RayQuery::add_hit, &query);

	for (const Box3DShapeInstance *instance : query.back_face_hits) {
		real_t fraction = 1.0;
		Vector3 normal;
		int triangle_index = -1;
		if (Box3DNarrowPhase::ray_cast_front_faces(instance->geometry, instance->object->get_box3d_transform(), p_parameters.from, p_parameters.to, fraction, normal, triangle_index)) {
			query.add_closest(*instance, fraction, normal, triangle_index);
		}
	}

	if (query.instance == nullptr) {
		return false;
	}

	fill_shape_result(r_result, *query.instance);
	r_result.position = p_parameters.from + motion * query.fraction;
	r_result.normal = query.normal.dot(motion) > 0.0 ? -query.normal : query.normal;
	r_result.face_index = -1;
	if (query.triangle_index >= 0 && query.instance->shape->get_type() == PS3DE::SHAPE_CONCAVE_POLYGON) {
		r_result.face_index = query.instance->geometry.mesh->get_face_index(query.triangle_index);
	}

	return true;
}

int Box3DPhysicsDirectSpaceState3D::intersect_point(const PS3DT::PointParameters &p_parameters, PS3DT::ShapeResult *r_results, int p_result_max) {
	ERR_FAIL_STEPPING_V(0, "intersect_point");

	if (p_result_max == 0) {
		return 0;
	}

	space->commit_shapes();

	const b3Vec3 point = to_box3d(p_parameters.position);
	LocalVector<Box3DShapeInstance *> instances;
	_find_shapes(b3AABB{ point, point }, p_parameters.collision_mask, p_parameters.collide_with_bodies, p_parameters.collide_with_areas, p_parameters.exclude, instances);

	int count = 0;
	for (const Box3DShapeInstance *instance : instances) {
		if (count == p_result_max) {
			break;
		}
		if (Box3DNarrowPhase::contains_point(instance->geometry, instance->object->get_box3d_transform(), p_parameters.position)) {
			fill_shape_result(r_results[count++], *instance);
		}
	}
	return count;
}

int Box3DPhysicsDirectSpaceState3D::intersect_shape(const PS3DT::ShapeParameters &p_parameters, PS3DT::ShapeResult *r_results, int p_result_max) {
	ERR_FAIL_STEPPING_V(0, "intersect_shape");

	if (p_result_max == 0) {
		return 0;
	}

	space->commit_shapes();

	QueryShape shape;
	if (!_make_query_shape(p_parameters, shape)) {
		return 0;
	}

	LocalVector<Box3DShapeInstance *> instances;
	_find_shapes(shape, p_parameters, Vector3(), instances);

	int count = 0;
	for (const Box3DShapeInstance *instance : instances) {
		if (count == p_result_max) {
			break;
		}
		if (Box3DNarrowPhase::overlap(shape.geometry, shape.transform, instance->geometry, instance->object->get_box3d_transform(), p_parameters.margin)) {
			fill_shape_result(r_results[count++], *instance);
		}
	}
	return count;
}

bool Box3DPhysicsDirectSpaceState3D::cast_motion(const PS3DT::ShapeParameters &p_parameters, real_t &r_closest_safe, real_t &r_closest_unsafe, PS3DT::ShapeRestInfo *r_info) {
	ERR_FAIL_STEPPING_V(false, "cast_motion");
	ERR_FAIL_COND_V_MSG(r_info != nullptr, false, "Providing rest info as part of cast_motion is not supported when using Box3D.");

	space->commit_shapes();

	QueryShape shape;
	if (!_make_query_shape(p_parameters, shape)) {
		return false;
	}

	LocalVector<Box3DShapeInstance *> instances;
	_find_shapes(shape, p_parameters, p_parameters.motion, instances);

	float closest_fraction = 1.0f;
	bool hit = false;
	for (const Box3DShapeInstance *instance : instances) {
		float fraction = 1.0f;
		if (Box3DNarrowPhase::cast(shape.geometry, shape.transform, p_parameters.motion, instance->geometry, instance->object->get_box3d_transform(), p_parameters.margin, true, fraction)) {
			closest_fraction = MIN(closest_fraction, fraction);
			hit = true;
		}
	}

	r_closest_safe = closest_fraction;
	r_closest_unsafe = hit ? get_unsafe_fraction(closest_fraction, p_parameters.motion) : 1.0f;
	return true;
}

bool Box3DPhysicsDirectSpaceState3D::collide_shape(const PS3DT::ShapeParameters &p_parameters, Vector3 *r_results, int p_result_max, int &r_result_count) {
	r_result_count = 0;

	ERR_FAIL_STEPPING_V(false, "collide_shape");

	if (p_result_max == 0) {
		return false;
	}

	space->commit_shapes();

	QueryShape shape;
	if (!_make_query_shape(p_parameters, shape)) {
		return false;
	}

	LocalVector<ShapeContact> contacts;
	_collide_shape(shape, p_parameters, contacts);

	r_result_count = MIN((int)contacts.size(), p_result_max);
	for (int i = 0; i < r_result_count; i++) {
		const Box3DContactPoint &point = contacts[i].point;
		r_results[i * 2 + 0] = point.point_a + point.normal * p_parameters.margin;
		r_results[i * 2 + 1] = point.point_b;
	}
	return r_result_count > 0;
}

bool Box3DPhysicsDirectSpaceState3D::rest_info(const PS3DT::ShapeParameters &p_parameters, PS3DT::ShapeRestInfo *r_info) {
	ERR_FAIL_STEPPING_V(false, "get_rest_info");

	space->commit_shapes();

	QueryShape shape;
	if (!_make_query_shape(p_parameters, shape)) {
		return false;
	}

	LocalVector<ShapeContact> contacts;
	_collide_shape(shape, p_parameters, contacts);
	if (contacts.is_empty()) {
		return false;
	}

	const ShapeContact &contact = contacts[0];
	fill_shape_result(*r_info, *contact.instance);
	r_info->point = contact.point.point_b;
	r_info->normal = -contact.point.normal;
	r_info->linear_velocity = contact.instance->object->get_velocity_at_position(contact.point.point_b);
	return true;
}

Vector3 Box3DPhysicsDirectSpaceState3D::get_closest_point_to_object_volume(RID p_object, Vector3 p_point) const {
	ERR_FAIL_STEPPING_V(Vector3(), "get_closest_point_to_object_volume");

	space->commit_shapes();

	const Box3DPhysicsServer3D *physics_server = Box3DPhysicsServer3D::get_singleton();
	const Box3DCollisionObject3D *object = physics_server->get_area(p_object);
	if (object == nullptr) {
		object = physics_server->get_body(p_object);
	}
	ERR_FAIL_NULL_V(object, Vector3());
	ERR_FAIL_COND_V(object->get_space() != space, Vector3());

	Vector3 closest_point = object->get_position();
	real_t closest_distance = FLT_MAX;
	for (const Box3DShapeInstance *instance : object->get_shape_instances()) {
		Vector3 point;
		real_t distance = 0.0;
		if (Box3DNarrowPhase::closest_point(instance->geometry, object->get_box3d_transform(), p_point, point, distance) && distance < closest_distance) {
			closest_distance = distance;
			closest_point = point;
		}
	}
	return closest_point;
}

bool Box3DPhysicsDirectSpaceState3D::_body_motion_recover(const Box3DBody3D &p_body, const Transform3D &p_transform, const PS3DT::MotionParameters &p_parameters, float p_margin, Vector3 &r_recovery) const {
	bool recovered = false;

	LocalVector<ShapeContact> all_contacts;
	LocalVector<ShapeContact> contacts;

	for (int i = 0; i < Box3DProjectSettings::motion_query_recovery_iterations; i++) {
		all_contacts.clear();
		_collide_body(p_body, to_box3d_world(p_transform.translated(r_recovery)), p_parameters, p_margin, all_contacts);

		// Only the deepest point of each surface counts, no matter how many it touches at.
		contacts.clear();
		float combined_priority = 0.0f;
		for (const ShapeContact &contact : all_contacts) {
			bool duplicate = false;
			for (const ShapeContact &other : contacts) {
				duplicate = duplicate || (other.instance == contact.instance && other.local_instance == contact.local_instance && other.point.normal.dot(contact.point.normal) > 0.9999);
			}
			if (!duplicate) {
				contacts.push_back(contact);
				combined_priority += contact.instance->object->as_body()->get_collision_priority();
			}
		}

		if (contacts.is_empty()) {
			break;
		}
		recovered = true;

		const float average_priority = MAX(combined_priority / contacts.size(), (float)CMP_EPSILON);

		Vector3 recovery;
		for (const ShapeContact &contact : contacts) {
			const Vector3 &normal = contact.point.normal;
			const real_t depth = p_margin - contact.point.separation + normal.dot(recovery);
			if (depth > 0.0) {
				const float priority = contact.instance->object->as_body()->get_collision_priority() / average_priority;
				recovery -= normal * (depth * Box3DProjectSettings::motion_query_recovery_amount * priority);
			}
		}

		if (recovery == Vector3()) {
			break;
		}
		r_recovery += recovery;
	}

	return recovered;
}

bool Box3DPhysicsDirectSpaceState3D::_body_motion_cast(const Box3DBody3D &p_body, const Transform3D &p_transform, const PS3DT::MotionParameters &p_parameters, float &r_safe_fraction, float &r_unsafe_fraction) const {
	const Vector3 &motion = p_parameters.motion;
	const b3WorldTransform transform = to_box3d_world(p_transform);
	LocalVector<Box3DShapeInstance *> instances;
	bool hit = false;

	for (const Box3DShapeInstance *local_instance : p_body.get_shape_instances()) {
		if (!local_instance->geometry.is_valid()) {
			continue;
		}

		instances.clear();
		_find_motion_shapes(p_body, get_swept_aabb(local_instance->geometry, transform, motion, 0.0f), p_parameters, instances);

		for (const Box3DShapeInstance *instance : instances) {
			if (motion == Vector3()) {
				// Without motion, it's about whether the recovery was enough.
				if (Box3DNarrowPhase::overlap(local_instance->geometry, transform, instance->geometry, instance->object->get_box3d_transform())) {
					r_safe_fraction = 0.0f;
					r_unsafe_fraction = 0.0f;
					return true;
				}
				continue;
			}

			float fraction = 1.0f;
			if (Box3DNarrowPhase::cast(local_instance->geometry, transform, motion, instance->geometry, instance->object->get_box3d_transform(), 0.0f, false, fraction)) {
				r_safe_fraction = MIN(r_safe_fraction, fraction);
				hit = true;
			}
		}
	}

	r_unsafe_fraction = hit ? get_unsafe_fraction(r_safe_fraction, motion) : 1.0f;
	return hit;
}

bool Box3DPhysicsDirectSpaceState3D::_body_motion_collide(const Box3DBody3D &p_body, const Transform3D &p_transform, const PS3DT::MotionParameters &p_parameters, float p_margin, PS3DT::MotionResult *r_result) const {
	LocalVector<ShapeContact> contacts;
	_collide_body(p_body, to_box3d_world(p_transform), p_parameters, p_margin, contacts);

	const int max_collisions = MIN(p_parameters.max_collisions, PS3DT::MotionResult::MAX_COLLISIONS);
	const Vector3 direction = p_parameters.motion.normalized();

	int count = 0;
	for (const ShapeContact &contact : contacts) {
		if (count == max_collisions) {
			break;
		}

		const Vector3 normal = -contact.point.normal;
		if (direction != Vector3() && direction.dot(normal) >= -(real_t)CMP_EPSILON) {
			// Only surfaces that are in the way matter.
			continue;
		}

		if (r_result != nullptr) {
			const Box3DBody3D *collider = contact.instance->object->as_body();
			PS3DT::MotionCollision &collision = r_result->collisions[count];
			collision.position = contact.point.point_b;
			collision.normal = normal;
			collision.collider_velocity = collider->get_velocity_at_position(collision.position);
			collision.collider_angular_velocity = collider->get_angular_velocity();
			collision.depth = p_margin - contact.point.separation;
			collision.local_shape = contact.local_instance->index;
			collision.collider_id = collider->get_instance_id();
			collision.collider = collider->get_rid();
			collision.collider_shape = contact.instance->index;
		}
		count++;
	}

	if (r_result != nullptr) {
		r_result->collision_count = count;
	}
	return count > 0;
}

bool Box3DPhysicsDirectSpaceState3D::body_test_motion(const Box3DBody3D &p_body, const PS3DT::MotionParameters &p_parameters, PS3DT::MotionResult *r_result) const {
	ERR_FAIL_STEPPING_V(false, "body_test_motion (maybe from move_and_slide?)");
	ERR_FAIL_COND_V_MSG(p_parameters.from.basis.determinant() == 0.0f, false, vformat("body_test_motion (maybe from move_and_slide?) was passed an invalid transform along with body '%s'.", p_body.to_string()));

	space->commit_shapes();

	const float margin = MAX((float)p_parameters.margin, MIN_MOTION_MARGIN);

	Transform3D transform = p_parameters.from;
	(void)box3d_decompose_scale(transform.basis);

	Vector3 recovery;
	const bool recovered = _body_motion_recover(p_body, transform, p_parameters, margin, recovery);
	transform.origin += recovery;

	float safe_fraction = 1.0f;
	float unsafe_fraction = 1.0f;
	const bool hit = _body_motion_cast(p_body, transform, p_parameters, safe_fraction, unsafe_fraction);

	bool collided = false;
	if (hit || (recovered && p_parameters.recovery_as_collision)) {
		collided = _body_motion_collide(p_body, transform.translated(p_parameters.motion * unsafe_fraction), p_parameters, margin, r_result);
	}

	if (r_result == nullptr) {
		return collided;
	}

	if (collided) {
		r_result->travel = recovery + p_parameters.motion * safe_fraction;
		r_result->remainder = p_parameters.motion - p_parameters.motion * safe_fraction;
		r_result->collision_depth = r_result->collisions[0].depth;
		r_result->collision_safe_fraction = safe_fraction;
		r_result->collision_unsafe_fraction = unsafe_fraction;
	} else {
		r_result->travel = recovery + p_parameters.motion;
		r_result->remainder = Vector3();
		r_result->collision_depth = 0.0;
		r_result->collision_safe_fraction = 1.0;
		r_result->collision_unsafe_fraction = 1.0;
		r_result->collision_count = 0;
	}

	return collided;
}
