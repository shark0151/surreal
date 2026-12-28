/**************************************************************************/
/*  box3d_physics_direct_space_state_3d.h                                 */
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

#include "servers/physics_3d/physics_server_3d.h"

class Box3DBody3D;
class Box3DShape3D;
class Box3DSpace3D;
struct Box3DShapeInstance;

class Box3DPhysicsDirectSpaceState3D final : public PhysicsDirectSpaceState3D {
	GDCLASS(Box3DPhysicsDirectSpaceState3D, PhysicsDirectSpaceState3D)

	// A shape that isn't part of any body.
	struct QueryShape {
		Box3DGeometry geometry;
		b3WorldTransform transform;
	};

	struct ShapeContact {
		Box3DContactPoint point;
		const Box3DShapeInstance *instance = nullptr;
		const Box3DShapeInstance *local_instance = nullptr;
	};

	Box3DSpace3D *space = nullptr;

	static void _bind_methods() {}

	bool _make_query_shape(const PS3DT::ShapeParameters &p_parameters, QueryShape &r_shape) const;

	void _find_shapes(const b3AABB &p_aabb, uint32_t p_collision_mask, bool p_collide_with_bodies, bool p_collide_with_areas, const HashSet<RID> &p_exclude, LocalVector<Box3DShapeInstance *> &r_instances) const;
	void _find_shapes(const QueryShape &p_shape, const PS3DT::ShapeParameters &p_parameters, const Vector3 &p_motion, LocalVector<Box3DShapeInstance *> &r_instances) const;
	void _find_motion_shapes(const Box3DBody3D &p_body, const b3AABB &p_aabb, const PS3DT::MotionParameters &p_parameters, LocalVector<Box3DShapeInstance *> &r_instances) const;

	// The contacts are sorted by depth, deepest first.
	void _collide_shape(const QueryShape &p_shape, const PS3DT::ShapeParameters &p_parameters, LocalVector<ShapeContact> &r_contacts) const;
	void _collide_body(const Box3DBody3D &p_body, const b3WorldTransform &p_transform, const PS3DT::MotionParameters &p_parameters, float p_margin, LocalVector<ShapeContact> &r_contacts) const;

	bool _body_motion_recover(const Box3DBody3D &p_body, const Transform3D &p_transform, const PS3DT::MotionParameters &p_parameters, float p_margin, Vector3 &r_recovery) const;
	bool _body_motion_cast(const Box3DBody3D &p_body, const Transform3D &p_transform, const PS3DT::MotionParameters &p_parameters, float &r_safe_fraction, float &r_unsafe_fraction) const;
	bool _body_motion_collide(const Box3DBody3D &p_body, const Transform3D &p_transform, const PS3DT::MotionParameters &p_parameters, float p_margin, PS3DT::MotionResult *r_result) const;

public:
	Box3DPhysicsDirectSpaceState3D() = default;
	explicit Box3DPhysicsDirectSpaceState3D(Box3DSpace3D *p_space) :
			space(p_space) {}

	virtual bool intersect_ray(const PS3DT::RayParameters &p_parameters, PS3DT::RayResult &r_result) override;
	virtual int intersect_point(const PS3DT::PointParameters &p_parameters, PS3DT::ShapeResult *r_results, int p_result_max) override;
	virtual int intersect_shape(const PS3DT::ShapeParameters &p_parameters, PS3DT::ShapeResult *r_results, int p_result_max) override;
	virtual bool cast_motion(const PS3DT::ShapeParameters &p_parameters, real_t &r_closest_safe, real_t &r_closest_unsafe, PS3DT::ShapeRestInfo *r_info = nullptr) override;
	virtual bool collide_shape(const PS3DT::ShapeParameters &p_parameters, Vector3 *r_results, int p_result_max, int &r_result_count) override;
	virtual bool rest_info(const PS3DT::ShapeParameters &p_parameters, PS3DT::ShapeRestInfo *r_info) override;
	virtual Vector3 get_closest_point_to_object_volume(RID p_object, Vector3 p_point) const override;

	bool body_test_motion(const Box3DBody3D &p_body, const PS3DT::MotionParameters &p_parameters, PS3DT::MotionResult *r_result) const;
};
