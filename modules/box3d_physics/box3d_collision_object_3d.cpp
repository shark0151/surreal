/**************************************************************************/
/*  box3d_collision_object_3d.cpp                                         */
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

#include "box3d_collision_object_3d.h"

#include "box3d_area_3d.h"
#include "box3d_body_3d.h"
#include "box3d_physics_server_3d.h"
#include "box3d_project_settings.h"
#include "box3d_shape_3d.h"
#include "box3d_space_3d.h"

Box3DCollisionObject3D::Box3DCollisionObject3D(ObjectType p_object_type) :
		dirty_element(this),
		object_type(p_object_type) {
}

Box3DCollisionObject3D::~Box3DCollisionObject3D() {
	for (Box3DShapeInstance *instance : shapes) {
		instance->shape->remove_owner(this);
		memdelete(instance);
	}
}

Box3DBody3D *Box3DCollisionObject3D::as_body() {
	return is_body() ? static_cast<Box3DBody3D *>(this) : nullptr;
}

const Box3DBody3D *Box3DCollisionObject3D::as_body() const {
	return is_body() ? static_cast<const Box3DBody3D *>(this) : nullptr;
}

Box3DArea3D *Box3DCollisionObject3D::as_area() {
	return is_area() ? static_cast<Box3DArea3D *>(this) : nullptr;
}

const Box3DArea3D *Box3DCollisionObject3D::as_area() const {
	return is_area() ? static_cast<const Box3DArea3D *>(this) : nullptr;
}

b3Filter Box3DCollisionObject3D::_make_filter() const {
	// Two objects collide if either one's mask has the other's layer. The upper bits hold what's needed to test the
	// second direction.
	b3Filter filter = b3DefaultFilter();
	filter.categoryBits = (uint64_t)collision_layer | ((uint64_t)collision_mask << 32);
	filter.maskBits = (uint64_t)collision_mask | ((uint64_t)collision_layer << 32);
	return filter;
}

void Box3DCollisionObject3D::_create_shape(Box3DShapeInstance &r_instance) {
	const Box3DGeometry &geometry = r_instance.geometry;

	if (!geometry.is_convex() && is_body() && b3Body_GetType(body_id) == b3_dynamicBody) {
		WARN_PRINT_ONCE(vformat("Concave shapes and world boundaries on rigid bodies are not supported when using Box3D. The %s will not collide with anything.", r_instance.shape->to_string()));
		return;
	}

	b3ShapeDef def = _make_shape_def();
	def.userData = &r_instance;

	switch (geometry.type) {
		case Box3DGeometry::TYPE_SPHERE: {
			r_instance.id = b3CreateSphereShape(body_id, &def, &geometry.sphere);
		} break;
		case Box3DGeometry::TYPE_CAPSULE: {
			r_instance.id = b3CreateCapsuleShape(body_id, &def, &geometry.capsule);
		} break;
		case Box3DGeometry::TYPE_HULL: {
			r_instance.id = b3CreateHullShape(body_id, &def, geometry.hull->data);
		} break;
		case Box3DGeometry::TYPE_MESH: {
			r_instance.id = b3CreateMeshShape(body_id, &def, geometry.mesh->data, b3Vec3_one);
		} break;
		case Box3DGeometry::TYPE_PLANE: {
			// Box3D has no planes, so this is a large box right below it.
			const float half_size = Box3DProjectSettings::world_boundary_shape_size * 0.5f;
			b3Transform transform;
			transform.q = b3ComputeQuatBetweenUnitVectors(b3Vec3_axisY, to_box3d(geometry.plane.normal));
			transform.p = to_box3d(geometry.plane.get_center() - geometry.plane.normal * half_size);
			const b3BoxHull box = b3MakeTransformedBoxHull(half_size, half_size, half_size, transform);
			r_instance.id = b3CreateHullShape(body_id, &def, &box.base);
		} break;
		default: {
		} break;
	}
}

void Box3DCollisionObject3D::_shape_dirtied(Box3DShapeInstance &r_instance) {
	r_instance.dirty = true;
	if (space != nullptr && !dirty_element.in_list()) {
		space->add_dirty_object(&dirty_element);
	}
}

void Box3DCollisionObject3D::_shapes_dirtied() {
	for (Box3DShapeInstance *instance : shapes) {
		_shape_dirtied(*instance);
	}
}

void Box3DCollisionObject3D::_update_shape_indices(int p_from) {
	for (int i = p_from; i < (int)shapes.size(); i++) {
		shapes[i]->index = i;
	}
}

void Box3DCollisionObject3D::_update_filter() {
	const b3Filter filter = _make_filter();
	for (const Box3DShapeInstance *instance : shapes) {
		if (B3_IS_NON_NULL(instance->id)) {
			b3Shape_SetFilter(instance->id, filter, true);
		}
	}
	_filter_changed();
}

bool Box3DCollisionObject3D::_set_scale_from(Transform3D &r_transform) {
	if (unlikely(r_transform.basis.determinant() == 0.0f)) {
		WARN_PRINT(vformat("An invalid transform was passed to '%s'. One or more axes have a scale of zero. The basis will be treated as identity.", to_string()));
		r_transform.basis = Basis();
	}

	const Vector3 new_scale = box3d_decompose_scale(r_transform.basis);

	// An exact comparison would rebuild the shapes all the time, due to rounding.
	if (scale.is_equal_approx(new_scale)) {
		return false;
	}

	scale = new_scale;
	_shapes_dirtied();
	return true;
}

void Box3DCollisionObject3D::set_space(Box3DSpace3D *p_space) {
	if (space == p_space) {
		return;
	}

	if (space != nullptr) {
		_space_changing();

		detached_transform = get_transform_unscaled();
		if (dirty_element.in_list()) {
			dirty_element.remove_from_list();
		}
		b3DestroyBody(body_id);
		body_id = b3_nullBodyId;
		for (Box3DShapeInstance *instance : shapes) {
			instance->id = b3_nullShapeId;
			instance->geometry = Box3DGeometry();
			instance->dirty = true;
		}
	}

	space = p_space;

	if (space != nullptr) {
		b3BodyDef def = _make_body_def();
		const b3WorldTransform transform = to_box3d_world(detached_transform);
		def.position = transform.p;
		def.rotation = transform.q;
		def.userData = this;
		body_id = b3CreateBody(space->get_world_id(), &def);

		_shapes_dirtied();
		_space_changed();
	}
}

void Box3DCollisionObject3D::set_collision_layer(uint32_t p_layer) {
	if (p_layer != collision_layer) {
		collision_layer = p_layer;
		_update_filter();
	}
}

void Box3DCollisionObject3D::set_collision_mask(uint32_t p_mask) {
	if (p_mask != collision_mask) {
		collision_mask = p_mask;
		_update_filter();
	}
}

Vector3 Box3DCollisionObject3D::get_position() const {
	return in_space() ? to_godot(b3Body_GetPosition(body_id)) : detached_transform.origin;
}

Transform3D Box3DCollisionObject3D::get_transform_unscaled() const {
	return in_space() ? to_godot(b3Body_GetTransform(body_id)) : detached_transform;
}

Transform3D Box3DCollisionObject3D::get_transform_scaled() const {
	return get_transform_unscaled().scaled_local(scale);
}

b3WorldTransform Box3DCollisionObject3D::get_box3d_transform() const {
	return in_space() ? b3Body_GetTransform(body_id) : to_box3d_world(detached_transform);
}

void Box3DCollisionObject3D::add_shape(Box3DShape3D *p_shape, const Transform3D &p_transform, bool p_disabled) {
	Box3DShapeInstance *instance = memnew(Box3DShapeInstance);
	instance->object = this;
	instance->shape = p_shape;
	instance->transform = p_transform;
	instance->index = shapes.size();
	instance->disabled = p_disabled;
	shapes.push_back(instance);
	p_shape->add_owner(this);
	_shape_dirtied(*instance);
}

void Box3DCollisionObject3D::remove_shape(const Box3DShape3D *p_shape) {
	for (int i = shapes.size() - 1; i >= 0; i--) {
		if (shapes[i]->shape == p_shape) {
			remove_shape(i);
		}
	}
}

void Box3DCollisionObject3D::remove_shape(int p_index) {
	ERR_FAIL_INDEX(p_index, (int)shapes.size());

	Box3DShapeInstance *instance = shapes[p_index];

	// Makes sure that the mass is updated, even if no other shape changes.
	_shape_dirtied(*instance);

	if (B3_IS_NON_NULL(instance->id)) {
		b3DestroyShape(instance->id, false);
	}
	instance->shape->remove_owner(this);
	shapes.remove_at(p_index);
	memdelete(instance);
	_update_shape_indices(p_index);
}

void Box3DCollisionObject3D::clear_shapes() {
	for (int i = shapes.size() - 1; i >= 0; i--) {
		remove_shape(i);
	}
}

void Box3DCollisionObject3D::shape_changed(const Box3DShape3D *p_shape) {
	for (Box3DShapeInstance *instance : shapes) {
		if (instance->shape == p_shape) {
			_shape_dirtied(*instance);
		}
	}
}

Box3DShape3D *Box3DCollisionObject3D::get_shape(int p_index) const {
	ERR_FAIL_INDEX_V(p_index, (int)shapes.size(), nullptr);
	return shapes[p_index]->shape;
}

void Box3DCollisionObject3D::set_shape(int p_index, Box3DShape3D *p_shape) {
	ERR_FAIL_INDEX(p_index, (int)shapes.size());

	Box3DShapeInstance *instance = shapes[p_index];
	p_shape->add_owner(this);
	instance->shape->remove_owner(this);
	instance->shape = p_shape;
	_shape_dirtied(*instance);
}

Transform3D Box3DCollisionObject3D::get_shape_transform_scaled(int p_index) const {
	ERR_FAIL_INDEX_V(p_index, (int)shapes.size(), Transform3D());
	return shapes[p_index]->transform;
}

void Box3DCollisionObject3D::set_shape_transform(int p_index, const Transform3D &p_transform) {
	ERR_FAIL_INDEX(p_index, (int)shapes.size());

	Box3DShapeInstance *instance = shapes[p_index];
	if (instance->transform != p_transform) {
		instance->transform = p_transform;
		_shape_dirtied(*instance);
	}
}

void Box3DCollisionObject3D::set_shape_disabled(int p_index, bool p_disabled) {
	ERR_FAIL_INDEX(p_index, (int)shapes.size());

	Box3DShapeInstance *instance = shapes[p_index];
	if (instance->disabled != p_disabled) {
		instance->disabled = p_disabled;
		_shape_dirtied(*instance);
	}
}

void Box3DCollisionObject3D::commit_shapes() {
	if (!dirty_element.in_list()) {
		return;
	}
	dirty_element.remove_from_list();

	for (Box3DShapeInstance *instance : shapes) {
		if (!instance->dirty) {
			continue;
		}
		instance->dirty = false;

		// Box3D doesn't copy meshes, so the shape has to go before its geometry does.
		if (B3_IS_NON_NULL(instance->id)) {
			b3DestroyShape(instance->id, false);
			instance->id = b3_nullShapeId;
		}
		instance->geometry = Box3DGeometry();

		if (!instance->disabled) {
			instance->geometry = instance->shape->build(Transform3D(Basis::from_scale(scale)) * instance->transform);
			if (instance->geometry.is_valid()) {
				_create_shape(*instance);
			}
		}
	}

	_shapes_committed();
}

String Box3DCollisionObject3D::to_string() const {
	if (Box3DPhysicsServer3D::get_singleton()->is_on_separate_thread()) {
		return "<unknown>"; // `Object::to_string` isn't thread-safe.
	}
	Object *instance = ObjectDB::get_instance(instance_id);
	return instance != nullptr ? instance->to_string() : "<unknown>";
}
