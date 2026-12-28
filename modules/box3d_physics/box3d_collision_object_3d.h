/**************************************************************************/
/*  box3d_collision_object_3d.h                                           */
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

#include "core/object/object_id.h"
#include "core/templates/local_vector.h"
#include "core/templates/rid.h"
#include "core/templates/self_list.h"

#include <box3d/box3d.h>

class Box3DArea3D;
class Box3DBody3D;
class Box3DCollisionObject3D;
class Box3DShape3D;
class Box3DSpace3D;

// The user data of every Box3D shape.
struct Box3DShapeInstance {
	Box3DCollisionObject3D *object = nullptr;
	Box3DShape3D *shape = nullptr;
	Transform3D transform;
	Box3DGeometry geometry;
	b3ShapeId id = b3_nullShapeId;
	int index = 0;
	bool disabled = false;
	bool dirty = true;

	static Box3DShapeInstance *from_id(b3ShapeId p_id) { return static_cast<Box3DShapeInstance *>(b3Shape_GetUserData(p_id)); }
};

class Box3DCollisionObject3D {
	friend class Box3DShape3D;

public:
	enum ObjectType : char {
		OBJECT_TYPE_BODY,
		OBJECT_TYPE_AREA,
	};

protected:
	SelfList<Box3DCollisionObject3D> dirty_element;

	LocalVector<Box3DShapeInstance *> shapes;

	RID rid;
	ObjectID instance_id;
	Box3DSpace3D *space = nullptr;
	b3BodyId body_id = b3_nullBodyId;

	// Without its scale. Only kept up to date outside of a space.
	Transform3D detached_transform;
	Vector3 scale = Vector3(1, 1, 1);

	uint32_t collision_layer = 1;
	uint32_t collision_mask = 1;

	ObjectType object_type;
	bool pickable = false;

	virtual b3BodyDef _make_body_def() const = 0;
	virtual b3ShapeDef _make_shape_def() const = 0;

	virtual void _shapes_committed() {}
	virtual void _space_changing() {}
	virtual void _space_changed() {}
	virtual void _filter_changed() {}

	void _create_shape(Box3DShapeInstance &r_instance);
	void _shape_dirtied(Box3DShapeInstance &r_instance);
	void _shapes_dirtied();
	void _update_shape_indices(int p_from);
	void _update_filter();

	// Returns true if the scale changed.
	bool _set_scale_from(Transform3D &r_transform);

	b3Filter _make_filter() const;

public:
	explicit Box3DCollisionObject3D(ObjectType p_object_type);
	virtual ~Box3DCollisionObject3D();

	bool is_body() const { return object_type == OBJECT_TYPE_BODY; }
	bool is_area() const { return object_type == OBJECT_TYPE_AREA; }

	Box3DBody3D *as_body();
	const Box3DBody3D *as_body() const;
	Box3DArea3D *as_area();
	const Box3DArea3D *as_area() const;

	RID get_rid() const { return rid; }
	void set_rid(const RID &p_rid) { rid = p_rid; }

	ObjectID get_instance_id() const { return instance_id; }
	void set_instance_id(ObjectID p_id) { instance_id = p_id; }

	b3BodyId get_body_id() const { return body_id; }

	Box3DSpace3D *get_space() const { return space; }
	void set_space(Box3DSpace3D *p_space);
	bool in_space() const { return space != nullptr; }

	uint32_t get_collision_layer() const { return collision_layer; }
	void set_collision_layer(uint32_t p_layer);

	uint32_t get_collision_mask() const { return collision_mask; }
	void set_collision_mask(uint32_t p_mask);

	bool can_collide_with(const Box3DCollisionObject3D &p_other) const { return (collision_mask & p_other.collision_layer) != 0; }

	bool is_pickable() const { return pickable; }
	void set_pickable(bool p_enabled) { pickable = p_enabled; }

	Vector3 get_scale() const { return scale; }
	Vector3 get_position() const;
	Transform3D get_transform_unscaled() const;
	Transform3D get_transform_scaled() const;
	b3WorldTransform get_box3d_transform() const;

	virtual Vector3 get_velocity_at_position(const Vector3 &p_position) const = 0;

	void add_shape(Box3DShape3D *p_shape, const Transform3D &p_transform, bool p_disabled);
	void remove_shape(const Box3DShape3D *p_shape);
	void remove_shape(int p_index);
	void clear_shapes();
	void shape_changed(const Box3DShape3D *p_shape);

	Box3DShape3D *get_shape(int p_index) const;
	void set_shape(int p_index, Box3DShape3D *p_shape);

	Transform3D get_shape_transform_scaled(int p_index) const;
	void set_shape_transform(int p_index, const Transform3D &p_transform);
	void set_shape_disabled(int p_index, bool p_disabled);

	int get_shape_count() const { return shapes.size(); }
	const LocalVector<Box3DShapeInstance *> &get_shape_instances() const { return shapes; }

	// Shapes are only rebuilt right before they're needed, as nodes tend to change them bit by bit.
	void commit_shapes();
	bool has_dirty_shapes() const { return dirty_element.in_list(); }

	String to_string() const;
};
