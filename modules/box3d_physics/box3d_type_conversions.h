/**************************************************************************/
/*  box3d_type_conversions.h                                              */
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

#include "core/math/aabb.h"
#include "core/math/transform_3d.h"

#include <box3d/math_functions.h>

_FORCE_INLINE_ Vector3 to_godot(const b3Vec3 &p_vec) {
	return Vector3((real_t)p_vec.x, (real_t)p_vec.y, (real_t)p_vec.z);
}

#ifdef BOX3D_DOUBLE_PRECISION
_FORCE_INLINE_ Vector3 to_godot(const b3Pos &p_pos) {
	return Vector3((real_t)p_pos.x, (real_t)p_pos.y, (real_t)p_pos.z);
}
#endif

_FORCE_INLINE_ Quaternion to_godot(const b3Quat &p_quat) {
	return Quaternion((real_t)p_quat.v.x, (real_t)p_quat.v.y, (real_t)p_quat.v.z, (real_t)p_quat.s);
}

_FORCE_INLINE_ Basis to_godot(const b3Matrix3 &p_mat) {
	return Basis(to_godot(p_mat.cx), to_godot(p_mat.cy), to_godot(p_mat.cz));
}

_FORCE_INLINE_ Transform3D to_godot(const b3WorldTransform &p_transform) {
	return Transform3D(Basis(to_godot(p_transform.q)), to_godot(p_transform.p));
}

_FORCE_INLINE_ b3Vec3 to_box3d(const Vector3 &p_vec) {
	return b3Vec3{ (float)p_vec.x, (float)p_vec.y, (float)p_vec.z };
}

_FORCE_INLINE_ b3Pos to_box3d_pos(const Vector3 &p_vec) {
	b3Pos pos;
	pos.x = p_vec.x;
	pos.y = p_vec.y;
	pos.z = p_vec.z;
	return pos;
}

_FORCE_INLINE_ b3Quat to_box3d(const Quaternion &p_quat) {
	return b3Quat{ { (float)p_quat.x, (float)p_quat.y, (float)p_quat.z }, (float)p_quat.w };
}

// The basis has to be orthonormal.
_FORCE_INLINE_ b3Quat to_box3d_quat(const Basis &p_basis) {
	return to_box3d(p_basis.get_quaternion().normalized());
}

_FORCE_INLINE_ b3Matrix3 to_box3d_matrix(const Basis &p_basis) {
	return b3Matrix3{ to_box3d(p_basis.get_column(0)), to_box3d(p_basis.get_column(1)), to_box3d(p_basis.get_column(2)) };
}

_FORCE_INLINE_ b3Transform to_box3d(const Transform3D &p_transform) {
	return b3Transform{ to_box3d(p_transform.origin), to_box3d_quat(p_transform.basis) };
}

_FORCE_INLINE_ b3WorldTransform to_box3d_world(const Transform3D &p_transform) {
	b3WorldTransform transform;
	transform.p = to_box3d_pos(p_transform.origin);
	transform.q = to_box3d_quat(p_transform.basis);
	return transform;
}

// Splits off the scale and any shear, leaving a pure rotation.
_FORCE_INLINE_ Vector3 box3d_decompose_scale(Basis &r_basis) {
	Vector3 x = r_basis.get_column(Vector3::AXIS_X);
	Vector3 y = r_basis.get_column(Vector3::AXIS_Y);
	Vector3 z = r_basis.get_column(Vector3::AXIS_Z);

	const real_t x_dot_x = x.dot(x);
	y -= x * (y.dot(x) / x_dot_x);
	z -= x * (z.dot(x) / x_dot_x);
	const real_t y_dot_y = y.dot(y);
	z -= y * (z.dot(y) / y_dot_y);
	const real_t z_dot_z = z.dot(z);

	const Vector3 scale = SIGN(x.cross(y).dot(z)) * Vector3(Math::sqrt(x_dot_x), Math::sqrt(y_dot_y), Math::sqrt(z_dot_z));
	r_basis = Basis(x / scale.x, y / scale.y, z / scale.z);
	return scale;
}
