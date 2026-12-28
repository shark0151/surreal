/**************************************************************************/
/*  box3d_project_settings.h                                              */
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

#include <cstdint>

enum Box3DJointWorldNode : int {
	BOX3D_JOINT_WORLD_NODE_A,
	BOX3D_JOINT_WORLD_NODE_B,
};

class Box3DProjectSettings {
public:
	static inline int substeps = 4;
	static inline int worker_threads = 0;
	static inline float contact_hertz = 30.0f;
	static inline float contact_damping_ratio = 10.0f;
	static inline float contact_push_speed = 3.0f;
	static inline float bounce_velocity_threshold = 1.0f;
	static inline bool sleep_allowed = true;
	static inline float sleep_velocity_threshold = 0.05f;

	static inline int motion_query_recovery_iterations = 4;
	static inline float motion_query_recovery_amount = 0.4f;

	static inline Box3DJointWorldNode joint_world_node = BOX3D_JOINT_WORLD_NODE_A;

	static inline float world_boundary_shape_size = 2000.0f;
	static inline float max_linear_velocity = 500.0f;

	static void register_settings();
	static void read_settings();
};
