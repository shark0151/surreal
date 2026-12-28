/**************************************************************************/
/*  box3d_project_settings.cpp                                            */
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

#include "box3d_project_settings.h"

#include "core/config/project_settings.h"
#include "core/object/callable_mp.h"

void Box3DProjectSettings::register_settings() {
	GLOBAL_DEF(PropertyInfo(Variant::INT, "physics/box3d_physics_3d/simulation/substeps", PROPERTY_HINT_RANGE, U"1,16,or_greater"), 4);
	GLOBAL_DEF_RST(PropertyInfo(Variant::INT, "physics/box3d_physics_3d/simulation/worker_threads", PROPERTY_HINT_RANGE, U"0,32"), 0);
	GLOBAL_DEF(PropertyInfo(Variant::FLOAT, "physics/box3d_physics_3d/simulation/contact_hertz", PROPERTY_HINT_RANGE, U"1,240,0.1,or_greater,suffix:Hz"), 30.0f);
	GLOBAL_DEF(PropertyInfo(Variant::FLOAT, "physics/box3d_physics_3d/simulation/contact_damping_ratio", PROPERTY_HINT_RANGE, U"0,20,0.01,or_greater"), 10.0f);
	GLOBAL_DEF(PropertyInfo(Variant::FLOAT, "physics/box3d_physics_3d/simulation/contact_push_speed", PROPERTY_HINT_RANGE, U"0,10,0.01,or_greater,suffix:m/s"), 3.0f);
	GLOBAL_DEF(PropertyInfo(Variant::FLOAT, "physics/box3d_physics_3d/simulation/bounce_velocity_threshold", PROPERTY_HINT_RANGE, U"0,1,0.001,or_greater,suffix:m/s"), 1.0f);
	GLOBAL_DEF(PropertyInfo(Variant::BOOL, "physics/box3d_physics_3d/simulation/allow_sleep"), true);
	GLOBAL_DEF(PropertyInfo(Variant::FLOAT, "physics/box3d_physics_3d/simulation/sleep_velocity_threshold", PROPERTY_HINT_RANGE, U"0,1,0.001,or_greater,suffix:m/s"), 0.05f);

	GLOBAL_DEF(PropertyInfo(Variant::INT, "physics/box3d_physics_3d/motion_queries/recovery_iterations", PROPERTY_HINT_RANGE, U"1,8,or_greater"), 4);
	GLOBAL_DEF(PropertyInfo(Variant::FLOAT, "physics/box3d_physics_3d/motion_queries/recovery_amount", PROPERTY_HINT_RANGE, U"0,1,0.01"), 0.4f);

	GLOBAL_DEF(PropertyInfo(Variant::INT, "physics/box3d_physics_3d/joints/world_node", PROPERTY_HINT_ENUM, U"Node A,Node B"), BOX3D_JOINT_WORLD_NODE_A);

	GLOBAL_DEF_RST(PropertyInfo(Variant::FLOAT, "physics/box3d_physics_3d/limits/world_boundary_shape_size", PROPERTY_HINT_RANGE, U"2,2000,0.1,or_greater,suffix:m"), 2000.0f);
	GLOBAL_DEF_RST(PropertyInfo(Variant::FLOAT, "physics/box3d_physics_3d/limits/max_linear_velocity", PROPERTY_HINT_RANGE, U"0,500,0.01,or_greater,suffix:m/s"), 500.0f);

	read_settings();

	ProjectSettings::get_singleton()->connect("settings_changed", callable_mp_static(Box3DProjectSettings::read_settings));
}

void Box3DProjectSettings::read_settings() {
	substeps = MAX(1, (int)GLOBAL_GET("physics/box3d_physics_3d/simulation/substeps"));
	worker_threads = GLOBAL_GET("physics/box3d_physics_3d/simulation/worker_threads");
	contact_hertz = GLOBAL_GET("physics/box3d_physics_3d/simulation/contact_hertz");
	contact_damping_ratio = GLOBAL_GET("physics/box3d_physics_3d/simulation/contact_damping_ratio");
	contact_push_speed = GLOBAL_GET("physics/box3d_physics_3d/simulation/contact_push_speed");
	bounce_velocity_threshold = GLOBAL_GET("physics/box3d_physics_3d/simulation/bounce_velocity_threshold");
	sleep_allowed = GLOBAL_GET("physics/box3d_physics_3d/simulation/allow_sleep");
	sleep_velocity_threshold = GLOBAL_GET("physics/box3d_physics_3d/simulation/sleep_velocity_threshold");

	motion_query_recovery_iterations = GLOBAL_GET("physics/box3d_physics_3d/motion_queries/recovery_iterations");
	motion_query_recovery_amount = GLOBAL_GET("physics/box3d_physics_3d/motion_queries/recovery_amount");

	joint_world_node = (Box3DJointWorldNode)(int)GLOBAL_GET("physics/box3d_physics_3d/joints/world_node");

	world_boundary_shape_size = GLOBAL_GET("physics/box3d_physics_3d/limits/world_boundary_shape_size");
	max_linear_velocity = GLOBAL_GET("physics/box3d_physics_3d/limits/max_linear_velocity");
}
