/**************************************************************************/
/*  fsr3.h                                                                */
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

#include "core/math/projection.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_accumulate_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_luma_instability_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_luma_pyramid_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_prepare_inputs_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_prepare_reactivity_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_rcas_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_shading_change_pass.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/fsr3/fsr3_shading_change_pyramid_pass.glsl.gen.h"
#include "servers/rendering/rendering_device.h"

namespace RendererRD {

// A view's: its history, and the textures the passes hand each other.
struct FSR3Context {
	// As cbFSR3UPSCALER_t in the shaders.
	struct Constants {
		int32_t render_size[2] = {};
		int32_t previous_render_size[2] = {};
		int32_t upscale_size[2] = {};
		int32_t previous_upscale_size[2] = {};
		int32_t max_render_size[2] = {};
		int32_t max_upscale_size[2] = {};
		float device_to_view_depth[4] = {};
		float jitter[2] = {};
		float previous_jitter[2] = {};
		float motion_vector_scale[2] = { 1.0f, 1.0f };
		float downscale_factor[2] = {};
		float motion_vector_jitter_cancellation[2] = {};
		float tan_half_fov = 0.0f;
		float jitter_phase_count = 0.0f;
		float delta_time = 0.0f;
		float delta_pre_exposure = 1.0f;
		float view_space_to_meters = 1.0f;
		float frame_index = 0.0f;
		float velocity_factor = 1.0f;
		float reactiveness_scale = 1.0f;
		float shading_change_scale = 1.0f;
		float accumulation_added_per_frame = 1.0f / 3.0f;
		float min_disocclusion_accumulation = -1.0f / 3.0f;
		float auto_exposure_scale = 0.0f; // 0 without auto exposure.
		float pad[2] = {};
		float reprojection[16] = {};
	};

	static constexpr uint32_t PYRAMID_LEVELS = 6;

	Constants constants;
	RID constants_buffer;
	RID pyramid_buffer;
	RID sharpen_buffer;
	Size2i pyramid_groups;
	uint32_t frame = 0;

	// The last frame's and this one's, taking turns.
	RID accumulation[2];
	RID luma[2];
	RID luma_history[2];
	RID upscaled[2];

	RID dilated_depth;
	RID dilated_velocity;
	RID previous_depth;
	RID farthest_depth; // Then the luma instability.
	RID farthest_depth_half;
	RID shading_change;
	RID new_locks;
	RID reactive_masks;
	RID pyramid;
	RID pyramid_levels[PYRAMID_LEVELS];
	RID pyramid_counter;
	RID frame_info;

	~FSR3Context();
};

// AMD's FSR 3.1 upscaling: what their ffx_fsr3upscaler.cpp does, on RenderingDevice.
class FSR3Effect {
public:
	struct Parameters {
		FSR3Context *context = nullptr;
		RID color;
		RID depth;
		RID velocity;
		RID reactive;
		RID luminance; // Of auto exposure, or none.
		RID output;
		float auto_exposure_scale = 1.0f;
		float sharpness = 0.0f; // 0 to 1, 0 for none.
		float z_near = 0.0f;
		float z_far = 0.0f;
		float fovy = 0.0f;
		Vector2 jitter;
		float delta_time = 0.0f;
		Projection reprojection;
	};

	FSR3Effect();
	~FSR3Effect();
	FSR3Context *create_context(Size2i p_internal_size, Size2i p_target_size);
	void upscale(const Parameters &p_params);

private:
	enum Pass {
		PASS_PREPARE_INPUTS,
		PASS_LUMA_PYRAMID,
		PASS_SHADING_CHANGE_PYRAMID,
		PASS_SHADING_CHANGE,
		PASS_PREPARE_REACTIVITY,
		PASS_LUMA_INSTABILITY,
		PASS_ACCUMULATE,
		PASS_ACCUMULATE_SHARPEN, // Leaves the output to the next.
		PASS_SHARPEN,
		PASS_MAX,
	};

	struct {
		Fsr3PrepareInputsPassShaderRD prepare_inputs;
		Fsr3LumaPyramidPassShaderRD luma_pyramid;
		Fsr3ShadingChangePyramidPassShaderRD shading_change_pyramid;
		Fsr3ShadingChangePassShaderRD shading_change;
		Fsr3PrepareReactivityPassShaderRD prepare_reactivity;
		Fsr3LumaInstabilityPassShaderRD luma_instability;
		Fsr3AccumulatePassShaderRD accumulate;
		Fsr3RcasPassShaderRD rcas;
	} shaders;

	struct {
		ShaderRD *shader = nullptr;
		RID version;
		int variant = 0;
		RID pipeline;
	} passes[PASS_MAX];

	RID samplers[2]; // Nearest and linear.
	RID lanczos;

	void _run(Pass p_pass, const LocalVector<RD::Uniform> &p_uniforms, const Size2i &p_groups);
};

} // namespace RendererRD
