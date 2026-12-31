/**************************************************************************/
/*  smaa.h                                                                */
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

#include "servers/rendering/renderer_rd/pipeline_cache_rd.h"
#include "servers/rendering/renderer_rd/shaders/effects/smaa_blending.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/smaa_edge_detection.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/smaa_temporal.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/smaa_weight_calculation.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"

#define RB_SCOPE_SMAA SNAME("rb_smaa")

#define RB_EDGES SNAME("edges")
#define RB_BLEND SNAME("blend")
#define RB_STENCIL SNAME("stencil")
#define RB_REPROJECTION SNAME("reprojection")
#define RB_RESOLVED SNAME("resolved")

namespace RendererRD {

class SMAA {
private:
	enum SMAAMode {
		SMAA_EDGE_DETECTION_COLOR,
		SMAA_EDGE_DETECTION_FILMIC,
		SMAA_WEIGHT_FULL,
		SMAA_BLENDING,
		SMAA_OUTPUT,
		SMAA_TEMPORAL_MOTION,
		SMAA_TEMPORAL_REPROJECT,
		SMAA_TEMPORAL_RESOLVE,
		SMAA_TEMPORAL_FILTER,
		SMAA_MAX,
	};

	struct SMAAEdgePushConstant {
		float inv_size[2];
		float threshold;
		uint32_t linear_color;
	};

	struct SMAAWeightPushConstant {
		float inv_size[2];
		uint32_t size[2];

		float subsample_indices[4];
	};

	struct SMAABlendPushConstant {
		float inv_size[2];
		uint32_t use_debanding;
		uint32_t linear_color;
	};

	enum SMAABlendFlags {
		SMAA_BLEND_FLAG_USE_8_BIT_DEBANDING = (1 << 0),
		SMAA_BLEND_FLAG_USE_10_BIT_DEBANDING = (1 << 1),
	};

	// Filmic SMAA T2x.
	struct TemporalPushConstant {
		float reprojection[16];
		float translation[4];
		int32_t size[2];
		float z_near;
		float z_far;
		uint32_t orthogonal;
		uint32_t linear_color;
		uint32_t reset;
		float delta_time;
	};

	struct SMAAEffect {
		SMAAEdgePushConstant edge_push_constant;
		SmaaEdgeDetectionShaderRD edge_shader;
		RID edge_shader_version;

		SMAAWeightPushConstant weight_push_constant;
		SmaaWeightCalculationShaderRD weight_shader;
		RID weight_shader_version;

		SMAABlendPushConstant blend_push_constant;
		SmaaBlendingShaderRD blend_shader;
		RID blend_shader_version;

		RID search_tex;
		RID area_tex;

		RD::DataFormat stencil_format;

		PipelineCacheRD pipelines[SMAA_MAX];

		SmaaTemporalShaderRD temporal_shader;
		RID temporal_shader_version;
	} smaa;

	float edge_detection_threshold;

public:
	// What Filmic SMAA T2x needs to know of the frame.
	struct TemporalParameters {
		RID depth;
		RID velocity;
		// From this frame's clip space to the previous one's, without the camera's shift: how the camera turned, and how it
		// moved, which counts by one over the distance.
		Projection reprojection;
		Vector4 translation;
		float z_near = 0.0f;
		float z_far = 0.0f;
		bool orthogonal = false;
		float delta_time = 0.0f;
	};

	SMAA();
	~SMAA();

	void allocate_render_targets(Ref<RenderSceneBuffersRD> p_render_buffers);
	void process(Ref<RenderSceneBuffersRD> p_render_buffers, RID p_source_color, RID p_dst_framebuffer, bool p_use_debanding, bool p_linear_color, bool p_filmic, uint32_t p_view, const TemporalParameters *p_temporal = nullptr);

private:
	// How many frames a viewport has been drawn for: tells which of its textures are this frame's.
	class TemporalFrames : public RenderBufferCustomDataRD {
		GDCLASS(TemporalFrames, RenderBufferCustomDataRD);

	public:
		uint32_t count = 0;

		virtual void configure(RenderSceneBuffersRD *p_render_buffers) override { count = 0; }
		virtual void free_data() override { count = 0; }
	};

	const StringName frame_names[2] = { "frame_0", "frame_1" };
	const StringName motion_names[2] = { "motion_0", "motion_1" };
	const StringName history_names[2] = { "history_0", "history_1" };
	const StringName contrast_names[2] = { "contrast_0", "contrast_1" };
	const StringName luma_names[4] = { "luma_0", "luma_1", "luma_2", "luma_3" };

	RID begin_temporal(Ref<RenderSceneBuffersRD> p_render_buffers, uint32_t p_view);
	void process_temporal(Ref<RenderSceneBuffersRD> p_render_buffers, RID p_dst_framebuffer, bool p_use_debanding, bool p_linear_color, uint32_t p_view, const TemporalParameters &p_temporal);
};

} // namespace RendererRD
