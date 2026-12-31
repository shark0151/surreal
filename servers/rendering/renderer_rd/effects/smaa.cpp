/**************************************************************************/
/*  smaa.cpp                                                              */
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

#include "smaa.h"

#include "core/config/project_settings.h"
#include "servers/rendering/renderer_rd/effects/smaa_area_tex.gen.h"
#include "servers/rendering/renderer_rd/effects/smaa_search_tex.gen.h"
#include "servers/rendering/renderer_rd/framebuffer_cache_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

SMAA::SMAA() {
	{
		// Initialize edge detection.
		Vector<String> smaa_modes;
		smaa_modes.push_back("\n");
		smaa_modes.push_back("\n#define MODE_FILMIC\n");
		smaa.edge_shader.initialize(smaa_modes);

		smaa.edge_shader_version = smaa.edge_shader.version_create();

		RD::PipelineDepthStencilState stencil_state = RD::PipelineDepthStencilState();
		stencil_state.enable_stencil = true;
		stencil_state.back_op.reference = 0xff;
		stencil_state.back_op.write_mask = 0xff;
		stencil_state.back_op.compare_mask = 0xff;
		stencil_state.back_op.pass = RD::STENCIL_OP_REPLACE;
		stencil_state.front_op.reference = 0xff;
		stencil_state.front_op.write_mask = 0xff;
		stencil_state.front_op.compare_mask = 0xff;
		stencil_state.front_op.pass = RD::STENCIL_OP_REPLACE;

		for (int i = SMAA_EDGE_DETECTION_COLOR; i <= SMAA_EDGE_DETECTION_FILMIC; i++) {
			smaa.pipelines[i].setup(smaa.edge_shader.version_get_shader(smaa.edge_shader_version, i), RD::RENDER_PRIMITIVE_TRIANGLES, RD::PipelineRasterizationState(), RD::PipelineMultisampleState(), stencil_state, RD::PipelineColorBlendState::create_disabled(), 0);
		}

		edge_detection_threshold = GLOBAL_GET("rendering/anti_aliasing/quality/smaa_edge_detection_threshold");
	}

	{
		// Initialize weight calculation.
		Vector<String> smaa_modes;
		smaa_modes.push_back("\n");
		smaa.weight_shader.initialize(smaa_modes);

		smaa.weight_shader_version = smaa.weight_shader.version_create();

		RD::PipelineDepthStencilState stencil_state;
		stencil_state.enable_stencil = true;
		stencil_state.back_op.reference = 0xff;
		stencil_state.back_op.compare_mask = 0xff;
		stencil_state.back_op.compare = RD::COMPARE_OP_EQUAL;
		stencil_state.front_op.reference = 0xff;
		stencil_state.front_op.compare_mask = 0xff;
		stencil_state.front_op.compare = RD::COMPARE_OP_EQUAL;

		for (int i = SMAA_WEIGHT_FULL; i <= SMAA_WEIGHT_FULL; i++) {
			smaa.pipelines[i].setup(smaa.weight_shader.version_get_shader(smaa.weight_shader_version, i - SMAA_WEIGHT_FULL), RD::RENDER_PRIMITIVE_TRIANGLES, RD::PipelineRasterizationState(), RD::PipelineMultisampleState(), stencil_state, RD::PipelineColorBlendState::create_disabled(), 0);
		}
	}

	{
		// Initialize color blending.
		Vector<String> smaa_modes;
		smaa_modes.push_back("\n");
		smaa_modes.push_back("\n#define MODE_OUTPUT\n");
		smaa.blend_shader.initialize(smaa_modes);

		smaa.blend_shader_version = smaa.blend_shader.version_create();

		for (int i = SMAA_BLENDING; i <= SMAA_OUTPUT; i++) {
			smaa.pipelines[i].setup(smaa.blend_shader.version_get_shader(smaa.blend_shader_version, i - SMAA_BLENDING), RD::RENDER_PRIMITIVE_TRIANGLES, RD::PipelineRasterizationState(), RD::PipelineMultisampleState(), RD::PipelineDepthStencilState(), RD::PipelineColorBlendState::create_disabled(), 0);
		}
	}

	{
		// Initialize the temporal passes.
		Vector<String> modes;
		modes.push_back("\n#define MODE_MOTION\n");
		modes.push_back("\n#define MODE_REPROJECT\n");
		modes.push_back("\n#define MODE_RESOLVE\n");
		modes.push_back("\n#define MODE_FILTER\n");
		smaa.temporal_shader.initialize(modes);

		smaa.temporal_shader_version = smaa.temporal_shader.version_create();

		for (int i = SMAA_TEMPORAL_MOTION; i <= SMAA_TEMPORAL_FILTER; i++) {
			const int attachments = i >= SMAA_TEMPORAL_RESOLVE ? 2 : 1;
			smaa.pipelines[i].setup(smaa.temporal_shader.version_get_shader(smaa.temporal_shader_version, i - SMAA_TEMPORAL_MOTION), RD::RENDER_PRIMITIVE_TRIANGLES, RD::PipelineRasterizationState(), RD::PipelineMultisampleState(), RD::PipelineDepthStencilState(), RD::PipelineColorBlendState::create_disabled(attachments), 0);
		}
	}

	{
		// Initialize SearchTex.
		RD::TextureFormat tf;
		tf.format = RD::DATA_FORMAT_R8_UNORM;
		tf.width = SEARCHTEX_WIDTH;
		tf.height = SEARCHTEX_HEIGHT;
		tf.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT;

		smaa.search_tex = RD::get_singleton()->texture_create(tf, RD::TextureView(), Vector<Vector<unsigned char>>{ Image(search_tex_png, sizeof(search_tex_png)).get_data() });
	}

	{
		// Initialize AreaTex.
		RD::TextureFormat tf;
		tf.format = RD::DATA_FORMAT_R8G8_UNORM;
		tf.width = AREATEX_WIDTH;
		tf.height = AREATEX_HEIGHT;
		tf.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT;

		smaa.area_tex = RD::get_singleton()->texture_create(tf, RD::TextureView(), Vector<Vector<unsigned char>>{ Image(area_tex_png, sizeof(area_tex_png)).get_data() });
	}

	{
		// Find smallest stencil texture format.
		if (RD::get_singleton()->texture_is_format_supported_for_usage(RD::DATA_FORMAT_D16_UNORM_S8_UINT, RD::TEXTURE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
			smaa.stencil_format = RD::DATA_FORMAT_D16_UNORM_S8_UINT;
		} else if (RD::get_singleton()->texture_is_format_supported_for_usage(RD::DATA_FORMAT_D24_UNORM_S8_UINT, RD::TEXTURE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
			smaa.stencil_format = RD::DATA_FORMAT_D24_UNORM_S8_UINT;
		} else {
			smaa.stencil_format = RD::DATA_FORMAT_D32_SFLOAT_S8_UINT;
		}
	}
}

SMAA::~SMAA() {
	RD::get_singleton()->free_rid(smaa.search_tex);
	RD::get_singleton()->free_rid(smaa.area_tex);

	smaa.edge_shader.version_free(smaa.edge_shader_version);
	smaa.weight_shader.version_free(smaa.weight_shader_version);
	smaa.blend_shader.version_free(smaa.blend_shader_version);
	smaa.temporal_shader.version_free(smaa.temporal_shader_version);
}

void SMAA::allocate_render_targets(Ref<RenderSceneBuffersRD> p_render_buffers) {
	RSE::ViewportScaling3DType scaling_type = RSE::scaling_3d_mode_type(p_render_buffers->get_scaling_3d_mode());
	bool use_upscaled_texture = p_render_buffers->has_upscaled_texture() && scaling_type == RSE::VIEWPORT_SCALING_3D_TYPE_TEMPORAL;
	Size2i full_size = use_upscaled_texture ? p_render_buffers->get_target_size() : p_render_buffers->get_internal_size();

	// As we're not clearing these, and render buffers will return the cached texture if it already exists,
	// we don't first check has_texture here.

	p_render_buffers->create_texture(RB_SCOPE_SMAA, RB_EDGES, RD::DATA_FORMAT_R8G8_UNORM, RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_COLOR_ATTACHMENT_BIT, RD::TEXTURE_SAMPLES_1, full_size, 1, 1, true, true);
	p_render_buffers->create_texture(RB_SCOPE_SMAA, RB_BLEND, RD::DATA_FORMAT_R8G8B8A8_UNORM, RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_COLOR_ATTACHMENT_BIT, RD::TEXTURE_SAMPLES_1, full_size, 1, 1, true, true);
	p_render_buffers->create_texture(RB_SCOPE_SMAA, RB_STENCIL, smaa.stencil_format, RD::TEXTURE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, RD::TEXTURE_SAMPLES_1, full_size, 1, 1, true, true);
}

void SMAA::process(Ref<RenderSceneBuffersRD> p_render_buffers, RID p_source_color, RID p_dst_framebuffer, bool p_use_debanding, bool p_linear_color, bool p_filmic, uint32_t p_view, const TemporalParameters *p_temporal) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);

	memset(&smaa.edge_push_constant, 0, sizeof(SMAAEdgePushConstant));
	memset(&smaa.weight_push_constant, 0, sizeof(SMAAWeightPushConstant));
	memset(&smaa.blend_push_constant, 0, sizeof(SMAABlendPushConstant));

	RSE::ViewportScaling3DType scaling_type = RSE::scaling_3d_mode_type(p_render_buffers->get_scaling_3d_mode());
	bool use_upscaled_texture = p_render_buffers->has_upscaled_texture() && scaling_type == RSE::VIEWPORT_SCALING_3D_TYPE_TEMPORAL;
	Size2i size = use_upscaled_texture ? p_render_buffers->get_target_size() : p_render_buffers->get_internal_size();
	Size2 inv_size = Size2(1.0f / (float)size.x, 1.0f / (float)size.y);

	smaa.edge_push_constant.inv_size[0] = inv_size.x;
	smaa.edge_push_constant.inv_size[1] = inv_size.y;
	smaa.edge_push_constant.threshold = edge_detection_threshold;
	smaa.edge_push_constant.linear_color = p_linear_color;

	smaa.weight_push_constant.inv_size[0] = inv_size.x;
	smaa.weight_push_constant.inv_size[1] = inv_size.y;
	smaa.weight_push_constant.size[0] = size.x;
	smaa.weight_push_constant.size[1] = size.y;

	smaa.blend_push_constant.inv_size[0] = inv_size.x;
	smaa.blend_push_constant.inv_size[1] = inv_size.y;
	smaa.blend_push_constant.use_debanding = p_use_debanding && !p_temporal;
	smaa.blend_push_constant.linear_color = p_linear_color;

	RID framebuffer = p_dst_framebuffer;
	if (p_temporal) {
		framebuffer = FramebufferCacheRD::get_singleton()->get_cache(begin_temporal(p_render_buffers, p_view));
	}

	RID linear_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);

	allocate_render_targets(p_render_buffers);
	RID edges_tex = p_render_buffers->get_texture(RB_SCOPE_SMAA, RB_EDGES);
	RID blend_tex = p_render_buffers->get_texture(RB_SCOPE_SMAA, RB_BLEND);
	RID stencil_buffer = p_render_buffers->get_texture(RB_SCOPE_SMAA, RB_STENCIL);

	RID edges_framebuffer = FramebufferCacheRD::get_singleton()->get_cache(edges_tex, stencil_buffer);
	RID blend_framebuffer = FramebufferCacheRD::get_singleton()->get_cache(blend_tex, stencil_buffer);

	RD::Uniform u_source_color;
	u_source_color.uniform_type = RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE;
	u_source_color.binding = 0;
	u_source_color.append_id(linear_sampler);
	u_source_color.append_id(p_source_color);

	RD::Uniform u_edges_texture;
	u_edges_texture.uniform_type = RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE;
	u_edges_texture.binding = 0;
	u_edges_texture.append_id(linear_sampler);
	u_edges_texture.append_id(edges_tex);

	RD::Uniform u_area_texture;
	u_area_texture.uniform_type = RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE;
	u_area_texture.binding = 0;
	u_area_texture.append_id(linear_sampler);
	u_area_texture.append_id(smaa.area_tex);

	RD::Uniform u_search_texture;
	u_search_texture.uniform_type = RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE;
	u_search_texture.binding = 1;
	u_search_texture.append_id(linear_sampler);
	u_search_texture.append_id(smaa.search_tex);

	RD::Uniform u_blend_texture;
	u_blend_texture.uniform_type = RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE;
	u_blend_texture.binding = 0;
	u_blend_texture.append_id(linear_sampler);
	u_blend_texture.append_id(blend_tex);

	{
		int mode = p_filmic ? SMAA_EDGE_DETECTION_FILMIC : SMAA_EDGE_DETECTION_COLOR;
		RID shader = smaa.edge_shader.version_get_shader(smaa.edge_shader_version, mode - SMAA_EDGE_DETECTION_COLOR);
		ERR_FAIL_COND(shader.is_null());

		RD::DrawListID draw_list = RD::get_singleton()->draw_list_begin(edges_framebuffer, RD::DRAW_CLEAR_COLOR_0 | RD::DRAW_CLEAR_STENCIL, Vector<Color>({ Color(0, 0, 0, 0) }), 1.0f, 0);
		RD::get_singleton()->draw_list_bind_render_pipeline(draw_list, smaa.pipelines[mode].get_render_pipeline(RD::INVALID_ID, RD::get_singleton()->framebuffer_get_format(edges_framebuffer), false, RD::get_singleton()->draw_list_get_current_pass()));
		RD::get_singleton()->draw_list_bind_uniform_set(draw_list, uniform_set_cache->get_cache(shader, 0, u_source_color), 0);

		RD::get_singleton()->draw_list_set_push_constant(draw_list, &smaa.edge_push_constant, sizeof(SMAAEdgePushConstant));
		RD::get_singleton()->draw_list_draw(draw_list, false, 1u, 3u);
		RD::get_singleton()->draw_list_end();
	}

	{
		int mode = SMAA_WEIGHT_FULL;
		RID shader = smaa.weight_shader.version_get_shader(smaa.weight_shader_version, mode - SMAA_WEIGHT_FULL);
		ERR_FAIL_COND(shader.is_null());

		RD::DrawListID draw_list = RD::get_singleton()->draw_list_begin(blend_framebuffer, RD::DRAW_CLEAR_COLOR_0, Vector<Color>({ Color(0, 0, 0, 0) }));
		RD::get_singleton()->draw_list_bind_render_pipeline(draw_list, smaa.pipelines[mode].get_render_pipeline(RD::INVALID_ID, RD::get_singleton()->framebuffer_get_format(blend_framebuffer), false, RD::get_singleton()->draw_list_get_current_pass()));
		RD::get_singleton()->draw_list_bind_uniform_set(draw_list, uniform_set_cache->get_cache(shader, 0, u_edges_texture), 0);
		RD::get_singleton()->draw_list_bind_uniform_set(draw_list, uniform_set_cache->get_cache(shader, 1, u_area_texture, u_search_texture), 1);

		RD::get_singleton()->draw_list_set_push_constant(draw_list, &smaa.weight_push_constant, sizeof(SMAAWeightPushConstant));
		RD::get_singleton()->draw_list_draw(draw_list, false, 1u, 3u);
		RD::get_singleton()->draw_list_end();
	}

	{
		int mode = SMAA_BLENDING;
		RID shader = smaa.blend_shader.version_get_shader(smaa.blend_shader_version, mode - SMAA_BLENDING);
		ERR_FAIL_COND(shader.is_null());

		RD::DrawListID draw_list = RD::get_singleton()->draw_list_begin(framebuffer, RD::DRAW_IGNORE_COLOR_0);
		RD::get_singleton()->draw_list_bind_render_pipeline(draw_list, smaa.pipelines[mode].get_render_pipeline(RD::INVALID_ID, RD::get_singleton()->framebuffer_get_format(framebuffer), false, RD::get_singleton()->draw_list_get_current_pass()));
		RD::get_singleton()->draw_list_bind_uniform_set(draw_list, uniform_set_cache->get_cache(shader, 0, u_source_color), 0);
		RD::get_singleton()->draw_list_bind_uniform_set(draw_list, uniform_set_cache->get_cache(shader, 1, u_blend_texture), 1);

		RD::get_singleton()->draw_list_set_push_constant(draw_list, &smaa.blend_push_constant, sizeof(SMAABlendPushConstant));
		RD::get_singleton()->draw_list_draw(draw_list, false, 1u, 3u);
		RD::get_singleton()->draw_list_end();
	}

	if (p_temporal) {
		process_temporal(p_render_buffers, p_dst_framebuffer, p_use_debanding, p_linear_color, p_view, *p_temporal);
	}
}

RID SMAA::begin_temporal(Ref<RenderSceneBuffersRD> p_render_buffers, uint32_t p_view) {
	Ref<TemporalFrames> frames;
	if (p_render_buffers->has_custom_data(RB_SCOPE_SMAA)) {
		frames = p_render_buffers->get_custom_data(RB_SCOPE_SMAA);
	} else {
		frames.instantiate();
		p_render_buffers->set_custom_data(RB_SCOPE_SMAA, frames);
	}

	const Size2i size = p_render_buffers->get_internal_size();
	if (frames->count == 0) {
		const uint32_t usage = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_COLOR_ATTACHMENT_BIT;
		for (int i = 0; i < 4; i++) {
			p_render_buffers->create_texture(RB_SCOPE_SMAA, luma_names[i], RD::DATA_FORMAT_R8_UNORM, usage);
		}
		for (int i = 0; i < 2; i++) {
			p_render_buffers->create_texture(RB_SCOPE_SMAA, frame_names[i], p_render_buffers->get_base_data_format(), usage);
			p_render_buffers->create_texture(RB_SCOPE_SMAA, history_names[i], RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage);
			p_render_buffers->create_texture(RB_SCOPE_SMAA, contrast_names[i], RD::DATA_FORMAT_R8_UNORM, usage);
			p_render_buffers->create_texture(RB_SCOPE_SMAA, motion_names[i], RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, (size + Size2i(1, 1)) / 2);
		}
		p_render_buffers->create_texture(RB_SCOPE_SMAA, RB_REPROJECTION, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, (size + Size2i(1, 1)) / 2);
		p_render_buffers->create_texture(RB_SCOPE_SMAA, RB_RESOLVED, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage);
	}
	if (p_view == 0) {
		frames->count++;
	}
	return p_render_buffers->get_texture_slice(RB_SCOPE_SMAA, frame_names[frames->count % 2], p_view, 0);
}

void SMAA::process_temporal(Ref<RenderSceneBuffersRD> p_render_buffers, RID p_dst_framebuffer, bool p_use_debanding, bool p_linear_color, uint32_t p_view, const TemporalParameters &p_temporal) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);

	Ref<TemporalFrames> frames = p_render_buffers->get_custom_data(RB_SCOPE_SMAA);
	const uint32_t frame = frames->count;
	const uint32_t current = frame % 2;
	const uint32_t previous = 1 - current;
	const Size2i size = p_render_buffers->get_internal_size();

	RID nearest = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID linear = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);

	auto texture = [&](const StringName &p_name) {
		return p_render_buffers->get_texture_slice(RB_SCOPE_SMAA, p_name, p_view, 0);
	};
	auto sampled = [&](uint32_t p_binding, RID p_sampler, RID p_texture) {
		return RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, p_binding, Vector<RID>({ p_sampler, p_texture }));
	};

	RD::Uniform u_reprojection = sampled(0, nearest, texture(RB_REPROJECTION));

	TemporalPushConstant push_constant = {};
	MaterialStorage::store_camera(p_temporal.reprojection, push_constant.reprojection);
	for (int i = 0; i < 4; i++) {
		push_constant.translation[i] = p_temporal.translation[i];
	}
	push_constant.size[0] = size.width;
	push_constant.size[1] = size.height;
	push_constant.z_near = p_temporal.z_near;
	push_constant.z_far = p_temporal.z_far;
	push_constant.orthogonal = p_temporal.orthogonal;
	push_constant.linear_color = p_linear_color;
	push_constant.reset = frame == 1;
	push_constant.delta_time = p_temporal.delta_time;

	auto draw = [&](SMAAMode p_mode, const Vector<RID> &p_targets, const LocalVector<RD::Uniform> &p_uniforms) {
		RID shader = smaa.temporal_shader.version_get_shader(smaa.temporal_shader_version, p_mode - SMAA_TEMPORAL_MOTION);
		RID framebuffer = FramebufferCacheRD::get_singleton()->get_cache_multipass(p_targets, Vector<RD::FramebufferPass>());
		RD::DrawListID draw_list = RD::get_singleton()->draw_list_begin(framebuffer, RD::DRAW_IGNORE_COLOR_ALL);
		RD::get_singleton()->draw_list_bind_render_pipeline(draw_list, smaa.pipelines[p_mode].get_render_pipeline(RD::INVALID_ID, RD::get_singleton()->framebuffer_get_format(framebuffer), false, RD::get_singleton()->draw_list_get_current_pass()));
		RD::get_singleton()->draw_list_bind_uniform_set(draw_list, uniform_set_cache->get_cache_vec(shader, 0, p_uniforms), 0);
		RD::get_singleton()->draw_list_set_push_constant(draw_list, &push_constant, sizeof(TemporalPushConstant));
		RD::get_singleton()->draw_list_draw(draw_list, false, 1u, 3u);
		RD::get_singleton()->draw_list_end();
	};

	draw(SMAA_TEMPORAL_MOTION, { texture(motion_names[current]) }, { sampled(0, nearest, p_temporal.depth), sampled(1, nearest, p_temporal.velocity) });
	draw(SMAA_TEMPORAL_REPROJECT, { texture(RB_REPROJECTION) }, { sampled(0, nearest, texture(motion_names[current])), sampled(1, nearest, texture(motion_names[previous])) });
	draw(SMAA_TEMPORAL_RESOLVE, { texture(RB_RESOLVED), texture(luma_names[frame % 4]) }, { u_reprojection, sampled(1, nearest, texture(frame_names[current])), sampled(2, linear, texture(frame_names[previous])), sampled(3, nearest, texture(luma_names[(frame + 3) % 4])), sampled(4, nearest, texture(luma_names[(frame + 2) % 4])), sampled(5, nearest, texture(luma_names[(frame + 1) % 4])) });
	draw(SMAA_TEMPORAL_FILTER, { texture(history_names[current]), texture(contrast_names[current]) }, { u_reprojection, sampled(1, nearest, texture(RB_RESOLVED)), sampled(2, linear, texture(history_names[previous])), sampled(3, nearest, texture(contrast_names[previous])) });

	smaa.blend_push_constant.use_debanding = p_use_debanding;
	RID shader = smaa.blend_shader.version_get_shader(smaa.blend_shader_version, SMAA_OUTPUT - SMAA_BLENDING);
	RD::DrawListID draw_list = RD::get_singleton()->draw_list_begin(p_dst_framebuffer, RD::DRAW_IGNORE_COLOR_0);
	RD::get_singleton()->draw_list_bind_render_pipeline(draw_list, smaa.pipelines[SMAA_OUTPUT].get_render_pipeline(RD::INVALID_ID, RD::get_singleton()->framebuffer_get_format(p_dst_framebuffer), false, RD::get_singleton()->draw_list_get_current_pass()));
	RD::get_singleton()->draw_list_bind_uniform_set(draw_list, uniform_set_cache->get_cache(shader, 0, sampled(0, nearest, texture(history_names[current]))), 0);
	RD::get_singleton()->draw_list_set_push_constant(draw_list, &smaa.blend_push_constant, sizeof(SMAABlendPushConstant));
	RD::get_singleton()->draw_list_draw(draw_list, false, 1u, 3u);
	RD::get_singleton()->draw_list_end();
}
