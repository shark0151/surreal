/**************************************************************************/
/*  fsr3.cpp                                                              */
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

#include "fsr3.h"

#include "core/io/image.h"
#include "core/io/marshalls.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

namespace RendererRD {

static constexpr uint32_t LANCZOS_WIDTH = 128;

static RID _create_texture(RD::DataFormat p_format, const Size2i &p_size, uint32_t p_mipmaps = 1, const Color &p_clear = Color(0, 0, 0, 0)) {
	RD::TextureFormat format;
	format.format = p_format;
	format.width = MAX(1, p_size.width);
	format.height = MAX(1, p_size.height);
	format.mipmaps = p_mipmaps;
	format.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
	if (p_format == RD::DATA_FORMAT_R32_UINT) {
		format.usage_bits |= RD::TEXTURE_USAGE_STORAGE_ATOMIC_BIT;
	}
	RID texture = RD::get_singleton()->texture_create(format, RD::TextureView());
	RD::get_singleton()->texture_clear(texture, p_clear, 0, p_mipmaps, 0, 1);
	return texture;
}

static Size2i _groups(const Size2i &p_size, int p_group_size) {
	return Size2i(MAX(1, Math::division_round_up(p_size.width, p_group_size)), MAX(1, Math::division_round_up(p_size.height, p_group_size)));
}

FSR3Context::~FSR3Context() {
	// The pyramid's levels are freed with it.
	for (RID rid : { constants_buffer, pyramid_buffer, sharpen_buffer,
				 accumulation[0], accumulation[1], luma[0], luma[1], luma_history[0], luma_history[1], upscaled[0], upscaled[1],
				 dilated_depth, dilated_velocity, previous_depth, farthest_depth, farthest_depth_half,
				 shading_change, new_locks, reactive_masks, pyramid, pyramid_counter, frame_info }) {
		RD::get_singleton()->free_rid(rid);
	}
}

FSR3Effect::FSR3Effect() {
	const String defines =
			"\n#define FFX_GPU\n"
			"#define FFX_GLSL 1\n"
			"#define FFX_FSR3UPSCALER_OPTION_LOW_RESOLUTION_MOTION_VECTORS 1\n"
			"#define FFX_FSR3UPSCALER_OPTION_HDR_COLOR_INPUT 1\n"
			"#define FFX_FSR3UPSCALER_OPTION_INVERTED_DEPTH 1\n"
			"#define FFX_FSR3UPSCALER_OPTION_REPROJECT_SAMPLERS_USE_DATA_HALF 1\n"
			"#define FFX_FSR3UPSCALER_OPTION_REPROJECT_USE_LANCZOS_TYPE 1\n";
	const String half = "\n#define FFX_HALF 1\n";
	const String sharpen = "\n#define FFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING 1\n";
	const int half_variant = RD::get_singleton()->has_feature(RD::SUPPORTS_HALF_FLOAT) ? 1 : 0;

	const auto setup = [&](Pass p_pass, ShaderRD &p_shader, const Vector<String> &p_variants, int p_variant) {
		p_shader.initialize(p_variants, defines);
		passes[p_pass].shader = &p_shader;
		passes[p_pass].version = p_shader.version_create();
		passes[p_pass].variant = p_variant;
	};
	// AMD's pyramids do nothing with 16-bit math.
	setup(PASS_LUMA_PYRAMID, shaders.luma_pyramid, { "" }, 0);
	setup(PASS_SHADING_CHANGE_PYRAMID, shaders.shading_change_pyramid, { "" }, 0);
	setup(PASS_SHARPEN, shaders.rcas, { "" }, 0);
	setup(PASS_PREPARE_INPUTS, shaders.prepare_inputs, { "", half }, half_variant);
	setup(PASS_SHADING_CHANGE, shaders.shading_change, { "", half }, half_variant);
	setup(PASS_PREPARE_REACTIVITY, shaders.prepare_reactivity, { "", half }, half_variant);
	setup(PASS_LUMA_INSTABILITY, shaders.luma_instability, { "", half }, half_variant);
	setup(PASS_ACCUMULATE, shaders.accumulate, { "", half, sharpen, half + sharpen }, half_variant);
	passes[PASS_ACCUMULATE_SHARPEN] = passes[PASS_ACCUMULATE];
	passes[PASS_ACCUMULATE_SHARPEN].variant += 2;

	RD::SamplerState sampler;
	samplers[0] = RD::get_singleton()->sampler_create(sampler);
	sampler.mag_filter = RD::SAMPLER_FILTER_LINEAR;
	sampler.min_filter = RD::SAMPLER_FILTER_LINEAR;
	sampler.mip_filter = RD::SAMPLER_FILTER_LINEAR;
	samplers[1] = RD::get_singleton()->sampler_create(sampler);

	Vector<uint8_t> data;
	data.resize(LANCZOS_WIDTH * sizeof(int16_t));
	int16_t *weights = (int16_t *)data.ptrw();
	for (uint32_t i = 0; i < LANCZOS_WIDTH; i++) {
		const float x = Math::PI * 2.0f * i / (LANCZOS_WIDTH - 1);
		weights[i] = int16_t(Math::round((i == 0 ? 1.0f : (Math::sin(x) / x) * (Math::sin(0.5f * x) / (0.5f * x))) * 32767.0f));
	}
	RD::TextureFormat format;
	format.format = RD::DATA_FORMAT_R16_SNORM;
	format.width = LANCZOS_WIDTH;
	format.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT;
	lanczos = RD::get_singleton()->texture_create(format, RD::TextureView(), { data });
}

FSR3Effect::~FSR3Effect() {
	for (int i = 0; i < PASS_MAX; i++) {
		if (i != PASS_ACCUMULATE_SHARPEN) {
			passes[i].shader->version_free(passes[i].version);
		}
	}
	RD::get_singleton()->free_rid(samplers[0]);
	RD::get_singleton()->free_rid(samplers[1]);
	RD::get_singleton()->free_rid(lanczos);
}

FSR3Context *FSR3Effect::create_context(Size2i p_internal_size, Size2i p_target_size) {
	FSR3Context *context = memnew(FSR3Context);
	const Size2i half_size = Size2i(MAX(1, p_internal_size.width / 2), MAX(1, p_internal_size.height / 2));

	FSR3Context::Constants &constants = context->constants;
	for (int i = 0; i < 2; i++) {
		constants.render_size[i] = constants.previous_render_size[i] = constants.max_render_size[i] = p_internal_size[i];
		constants.upscale_size[i] = constants.previous_upscale_size[i] = constants.max_upscale_size[i] = p_target_size[i];
		constants.downscale_factor[i] = float(p_internal_size[i]) / p_target_size[i];

		context->accumulation[i] = _create_texture(RD::DATA_FORMAT_R8_UNORM, p_internal_size);
		context->luma[i] = _create_texture(RD::DATA_FORMAT_R16_SFLOAT, p_internal_size);
		context->luma_history[i] = _create_texture(RD::DATA_FORMAT_R16G16B16A16_SFLOAT, p_internal_size);
		context->upscaled[i] = _create_texture(RD::DATA_FORMAT_R16G16B16A16_SFLOAT, p_target_size);
	}
	// AMD's jitter sequence is as long, see jitter_phase_count in renderer_viewport.cpp.
	constants.jitter_phase_count = float(int32_t(8.0f * Math::pow(float(p_target_size.width) / p_internal_size.width, 2.0f)));

	context->dilated_depth = _create_texture(RD::DATA_FORMAT_R32_SFLOAT, p_internal_size);
	context->dilated_velocity = _create_texture(RD::DATA_FORMAT_R16G16_SFLOAT, p_internal_size);
	context->previous_depth = _create_texture(RD::DATA_FORMAT_R32_UINT, p_internal_size);
	context->farthest_depth = _create_texture(RD::DATA_FORMAT_R16_SFLOAT, p_internal_size);
	context->farthest_depth_half = _create_texture(RD::DATA_FORMAT_R16_SFLOAT, half_size);
	context->shading_change = _create_texture(RD::DATA_FORMAT_R8_UNORM, half_size);
	context->new_locks = _create_texture(RD::DATA_FORMAT_R8_UNORM, p_target_size);
	context->reactive_masks = _create_texture(RD::DATA_FORMAT_R8G8B8A8_UNORM, p_internal_size);
	context->pyramid_counter = _create_texture(RD::DATA_FORMAT_R32_UINT, Size2i(1, 1));
	context->frame_info = _create_texture(RD::DATA_FORMAT_R32G32B32A32_SFLOAT, Size2i(1, 1), 1, Color(-1, 1, 0, 0));

	const uint32_t levels = MIN(FSR3Context::PYRAMID_LEVELS, uint32_t(Image::get_image_required_mipmaps(half_size.width, half_size.height, Image::FORMAT_R8)) + 1);
	context->pyramid = _create_texture(RD::DATA_FORMAT_R16G16_SFLOAT, half_size, levels);
	for (uint32_t i = 0; i < FSR3Context::PYRAMID_LEVELS; i++) {
		context->pyramid_levels[i] = i < levels ? RD::get_singleton()->texture_create_shared_from_slice(RD::TextureView(), context->pyramid, 0, i) : context->pyramid_levels[levels - 1];
	}

	context->pyramid_groups = _groups(p_internal_size, 64);
	struct {
		uint32_t levels;
		uint32_t groups;
		uint32_t group_offset[2] = {};
		uint32_t render_size[2];
		uint32_t pad[2] = {};
	} pyramid;
	pyramid.levels = MIN(12, Image::get_image_required_mipmaps(p_internal_size.width, p_internal_size.height, Image::FORMAT_R8));
	pyramid.groups = context->pyramid_groups.width * context->pyramid_groups.height;
	pyramid.render_size[0] = p_internal_size.width;
	pyramid.render_size[1] = p_internal_size.height;
	context->pyramid_buffer = RD::get_singleton()->uniform_buffer_create(sizeof(pyramid), Span<uint8_t>((const uint8_t *)&pyramid, sizeof(pyramid)));
	context->constants_buffer = RD::get_singleton()->uniform_buffer_create(sizeof(FSR3Context::Constants));
	context->sharpen_buffer = RD::get_singleton()->uniform_buffer_create(sizeof(uint32_t) * 4);
	return context;
}

void FSR3Effect::_run(Pass p_pass, const LocalVector<RD::Uniform> &p_uniforms, const Size2i &p_groups) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	RID shader = passes[p_pass].shader->version_get_shader(passes[p_pass].version, passes[p_pass].variant);
	if (passes[p_pass].pipeline.is_null()) {
		passes[p_pass].pipeline = RD::get_singleton()->compute_pipeline_create(shader);
	}

	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, passes[p_pass].pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache_vec(shader, 0, p_uniforms), 0);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list,
			uniform_set_cache->get_cache(shader, 1, RD::Uniform(RD::UNIFORM_TYPE_SAMPLER, 0, samplers[0]), RD::Uniform(RD::UNIFORM_TYPE_SAMPLER, 1, samplers[1])), 1);
	RD::get_singleton()->compute_list_dispatch(compute_list, p_groups.width, p_groups.height, 1);
	RD::get_singleton()->compute_list_end();
}

void FSR3Effect::upscale(const Parameters &p_params) {
	FSR3Context &context = *p_params.context;
	FSR3Context::Constants &constants = context.constants;
	const Size2i internal_size(constants.render_size[0], constants.render_size[1]);
	const Size2i target_size(constants.upscale_size[0], constants.upscale_size[1]);
	const bool sharpen = p_params.sharpness > 1e-6f;

	constants.previous_jitter[0] = constants.jitter[0];
	constants.previous_jitter[1] = constants.jitter[1];
	constants.jitter[0] = p_params.jitter.x;
	constants.jitter[1] = p_params.jitter.y;
	const float tan_half_fovy = Math::tan(0.5f * p_params.fovy);
	const float aspect = float(internal_size.width) / internal_size.height;
	const float depth_factor = p_params.z_near / (p_params.z_far - p_params.z_near);
	constants.device_to_view_depth[0] = -depth_factor;
	constants.device_to_view_depth[1] = depth_factor * p_params.z_far;
	constants.device_to_view_depth[2] = tan_half_fovy * aspect;
	constants.device_to_view_depth[3] = tan_half_fovy;
	constants.tan_half_fov = tan_half_fovy * aspect;
	constants.delta_time = CLAMP(p_params.delta_time, 0.0f, 1.0f);
	constants.frame_index = float(context.frame);
	constants.auto_exposure_scale = p_params.luminance.is_valid() ? p_params.auto_exposure_scale : 0.0f;
	MaterialStorage::store_camera(p_params.reprojection, constants.reprojection);
	RD::get_singleton()->buffer_update(context.constants_buffer, 0, sizeof(constants), &constants);

	// Farthest where nothing lands.
	RD::get_singleton()->texture_clear(context.previous_depth, Color(0, 0, 0, 0), 0, 1, 0, 1);

	const int last = context.frame & 1;
	const int now = 1 - last;
	context.frame++;

	const RID black = TextureStorage::get_singleton()->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_BLACK);
	const RID exposure = p_params.luminance.is_valid() ? p_params.luminance : black;
	const auto texture = [](uint32_t p_binding, RID p_texture) { return RD::Uniform(RD::UNIFORM_TYPE_TEXTURE, p_binding, p_texture); };
	const auto image = [](uint32_t p_binding, RID p_texture) { return RD::Uniform(RD::UNIFORM_TYPE_IMAGE, p_binding, p_texture); };
	const auto buffer = [](uint32_t p_binding, RID p_buffer) { return RD::Uniform(RD::UNIFORM_TYPE_UNIFORM_BUFFER, p_binding, p_buffer); };

	// The bindings are at the top of AMD's file for each pass.
	_run(PASS_PREPARE_INPUTS, { texture(0, p_params.velocity), texture(1, p_params.depth), texture(2, p_params.color), image(3, context.dilated_velocity), image(4, context.dilated_depth), image(5, context.previous_depth), image(6, context.farthest_depth), image(7, context.luma[now]), buffer(8, context.constants_buffer) }, _groups(internal_size, 8));

	LocalVector<RD::Uniform> luma_pyramid = { texture(0, context.luma[now]), texture(1, context.farthest_depth), image(2, context.pyramid_counter), image(3, context.frame_info) };
	for (uint32_t i = 0; i < FSR3Context::PYRAMID_LEVELS; i++) {
		luma_pyramid.push_back(image(4 + i, context.pyramid_levels[i]));
	}
	luma_pyramid.push_back(image(10, context.farthest_depth_half));
	luma_pyramid.push_back(buffer(11, context.constants_buffer));
	luma_pyramid.push_back(buffer(12, context.pyramid_buffer));
	_run(PASS_LUMA_PYRAMID, luma_pyramid, context.pyramid_groups);

	LocalVector<RD::Uniform> shading_change_pyramid = { texture(0, context.luma[now]), texture(1, context.luma[last]), texture(2, context.dilated_velocity), texture(3, exposure), image(4, context.pyramid_counter) };
	for (uint32_t i = 0; i < FSR3Context::PYRAMID_LEVELS; i++) {
		shading_change_pyramid.push_back(image(5 + i, context.pyramid_levels[i]));
	}
	shading_change_pyramid.push_back(buffer(11, context.constants_buffer));
	shading_change_pyramid.push_back(buffer(12, context.pyramid_buffer));
	_run(PASS_SHADING_CHANGE_PYRAMID, shading_change_pyramid, context.pyramid_groups);

	_run(PASS_SHADING_CHANGE, { texture(0, context.pyramid), image(1, context.shading_change), buffer(2, context.constants_buffer) }, _groups(internal_size / 2, 8));

	_run(PASS_PREPARE_REACTIVITY, { texture(0, context.previous_depth), texture(1, context.dilated_velocity), texture(2, context.dilated_depth), texture(3, p_params.reactive), texture(4, black), texture(5, context.accumulation[last]), texture(6, context.shading_change), texture(7, context.luma[now]), texture(8, exposure), image(9, context.reactive_masks), image(10, context.new_locks), image(11, context.accumulation[now]), buffer(12, context.constants_buffer) }, _groups(internal_size, 8));

	_run(PASS_LUMA_INSTABILITY, { texture(0, exposure), texture(1, context.reactive_masks), texture(2, context.dilated_velocity), texture(3, context.frame_info), texture(4, context.luma_history[last]), texture(5, context.farthest_depth_half), texture(6, context.luma[now]), image(7, context.luma_history[now]), image(8, context.farthest_depth), buffer(9, context.constants_buffer) }, _groups(internal_size, 8));

	_run(sharpen ? PASS_ACCUMULATE_SHARPEN : PASS_ACCUMULATE, { texture(0, exposure), texture(1, context.reactive_masks), texture(2, context.dilated_velocity), texture(3, context.upscaled[last]), texture(4, lanczos), texture(5, context.farthest_depth_half), texture(6, context.luma[now]), texture(7, context.farthest_depth), texture(8, p_params.color), image(9, context.upscaled[now]), image(10, p_params.output), image(11, context.new_locks), buffer(12, context.constants_buffer) }, _groups(target_size, 8));

	if (sharpen) {
		// As AMD's FsrRcasCon.
		const float strength = Math::pow(2.0f, 2.0f * p_params.sharpness - 2.0f);
		const uint32_t half = Math::make_half_float(strength);
		uint32_t config[4] = { 0, half | (half << 16), 0, 0 };
		encode_float(strength, (uint8_t *)config);
		RD::get_singleton()->buffer_update(context.sharpen_buffer, 0, sizeof(config), config);
		_run(PASS_SHARPEN, { texture(0, exposure), texture(1, context.upscaled[now]), image(2, p_params.output), buffer(3, context.constants_buffer), buffer(4, context.sharpen_buffer) }, _groups(target_size, 16));
	}
}

} // namespace RendererRD
