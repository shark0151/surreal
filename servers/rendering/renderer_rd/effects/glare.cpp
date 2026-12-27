/**************************************************************************/
/*  glare.cpp                                                               */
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

#include "glare.h"

#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

void Glare::_dispatch(Mode p_mode, RID p_source, RID p_dest, const Size2i &p_dest_size, float p_weight, float p_source_weight) {
	RID shader_rd = shader.version_get_shader(shader_version, p_mode);
	ERR_FAIL_COND(shader_rd.is_null());

	PushConstant push_constant;
	push_constant.texel_size[0] = 1.0 / p_dest_size.x;
	push_constant.texel_size[1] = 1.0 / p_dest_size.y;
	push_constant.weight = p_weight;
	push_constant.source_weight = p_source_weight;

	RD::Uniform u_source(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ sampler, p_source }));
	RD::Uniform u_dest(RD::UNIFORM_TYPE_IMAGE, 1, p_dest);

	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pipelines[p_mode].get_rid());
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, UniformSetCacheRD::get_singleton()->get_cache(shader_rd, 0, u_source, u_dest), 0);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(compute_list, p_dest_size.x, p_dest_size.y, 1);
	RD::get_singleton()->compute_list_end();
}

int Glare::process(Ref<RenderSceneBuffersRD> p_render_buffers, float p_intensity, float p_tan_half_fov) {
	// Finer than this it's no more than a loss of sharpness.
	const float MIN_ANGLE = 0.25;
	const int MAX_LEVELS = 16;

	const int mipmaps = MIN(int(p_render_buffers->get_texture_format(RB_SCOPE_BUFFERS, RB_TEX_BLUR_1).mipmaps), MAX_LEVELS);
	Size2i sizes[MAX_LEVELS];
	float weights[MAX_LEVELS];
	float sum = 0.0;
	int first = -1;
	int last = -1;
	for (int i = 0; i < mipmaps; i++) {
		sizes[i] = p_render_buffers->get_texture_slice_size(RB_SCOPE_BUFFERS, RB_TEX_BLUR_1, i);
		// How far a level's blur moves light on average, in degrees. In its own texels it's a little less for the finest.
		const float angle = Math::rad_to_deg(2.0f * p_tan_half_fov / sizes[i].y) * (i == 0 ? 0.76f : (i == 1 ? 1.25f : 1.35f));
		// CIE's formula, 10 / angle^3 + 5 / angle^2 (cd/m^2 per lx), for the light within one level, that is a factor 2 in angle.
		weights[i] = p_intensity * 0.001327f * (10.0f / angle + 5.0f);
		// Both ends fade, so that nothing jumps with the resolution or field of view.
		weights[i] *= CLAMP(Math::log2(angle / MIN_ANGLE) + 1.0f, 0.0f, 1.0f);
		weights[i] *= CLAMP(Math::log2(MIN(sizes[i].x, sizes[i].y) / 2.0f), 0.0f, 1.0f);
		if (weights[i] > 0.0) {
			first = first < 0 ? i : first;
			last = i;
			sum += weights[i];
		}
	}
	if (last < 1) {
		return -1;
	}
	if (sum > 1.0) {
		for (int i = first; i <= last; i++) {
			weights[i] /= sum;
		}
	}
	// One finer, so that small lights don't show the texels.
	first = MAX(first - 1, 0);

	for (uint32_t view = 0; view < p_render_buffers->get_view_count(); view++) {
		RID levels[MAX_LEVELS];
		for (int i = 0; i <= last; i++) {
			levels[i] = p_render_buffers->get_texture_slice(RB_SCOPE_BUFFERS, RB_TEX_BLUR_1, view, i);
		}
		_dispatch(MODE_DOWNSAMPLE_FIRST, p_render_buffers->get_internal_texture(view), levels[0], sizes[0]);
		for (int i = 1; i <= last; i++) {
			_dispatch(MODE_DOWNSAMPLE, levels[i - 1], levels[i], sizes[i]);
		}
		for (int i = last - 1; i >= first; i--) {
			_dispatch(MODE_UPSAMPLE, levels[i + 1], levels[i], sizes[i], weights[i], i == last - 1 ? weights[last] : 1.0f);
		}
	}
	return first;
}

Glare::Glare() {
	Vector<String> modes;
	modes.push_back("\n#define MODE_DOWNSAMPLE\n#define FIRST_PASS\n");
	modes.push_back("\n#define MODE_DOWNSAMPLE\n");
	modes.push_back("\n#define MODE_UPSAMPLE\n");
	shader.initialize(modes);
	shader_version = shader.version_create();
	for (int i = 0; i < MODE_MAX; i++) {
		pipelines[i].create_compute_pipeline(shader.version_get_shader(shader_version, i));
	}

	RD::SamplerState state;
	state.mag_filter = RD::SAMPLER_FILTER_LINEAR;
	state.min_filter = RD::SAMPLER_FILTER_LINEAR;
	state.repeat_u = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_BORDER;
	state.repeat_v = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_BORDER;
	state.border_color = RD::SAMPLER_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
	sampler = RD::get_singleton()->sampler_create(state);
}

Glare::~Glare() {
	for (int i = 0; i < MODE_MAX; i++) {
		pipelines[i].free();
	}
	RD::get_singleton()->free_rid(sampler);
	shader.version_free(shader_version);
}
