/**************************************************************************/
/*  glare.h                                                                 */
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

#include "servers/rendering/renderer_rd/pipeline_deferred_rd.h"
#include "servers/rendering/renderer_rd/shaders/effects/glare.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"

namespace RendererRD {

// Light scattered inside the eye or lens, spread by angle as in the eye (CIE's glare formula).
class Glare {
	enum Mode {
		MODE_DOWNSAMPLE_FIRST,
		MODE_DOWNSAMPLE,
		MODE_UPSAMPLE,
		MODE_MAX,
	};

	struct PushConstant {
		float texel_size[2];
		float weight;
		float source_weight;
	};

	GlareShaderRD shader;
	RID shader_version;
	PipelineDeferredRD pipelines[MODE_MAX];
	RID sampler;

	void _dispatch(Mode p_mode, RID p_source, RID p_dest, const Size2i &p_dest_size, float p_weight = 1.0, float p_source_weight = 1.0);

public:
	// Writes to RB_TEX_BLUR_1 the scattered light, and in alpha the share of its own light that a pixel loses by it.
	// Returns the mipmap level that holds them, or -1 if there's nothing to add.
	int process(Ref<RenderSceneBuffersRD> p_render_buffers, float p_intensity, float p_tan_half_fov);

	Glare();
	~Glare();
};

} // namespace RendererRD
