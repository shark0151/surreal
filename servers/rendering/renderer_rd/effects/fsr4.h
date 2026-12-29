/**************************************************************************/
/*  fsr4.h                                                                */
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
#include "servers/rendering/renderer_rd/shaders/effects/fsr4_inputs.glsl.gen.h"
#include "servers/rendering/rendering_device.h"

namespace RendererRD {

// A viewport's: its history, and the inputs FSR 4 wants in other formats than Godot has them in.
struct FSR4Context {
	void *ffx = nullptr;
	RID depth;
	RID velocity;
	RID exposure;

	~FSR4Context();
};

// AMD's FSR 4, from a library beside the engine that speaks AMD's FSR API over Vulkan (LIBRARY in fsr4.cpp).
class FSR4Effect {
public:
	struct Parameters {
		FSR4Context *context = nullptr;
		Size2i internal_size;
		Size2i target_size;
		RID color;
		RID depth;
		RID velocity;
		RID luminance; // Of auto exposure, or none.
		RID output;
		float auto_exposure_scale = 1.0f;
		float z_near = 0.0f;
		float z_far = 0.0f;
		float fovy = 0.0f;
		Vector2 jitter;
		float delta_time = 0.0f;
		Projection reprojection;
	};

	// Whether the library is there and this GPU can run it. Loads it when first asked.
	static bool is_supported();

	FSR4Effect();
	~FSR4Effect();
	// Null if it can't be made.
	FSR4Context *create_context(Size2i p_internal_size, Size2i p_target_size);
	void upscale(const Parameters &p_params);

private:
	struct PushConstant {
		float reprojection[16];
		int32_t size[2];
		float auto_exposure_scale; // 0 without auto exposure.
		float pad;
	};

	Fsr4InputsShaderRD shader;
	RID shader_version;
	RID pipeline;
};

} // namespace RendererRD
