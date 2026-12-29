/**************************************************************************/
/*  fsr4.cpp                                                              */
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

#include "fsr4.h"

#include "core/io/file_access.h"
#include "core/os/os.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

#if defined(VULKAN_ENABLED) && defined(LINUXBSD_ENABLED)
#define FSR4_ENABLED

#include "drivers/vulkan/godot_vulkan.h"

GODOT_CLANG_WARNING_PUSH_AND_IGNORE("-Wmacro-redefined")
#define __declspec(m_attribute) // The API's entry points are looked up by name.
#include "thirdparty/amd-fidelityfx-api/api/include/vk/ffx_api_vk.h"
#include "thirdparty/amd-fidelityfx-api/upscalers/include/ffx_upscale.h"
#undef __declspec
GODOT_CLANG_WARNING_POP
#endif

namespace RendererRD {

#ifdef FSR4_ENABLED

static const char *LIBRARY = "amd_fidelityfx_upscaler_vk.so";

static struct {
	PfnFfxCreateContext create_context = nullptr;
	PfnFfxDestroyContext destroy_context = nullptr;
	PfnFfxQuery query = nullptr;
	PfnFfxDispatch dispatch = nullptr;
} ffx;

static VkDeviceContext _device_context() {
	VkDeviceContext context = {};
	context.vkDevice = (VkDevice)RD::get_singleton()->get_driver_resource(RD::DRIVER_RESOURCE_LOGICAL_DEVICE);
	context.vkPhysicalDevice = (VkPhysicalDevice)RD::get_singleton()->get_driver_resource(RD::DRIVER_RESOURCE_PHYSICAL_DEVICE);
	context.vkDeviceProcAddr = vkGetDeviceProcAddr;
	return context;
}

static bool _load_library() {
	if (!RD::get_singleton()->has_feature(RD::SUPPORTS_FSR4)) {
		return false;
	}
	const String path = OS::get_singleton()->get_executable_path().get_base_dir().path_join(LIBRARY);
	if (!FileAccess::exists(path)) {
		return false;
	}
	// The other kind of network, for RDNA 4, needs device features the engine doesn't turn on.
	if (!OS::get_singleton()->has_environment("FSR4UP_INT8")) {
		OS::get_singleton()->set_environment("FSR4UP_INT8", "1");
	}
	void *library = nullptr;
	if (OS::get_singleton()->open_dynamic_library(path, library) != OK) {
		return false;
	}
	const Pair<const char *, void **> functions[] = {
		{ "ffxCreateContext", (void **)&ffx.create_context },
		{ "ffxDestroyContext", (void **)&ffx.destroy_context },
		{ "ffxQuery", (void **)&ffx.query },
		{ "ffxDispatch", (void **)&ffx.dispatch },
	};
	for (const Pair<const char *, void **> &E : functions) {
		if (OS::get_singleton()->get_dynamic_library_symbol_handle(library, E.first, *E.second) != OK) {
			return false;
		}
	}

	VkDeviceContext device = _device_context();
	uint64_t count = 0;
	ffxQueryDescGetVersions versions = {};
	versions.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
	versions.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
	versions.device = &device;
	versions.outputCount = &count;
	return ffx.query(nullptr, &versions.header) == FFX_API_RETURN_OK && count > 0;
}

static FfxApiResource _get_resource(RID p_texture, const Size2i &p_size, uint32_t p_format, uint32_t p_state) {
	FfxApiResource resource = {};
	resource.resource = (void *)RD::get_singleton()->get_driver_resource(RD::DRIVER_RESOURCE_TEXTURE, p_texture);
	resource.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
	resource.description.format = p_format;
	resource.description.width = p_size.width;
	resource.description.height = p_size.height;
	resource.description.depth = 1;
	resource.description.mipCount = 1;
	resource.state = p_state;
	return resource;
}

struct FSR4Dispatch {
	ffxContext context = nullptr;
	ffxDispatchDescUpscale desc = {};
};

static void _dispatch(RDD *p_driver, RDD::CommandBufferID p_command_buffer, void *p_userdata) {
	FSR4Dispatch *dispatch = (FSR4Dispatch *)p_userdata;
	dispatch->desc.commandList = (void *)p_driver->get_resource_native_handle(RDD::DRIVER_RESOURCE_COMMAND_BUFFER, p_command_buffer);
	ffxReturnCode_t result = ffx.dispatch(&dispatch->context, &dispatch->desc.header);
	memdelete(dispatch);
	ERR_FAIL_COND_MSG(result != FFX_API_RETURN_OK, vformat("FSR 4 failed to upscale a frame (error %d).", result));
}

#endif // FSR4_ENABLED

FSR4Context::~FSR4Context() {
#ifdef FSR4_ENABLED
	if (ffx) {
		// Reading back a buffer waits for the frames still using it.
		RID buffer = RD::get_singleton()->storage_buffer_create(4);
		RD::get_singleton()->buffer_get_data(buffer);
		RD::get_singleton()->free_rid(buffer);
		RendererRD::ffx.destroy_context(&ffx, nullptr);
	}
#endif
	for (RID texture : { depth, velocity, exposure }) {
		if (texture.is_valid()) {
			RD::get_singleton()->free_rid(texture);
		}
	}
}

bool FSR4Effect::is_supported() {
#ifdef FSR4_ENABLED
	static const bool supported = _load_library();
	return supported;
#else
	return false;
#endif
}

FSR4Effect::FSR4Effect() {
	shader.initialize({ "" });
	shader_version = shader.version_create();
}

FSR4Effect::~FSR4Effect() {
	shader.version_free(shader_version);
}

FSR4Context *FSR4Effect::create_context(Size2i p_internal_size, Size2i p_target_size) {
#ifdef FSR4_ENABLED
	ERR_FAIL_COND_V(!is_supported(), nullptr);

	ffxCreateBackendVKDesc backend = {};
	backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
	backend.deviceContext = _device_context();
	ffxCreateContextDescUpscale desc = {};
	desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
	desc.header.pNext = &backend.header;
	desc.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_DEPTH_INVERTED;
	desc.maxRenderSize = { uint32_t(p_internal_size.width), uint32_t(p_internal_size.height) };
	desc.maxUpscaleSize = { uint32_t(p_target_size.width), uint32_t(p_target_size.height) };

	FSR4Context *context = memnew(FSR4Context);
	ffxReturnCode_t result = ffx.create_context(&context->ffx, &desc.header, nullptr);
	if (result != FFX_API_RETURN_OK) {
		context->ffx = nullptr;
		memdelete(context);
		ERR_FAIL_V_MSG(nullptr, vformat("FSR 4 couldn't be set up for this viewport (error %d).", result));
	}

	RD::TextureFormat format;
	format.width = p_internal_size.width;
	format.height = p_internal_size.height;
	format.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT;
	format.format = RD::DATA_FORMAT_R32_SFLOAT;
	context->depth = RD::get_singleton()->texture_create(format, RD::TextureView());
	format.format = RD::DATA_FORMAT_R16G16_SFLOAT;
	context->velocity = RD::get_singleton()->texture_create(format, RD::TextureView());
	format.width = 1;
	format.height = 1;
	format.format = RD::DATA_FORMAT_R32_SFLOAT;
	context->exposure = RD::get_singleton()->texture_create(format, RD::TextureView());
	return context;
#else
	return nullptr;
#endif
}

void FSR4Effect::upscale(const Parameters &p_params) {
#ifdef FSR4_ENABLED
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	const FSR4Context &context = *p_params.context;

	{
		RID version_shader = shader.version_get_shader(shader_version, 0);
		if (pipeline.is_null()) {
			pipeline = RD::get_singleton()->compute_pipeline_create(version_shader);
		}

		PushConstant push_constant = {};
		MaterialStorage::store_camera(p_params.reprojection, push_constant.reprojection);
		push_constant.size[0] = p_params.internal_size.width;
		push_constant.size[1] = p_params.internal_size.height;
		push_constant.auto_exposure_scale = p_params.luminance.is_valid() ? p_params.auto_exposure_scale : 0.0f;

		RID sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
		RID luminance = p_params.luminance.is_valid() ? p_params.luminance : TextureStorage::get_singleton()->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_WHITE);
		RID uniform_set = uniform_set_cache->get_cache(version_shader, 0,
				RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ sampler, p_params.depth })),
				RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ sampler, p_params.velocity })),
				RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 2, Vector<RID>({ sampler, luminance })),
				RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, context.depth),
				RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, context.velocity),
				RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, context.exposure));

		RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
		RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pipeline);
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set, 0);
		RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(PushConstant));
		RD::get_singleton()->compute_list_dispatch_threads(compute_list, p_params.internal_size.width, p_params.internal_size.height, 1);
		RD::get_singleton()->compute_list_end();
	}

	FSR4Dispatch *dispatch = memnew(FSR4Dispatch);
	dispatch->context = context.ffx;
	ffxDispatchDescUpscale &desc = dispatch->desc;
	desc.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
	desc.color = _get_resource(p_params.color, p_params.internal_size, FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	desc.depth = _get_resource(context.depth, p_params.internal_size, FFX_API_SURFACE_FORMAT_R32_FLOAT, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	desc.motionVectors = _get_resource(context.velocity, p_params.internal_size, FFX_API_SURFACE_FORMAT_R16G16_FLOAT, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	desc.exposure = _get_resource(context.exposure, Size2i(1, 1), FFX_API_SURFACE_FORMAT_R32_FLOAT, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	desc.output = _get_resource(p_params.output, p_params.target_size, FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
	desc.jitterOffset = { float(p_params.jitter.x), float(p_params.jitter.y) };
	desc.motionVectorScale = { float(p_params.internal_size.width), float(p_params.internal_size.height) };
	desc.renderSize = { uint32_t(p_params.internal_size.width), uint32_t(p_params.internal_size.height) };
	desc.upscaleSize = { uint32_t(p_params.target_size.width), uint32_t(p_params.target_size.height) };
	desc.enableSharpening = false; // As sharp as a supersampled picture without it.
	desc.frameTimeDelta = p_params.delta_time * 1000.0f;
	desc.preExposure = 1.0f;
	desc.cameraNear = p_params.z_near;
	desc.cameraFar = p_params.z_far;
	desc.cameraFovAngleVertical = p_params.fovy;
	desc.viewSpaceToMetersFactor = 1.0f;

	const RD::CallbackResource resources[] = {
		{ .rid = p_params.color, .usage = RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE },
		{ .rid = context.depth, .usage = RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE },
		{ .rid = context.velocity, .usage = RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE },
		{ .rid = context.exposure, .usage = RD::CALLBACK_RESOURCE_USAGE_TEXTURE_SAMPLE },
		{ .rid = p_params.output, .usage = RD::CALLBACK_RESOURCE_USAGE_STORAGE_IMAGE_READ_WRITE },
	};
	RD::get_singleton()->driver_callback_add(_dispatch, dispatch, VectorView<RD::CallbackResource>(resources, std_size(resources)));
#endif
}

} // namespace RendererRD
