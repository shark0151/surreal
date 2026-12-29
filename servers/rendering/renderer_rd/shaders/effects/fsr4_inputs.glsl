#[compute]

#version 450

#VERSION_DEFINES

#include "motion_vector_inc.glsl"

// Depth as a color texture, motion vectors with the camera's motion where nothing drew any (they are -1 there), and the
// exposure that auto exposure is about to apply.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D source_depth;
layout(set = 0, binding = 1) uniform sampler2D source_velocity;
layout(set = 0, binding = 2) uniform sampler2D source_luminance;
layout(r32f, set = 0, binding = 3) uniform restrict writeonly image2D dest_depth;
layout(rg16f, set = 0, binding = 4) uniform restrict writeonly image2D dest_velocity;
layout(r32f, set = 0, binding = 5) uniform restrict writeonly image2D dest_exposure;

layout(push_constant, std430) uniform Params {
	highp mat4 reprojection;
	ivec2 size;
	float auto_exposure_scale;
	float pad;
}
params;

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pos, params.size))) {
		return;
	}

	float depth = texelFetch(source_depth, pos, 0).x;
	vec2 velocity = texelFetch(source_velocity, pos, 0).xy;
	if (all(lessThanEqual(velocity, vec2(-1.0)))) {
		velocity = derive_motion_vector((vec2(pos) + 0.5) / vec2(params.size), depth, params.reprojection);
	}
	imageStore(dest_depth, pos, vec4(depth));
	imageStore(dest_velocity, pos, vec4(velocity, 0.0, 0.0));

	if (pos == ivec2(0)) {
		float exposure = 1.0;
		if (params.auto_exposure_scale > 0.0) {
			exposure = params.auto_exposure_scale / max(texelFetch(source_luminance, ivec2(0), 0).x, 1e-6);
		}
		imageStore(dest_exposure, ivec2(0), vec4(exposure));
	}
}
