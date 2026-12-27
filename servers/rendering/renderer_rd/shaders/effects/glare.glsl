#[compute]

#version 450

#VERSION_DEFINES

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// Black outside the picture, and so is alpha: where some of the blur lies outside, a pixel keeps that much of its own light.
layout(set = 0, binding = 0) uniform sampler2D source;
#ifdef MODE_UPSAMPLE
layout(rgba16f, set = 0, binding = 1) uniform restrict image2D dest;
#else
layout(rgba16f, set = 0, binding = 1) uniform restrict writeonly image2D dest;
#endif

layout(push_constant, std430) uniform Params {
	vec2 texel_size; // Of dest.
	float weight;
	float source_weight;
}
params;

vec4 fetch(vec2 uv) {
	vec4 light = textureLod(source, uv, 0.0);
#ifdef FIRST_PASS
	// One bad pixel would spread over the whole picture.
	light.rgb = any(isnan(light.rgb)) ? vec3(0.0) : clamp(light.rgb, vec3(0.0), vec3(65000.0));
	vec2 size = vec2(textureSize(source, 0));
	vec2 inside = clamp(min(uv, 1.0 - uv) * size + 0.5, 0.0, 1.0);
	light.a = inside.x * inside.y;
#endif
	return light;
}

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	vec2 uv = (vec2(pos) + 0.5) * params.texel_size;

#ifdef MODE_DOWNSAMPLE
	// Four by four texels, weighted 1, 3, 3, 1 both ways.
	vec4 light = vec4(0.0);
	if (textureSize(source, 0) == 2 * imageSize(dest)) {
		for (int i = 0; i < 4; i++) {
			light += 0.25 * fetch(uv + (vec2(i & 1, i >> 1) * 0.75 - 0.375) * params.texel_size);
		}
	} else {
		// The same, but it takes from every texel equally wherever the reads fall between them.
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				light += fetch(uv + vec2(x, y) * 0.5 * params.texel_size) * float((2 - abs(x)) * (2 - abs(y))) / 16.0;
			}
		}
	}
#endif

#ifdef MODE_UPSAMPLE
	vec2 texel = 1.0 / vec2(textureSize(source, 0));
	vec4 light = vec4(0.0);
	for (int y = -1; y <= 1; y++) {
		for (int x = -1; x <= 1; x++) {
			light += fetch(uv + vec2(x, y) * texel) * float((2 - abs(x)) * (2 - abs(y)));
		}
	}
	light = light * params.source_weight / 16.0 + imageLoad(dest, pos) * params.weight;
#endif

	imageStore(dest, pos, light);
}
