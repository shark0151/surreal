#[compute]

#version 450

#VERSION_DEFINES

#extension GL_EXT_samplerless_texture_functions : enable

// A refracting surface draws what's behind it itself, with an alpha of 1: by the alpha alone, a clear pane would count as
// all new in each frame. So a pixel counts at most by the share the see-through surfaces changed of it.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform texture2D color_tex;
layout(set = 0, binding = 1) uniform texture2D opaque_color_tex;
layout(r8, set = 0, binding = 2) uniform restrict writeonly image2D mask;

float brightest(vec3 c) {
	return max(c.r, max(c.g, c.b));
}

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	vec4 color = texelFetch(color_tex, pos, 0);
	vec3 opaque = texelFetch(opaque_color_tex, pos, 0).rgb;
	float changed = brightest(abs(color.rgb - opaque)) / max(max(brightest(color.rgb), brightest(opaque)), 1e-6);
	imageStore(mask, pos, vec4(min(color.a, changed)));
}
