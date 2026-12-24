#define M_PI 3.14159265359
#define M_TAU 6.28318530718
#define ROUGHNESS_MAX_LOD 5

#define MAX_VOXEL_GI_INSTANCES 8
#define MAX_VIEWS 2

#extension GL_KHR_shader_subgroup_ballot : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable

#include "../cluster_data_inc.glsl"
#include "../decal_data_inc.glsl"
#include "../oct_inc.glsl"
#include "../scene_data_inc.glsl"

#if !defined(MODE_RENDER_DEPTH) || defined(MODE_RENDER_MATERIAL) || defined(MODE_RENDER_SDF) || defined(MODE_RENDER_NORMAL_ROUGHNESS) || defined(MODE_RENDER_VOXEL_GI) || defined(TANGENT_USED) || defined(NORMAL_MAP_USED) || defined(BENT_NORMAL_MAP_USED) || defined(LIGHT_ANISOTROPY_USED)
#ifndef NORMAL_USED
#define NORMAL_USED
#endif
#endif

#if !defined(TANGENT_USED) && (defined(NORMAL_MAP_USED) || defined(BENT_NORMAL_MAP_USED) || defined(LIGHT_ANISOTROPY_USED))
#define TANGENT_USED
#endif

layout(push_constant, std430) uniform DrawCall {
	uint instance_index;
	uint uv_offset;
	uint multimesh_motion_vectors_current_offset;
	uint multimesh_motion_vectors_previous_offset;
#ifdef UBERSHADER
	uint sc_packed_0;
	uint sc_packed_1;
	uint sc_packed_2;
	uint uc_packed_0;
#endif
}
draw_call;

/* Specialization Constants */

#ifdef UBERSHADER

#define POLYGON_CULL_DISABLED 0
#define POLYGON_CULL_FRONT 1
#define POLYGON_CULL_BACK 2

// Pull the constants from the draw call's push constants.
uint sc_packed_0() {
	return draw_call.sc_packed_0;
}

uint sc_packed_1() {
	return draw_call.sc_packed_1;
}

uint uc_cull_mode() {
	return (draw_call.uc_packed_0 >> 0) & 3U;
}

#else

// Pull the constants from the pipeline's specialization constants.
layout(constant_id = 0) const uint pso_sc_packed_0 = 0;
layout(constant_id = 1) const uint pso_sc_packed_1 = 0;

uint sc_packed_0() {
	return pso_sc_packed_0;
}

uint sc_packed_1() {
	return pso_sc_packed_1;
}

#endif

bool sc_use_forward_gi() {
	return ((sc_packed_0() >> 0) & 1U) != 0;
}

bool sc_use_light_projector() {
	return ((sc_packed_0() >> 1) & 1U) != 0;
}

bool sc_use_light_soft_shadows() {
	return ((sc_packed_0() >> 2) & 1U) != 0;
}

bool sc_use_directional_soft_shadows() {
	return ((sc_packed_0() >> 3) & 1U) != 0;
}

bool sc_decal_use_mipmaps() {
	return ((sc_packed_0() >> 4) & 1U) != 0;
}

bool sc_projector_use_mipmaps() {
	return ((sc_packed_0() >> 5) & 1U) != 0;
}

bool sc_use_depth_fog() {
	return ((sc_packed_0() >> 6) & 1U) != 0;
}

bool sc_use_lightmap_bicubic_filter() {
	return ((sc_packed_0() >> 7) & 1U) != 0;
}

uint sc_soft_shadow_samples() {
	return (sc_packed_0() >> 8) & 63U;
}

uint sc_penumbra_shadow_samples() {
	return (sc_packed_0() >> 14) & 63U;
}

uint sc_directional_soft_shadow_samples() {
	return (sc_packed_0() >> 20) & 63U;
}

uint sc_directional_penumbra_shadow_samples() {
	return (sc_packed_0() >> 26) & 63U;
}

bool sc_multimesh() {
	return ((sc_packed_1() >> 0) & 1U) != 0;
}

bool sc_multimesh_format_2d() {
	return ((sc_packed_1() >> 1) & 1U) != 0;
}

bool sc_multimesh_has_color() {
	return ((sc_packed_1() >> 2) & 1U) != 0;
}

bool sc_multimesh_has_custom_data() {
	return ((sc_packed_1() >> 3) & 1U) != 0;
}

bool sc_fog_use_legacy_blending() {
	return ((sc_packed_1() >> 4) & 1U) != 0;
}

bool sc_cluster_has_area_light() {
	return ((sc_packed_1() >> 5) & 1U) != 0;
}

bool sc_use_lightmap_specular() {
	return ((sc_packed_1() >> 6) & 1U) != 0;
}

bool sc_material_feedback() {
	return ((sc_packed_1() >> 7) & 1U) != 0;
}

float sc_luminance_multiplier() {
	// Not used in clustered renderer but we share some code with the mobile renderer that requires this.
	return 1.0;
}

layout(constant_id = 2) const bool sc_emulate_point_size = false;

#ifdef POINT_SIZE_USED

#define VERTEX_INDEX (sc_emulate_point_size ? gl_InstanceIndex : gl_VertexIndex)
#define INSTANCE_INDEX (sc_emulate_point_size ? (gl_VertexIndex / 6) : gl_InstanceIndex)

#else

#define VERTEX_INDEX gl_VertexIndex
#define INSTANCE_INDEX gl_InstanceIndex

#endif

#define REFLECTION_MULTIPLIER 1.0

#define SDFGI_MAX_CASCADES 8

/* Set 0: Base Pass (never changes) */

#include "../light_data_inc.glsl"

layout(set = 0, binding = 2) uniform sampler shadow_sampler;

#define INSTANCE_FLAGS_DYNAMIC (1 << 3)
#define INSTANCE_FLAGS_NON_UNIFORM_SCALE (1 << 4)
#define INSTANCE_FLAGS_USE_GI_BUFFERS (1 << 5)
#define INSTANCE_FLAGS_USE_SDFGI (1 << 6)
#define INSTANCE_FLAGS_USE_LIGHTMAP_CAPTURE (1 << 7)
#define INSTANCE_FLAGS_USE_LIGHTMAP (1 << 8)
#define INSTANCE_FLAGS_USE_SH_LIGHTMAP (1 << 9)
#define INSTANCE_FLAGS_USE_VOXEL_GI (1 << 10)
#define INSTANCE_FLAGS_PARTICLES (1 << 11)
#define INSTANCE_FLAGS_PARTICLE_TRAIL_SHIFT 16
#define INSTANCE_FLAGS_FADE_SHIFT 24
//3 bits of stride
#define INSTANCE_FLAGS_PARTICLE_TRAIL_MASK 0xFF

#define SCREEN_SPACE_EFFECTS_FLAGS_USE_SSAO (1 << 0)
#define SCREEN_SPACE_EFFECTS_FLAGS_USE_SSIL (1 << 1)
#define SCREEN_SPACE_EFFECTS_FLAGS_USE_SSR (1 << 2)
#define SCREEN_SPACE_EFFECTS_FLAGS_RESOLVE_SSR (1 << 3)
#define SCREEN_SPACE_EFFECTS_FLAGS_USE_SSCS (1 << 4)

layout(set = 0, binding = 3, std430) restrict readonly buffer OmniLights {
	LightData data[];
}
omni_lights;

layout(set = 0, binding = 4, std430) restrict readonly buffer SpotLights {
	LightData data[];
}
spot_lights;

layout(set = 0, binding = 5, std430) restrict readonly buffer AreaLights {
	LightData data[];
}
area_lights;

layout(set = 0, binding = 6, std430) restrict readonly buffer ReflectionProbeData {
	ReflectionData data[];
}
reflections;

layout(set = 0, binding = 7, std140) uniform DirectionalLights {
	DirectionalLightData data[MAX_DIRECTIONAL_LIGHT_DATA_STRUCTS];
}
directional_lights;

#define LIGHTMAP_FLAG_USE_DIRECTION 1
#define LIGHTMAP_FLAG_USE_SPECULAR_DIRECTION 2

#define LIGHTMAP_SHADOWMASK_MODE_NONE 0
#define LIGHTMAP_SHADOWMASK_MODE_REPLACE 1
#define LIGHTMAP_SHADOWMASK_MODE_OVERLAY 2
#define LIGHTMAP_SHADOWMASK_MODE_ONLY 3

struct Lightmap {
	mat3x4 normal_xform_and_specular_intensity; // "normal_xform" is the 3x3 matrix. "specular_intensity" is the 4th row of the 1st column.
	vec2 light_texture_size;
	float exposure_normalization;
	uint flags;
};

layout(set = 0, binding = 8, std140) restrict readonly buffer Lightmaps {
	Lightmap data[];
}
lightmaps;

struct LightmapCapture {
	vec4 sh[9];
};

layout(set = 0, binding = 9, std140) restrict readonly buffer LightmapCaptures {
	LightmapCapture data[];
}
lightmap_captures;

layout(set = 0, binding = 10) uniform texture2D decal_atlas;
layout(set = 0, binding = 11) uniform texture2D decal_atlas_srgb;

layout(set = 0, binding = 12, std430) restrict readonly buffer Decals {
	DecalData data[];
}
decals;

layout(set = 0, binding = 13, std430) restrict readonly buffer GlobalShaderUniformData {
	vec4 data[];
}
global_shader_uniforms;

struct SDFVoxelGICascadeData {
	vec3 position;
	float to_probe;
	ivec3 probe_world_offset;
	float to_cell; // 1/bounds * grid_size
	vec3 pad;
	float exposure_normalization;
};

layout(set = 0, binding = 14, std140) uniform SDFGI {
	vec3 grid_size;
	uint max_cascades;

	bool use_occlusion;
	int probe_axis_size;
	float probe_to_uvw;
	float normal_bias;

	vec3 lightprobe_tex_pixel_size;
	float energy;

	vec3 lightprobe_uv_offset;
	float y_mult;

	vec3 occlusion_clamp;
	uint pad3;

	vec3 occlusion_renormalize;
	uint pad4;

	vec3 cascade_probe_size;
	uint pad5;

	SDFVoxelGICascadeData cascades[SDFGI_MAX_CASCADES];
}
sdfgi;

layout(set = 0, binding = 15) uniform sampler DEFAULT_SAMPLER_LINEAR_WITH_MIPMAPS_CLAMP;

layout(set = 0, binding = 16) uniform texture2D best_fit_normal_texture;

layout(set = 0, binding = 17) uniform texture2D dfg;

layout(set = 0, binding = 18) uniform texture2D ltc_lut1;

layout(set = 0, binding = 19) uniform texture2D ltc_lut2;

layout(set = 0, binding = 20) uniform texture2D area_light_atlas;
/* Set 1: Render Pass (changes per render pass) */

layout(set = 1, binding = 0, std140) uniform SceneDataBlock {
	SceneData data;
	SceneData prev_data;
}
scene_data_block;

struct ImplementationData {
	uint cluster_shift;
	uint cluster_width;
	uint cluster_type_size;
	uint max_cluster_element_count_div_32;

	uint ss_effects_flags;
	float ssao_light_affect;
	float ssao_ao_affect;
	uint pad1;

	mat4 sdf_to_bounds;

	ivec3 sdf_offset;
	uint pad2;

	ivec3 sdf_size;
	bool gi_upscale_for_msaa;

	bool volumetric_fog_enabled;
	float volumetric_fog_inv_length;
	float volumetric_fog_detail_spread;
	uint volumetric_fog_screen; // the provided fog's screen texels' size in pixels (0: none, or not for these surfaces)

	vec4 gi_volume_lo[3]; // RenderSceneBuffersRD::gi_volume's (hi's w: 0 for a level not in use)
	vec4 gi_volume_hi[3];
	uint gi_volume_shadow_channels;
	uint gi_volume_pad0;
	uint gi_volume_pad1;
	uint gi_volume_pad2;
};

layout(set = 1, binding = 1, std140) uniform ImplementationDataBlock {
	ImplementationData data;
}
implementation_data_block;

#define implementation_data implementation_data_block.data

struct InstanceData {
	mat3x4 transform;
	vec4 compressed_aabb_position_pad; // Only .xyz is used. .w is padding.
	vec3 compressed_aabb_size_pad; // Only .xyz is used. .w is padding.
	uint material_feedback_index; // Index into the material feedback buffer.
	vec4 uv_scale;
	uint flags;
	uint instance_uniforms_ofs; //base offset in global buffer for instance variables
	uint gi_offset; //GI information when using lightmapping (VCT or lightmap index)
	uint layer_mask;
	mat3x4 prev_transform;
	vec4 lightmap_uv_scale;
#ifdef USE_DOUBLE_PRECISION
	vec4 model_precision;
	vec4 prev_model_precision;
#endif
};

layout(set = 1, binding = 2, std430) buffer restrict readonly InstanceDataBuffer {
	InstanceData data[];
}
instances;

#ifdef USE_RADIANCE_OCTMAP_ARRAY

layout(set = 1, binding = 3) uniform texture2DArray radiance_octmap;

#else

layout(set = 1, binding = 3) uniform texture2D radiance_octmap;

#endif

layout(set = 1, binding = 4) uniform texture2DArray reflection_atlas;

layout(set = 1, binding = 5) uniform texture2D shadow_atlas;

layout(set = 1, binding = 6) uniform texture2D directional_shadow_atlas;

layout(set = 1, binding = 7) uniform texture2DArray lightmap_textures[MAX_LIGHTMAP_TEXTURES * 2];

layout(set = 1, binding = 8) uniform texture3D voxel_gi_textures[MAX_VOXEL_GI_INSTANCES];

layout(set = 1, binding = 9, std430) buffer restrict readonly ClusterBuffer {
	uint data[];
}
cluster_buffer;

layout(set = 1, binding = 10) uniform sampler decal_sampler;

layout(set = 1, binding = 11) uniform sampler light_projector_sampler;

layout(set = 1, binding = 12 + 0) uniform sampler SAMPLER_NEAREST_CLAMP;
layout(set = 1, binding = 12 + 1) uniform sampler SAMPLER_LINEAR_CLAMP;
layout(set = 1, binding = 12 + 2) uniform sampler SAMPLER_NEAREST_WITH_MIPMAPS_CLAMP;
layout(set = 1, binding = 12 + 3) uniform sampler SAMPLER_LINEAR_WITH_MIPMAPS_CLAMP;
layout(set = 1, binding = 12 + 4) uniform sampler SAMPLER_NEAREST_WITH_MIPMAPS_ANISOTROPIC_CLAMP;
layout(set = 1, binding = 12 + 5) uniform sampler SAMPLER_LINEAR_WITH_MIPMAPS_ANISOTROPIC_CLAMP;
layout(set = 1, binding = 12 + 6) uniform sampler SAMPLER_NEAREST_REPEAT;
layout(set = 1, binding = 12 + 7) uniform sampler SAMPLER_LINEAR_REPEAT;
layout(set = 1, binding = 12 + 8) uniform sampler SAMPLER_NEAREST_WITH_MIPMAPS_REPEAT;
layout(set = 1, binding = 12 + 9) uniform sampler SAMPLER_LINEAR_WITH_MIPMAPS_REPEAT;
layout(set = 1, binding = 12 + 10) uniform sampler SAMPLER_NEAREST_WITH_MIPMAPS_ANISOTROPIC_REPEAT;
layout(set = 1, binding = 12 + 11) uniform sampler SAMPLER_LINEAR_WITH_MIPMAPS_ANISOTROPIC_REPEAT;

#ifdef MODE_RENDER_SDF

layout(r16ui, set = 1, binding = 24) uniform restrict writeonly uimage3D albedo_volume_grid;
layout(r32ui, set = 1, binding = 25) uniform restrict writeonly uimage3D emission_grid;
layout(r32ui, set = 1, binding = 26) uniform restrict writeonly uimage3D emission_aniso_grid;
layout(r32ui, set = 1, binding = 27) uniform restrict uimage3D geom_facing_grid;

//still need to be present for shaders that use it, so remap them to something
#define depth_buffer shadow_atlas
#define color_buffer shadow_atlas
#define normal_roughness_buffer shadow_atlas

#define multiviewSampler sampler2D
#else

#ifdef USE_MULTIVIEW
layout(set = 1, binding = 24) uniform texture2DArray depth_buffer;
layout(set = 1, binding = 25) uniform texture2DArray color_buffer;
layout(set = 1, binding = 26) uniform texture2DArray normal_roughness_buffer;
layout(set = 1, binding = 27) uniform texture2DArray ao_buffer;
layout(set = 1, binding = 28) uniform texture2DArray ambient_buffer;
layout(set = 1, binding = 29) uniform texture2DArray reflection_buffer;
#define multiviewSampler sampler2DArray
#else // USE_MULTIVIEW
layout(set = 1, binding = 24) uniform texture2D depth_buffer;
layout(set = 1, binding = 25) uniform texture2D color_buffer;
layout(set = 1, binding = 26) uniform texture2D normal_roughness_buffer;
layout(set = 1, binding = 27) uniform texture2D ao_buffer;
layout(set = 1, binding = 28) uniform texture2D ambient_buffer;
layout(set = 1, binding = 29) uniform texture2D reflection_buffer;
#define multiviewSampler sampler2D
#endif
layout(set = 1, binding = 30) uniform texture2DArray sdfgi_lightprobe_texture;
layout(set = 1, binding = 31) uniform texture3D sdfgi_occlusion_cascades;

struct VoxelGIData {
	mat4 xform; // 64 - 64

	vec3 bounds; // 12 - 76
	float dynamic_range; // 4 - 80

	float bias; // 4 - 84
	float normal_bias; // 4 - 88
	bool blend_ambient; // 4 - 92
	uint mipmaps; // 4 - 96

	vec3 octree_size; // 12 - 108
	float exposure_normalization; // 4 - 112
};

layout(set = 1, binding = 32, std140) uniform VoxelGIs {
	VoxelGIData data[MAX_VOXEL_GI_INSTANCES];
}
voxel_gi_instances;

layout(set = 1, binding = 33) uniform texture3D volumetric_fog_texture;

#ifdef USE_MULTIVIEW
layout(set = 1, binding = 34) uniform texture2DArray ssil_buffer;
layout(set = 1, binding = 35) uniform texture2DArray ssr_buffer;
layout(set = 1, binding = 36) uniform texture2DArray ssr_mip_level_buffer;
layout(set = 1, binding = 37) uniform texture2DArray sscs_buffer;
#else
layout(set = 1, binding = 34) uniform texture2D ssil_buffer;
layout(set = 1, binding = 35) uniform texture2D ssr_buffer;
layout(set = 1, binding = 36) uniform texture2D ssr_mip_level_buffer;
layout(set = 1, binding = 37) uniform texture2DArray sscs_buffer;
#endif // USE_MULTIVIEW

// Ray-traced shadows (LightData::traced_shadow): a layer per light, at the frame's size.
layout(set = 1, binding = 39) uniform texture2DArray traced_shadow_buffer;

// The front layer (RB_SCOPE_FRONT_LAYER): the nearest lit see-through surface's depth (0: none) and its reflection.
layout(set = 1, binding = 40) uniform texture2D front_depth_buffer;
layout(set = 1, binding = 41) uniform texture2D front_reflection_buffer;

// The GI volume (RenderSceneBuffersRD::gi_volume): a level each.
layout(set = 1, binding = 42) uniform texture3D gi_volume_light[3];
layout(set = 1, binding = 43) uniform texture3D gi_volume_direction[3];
layout(set = 1, binding = 44) uniform texture3D gi_volume_shadow[3];
layout(set = 1, binding = 45) uniform texture3D gi_volume_reach[3]; // per probe, how far it sees along each axis

// The provided fog's screen texels and their surfaces' linear depths (RenderSceneBuffersRD::provided_fog).
layout(set = 1, binding = 46) uniform texture2D volumetric_fog_screen_texture;
layout(set = 1, binding = 47) uniform texture2D volumetric_fog_screen_depth;

// How much of world point p's result level i gives (the finest level holding p, blended into the next over its last
// two probes), and where p is in its textures.
float gi_volume_level(int i, vec3 p, out vec3 uvw) {
	float inv_spacing = implementation_data.gi_volume_lo[i].w;
	vec3 from_lo = (p - implementation_data.gi_volume_lo[i].xyz) * inv_spacing;
	vec3 to_hi = (implementation_data.gi_volume_hi[i].xyz - p) * inv_spacing;
	uvw = p * inv_spacing / vec3(textureSize(sampler3D(gi_volume_light[i], SAMPLER_LINEAR_REPEAT), 0));
	return clamp(min(min(min(from_lo.x, from_lo.y), from_lo.z), min(min(to_hi.x, to_hi.y), to_hi.z)) - 1.0, 0.0, 1.0);
}

// Level i at world point p: its eight probes around p blended (trilinear, those that can't see p left out), the light's
// mean (rgb) and how much of it valid probes that see p give (a); r_direction, as gi_volume_direction's over the valid
// share (p_direction: wanted); r_lit, a shadow channel's share (p_channel, ~0u: none). A probe sees p when, along each
// axis, all four probes on its face of the cell see clear that far (their reach): a probe past a corner or beside a
// window sees round the wall along its own axes.
vec4 gi_volume_probes(int i, vec3 p, bool p_direction, uint p_channel, out vec3 r_direction, out float r_lit) {
	ivec3 size = textureSize(sampler3D(gi_volume_light[i], SAMPLER_NEAREST_REPEAT), 0);
	vec3 q = p * implementation_data.gi_volume_lo[i].w - 0.5;
	vec3 c = floor(q);
	vec3 f = q - c;
	vec3 clear_low = vec3(1.0); // the faces at the cell's low side, toward + (in spacings)
	vec3 clear_high = vec3(1.0); // and its high side, toward -
	for (int k = 0; k < 8; k++) {
		vec3 o = vec3(k & 1, (k >> 1) & 1, k >> 2);
		uvec3 r = uvec3(texelFetch(sampler3D(gi_volume_reach[i], SAMPLER_NEAREST_REPEAT), ivec3(c + o) & (size - 1), 0).rgb + 0.5);
		clear_low = min(clear_low, mix(vec3(r & 31u) / 31.0, vec3(1.0), o));
		clear_high = min(clear_high, mix(vec3(1.0), vec3(r >> 5u) / 31.0, o));
	}
	vec4 sum = vec4(0.0);
	r_direction = vec3(0.0);
	r_lit = 0.0;
	for (int k = 0; k < 8; k++) {
		vec3 o = vec3(k & 1, (k >> 1) & 1, k >> 2);
		vec3 tri = mix(1.0 - f, f, o);
		ivec3 texel = ivec3(c + o) & (size - 1); // the sizes are powers of 2
		float w = tri.x * tri.y * tri.z * (all(lessThanEqual(abs(f - o), mix(clear_low, clear_high, o) + 1.0 / 31.0)) ? 1.0 : 0.0);
		sum += texelFetch(sampler3D(gi_volume_light[i], SAMPLER_NEAREST_REPEAT), texel, 0) * w;
		if (p_direction) {
			r_direction += texelFetch(sampler3D(gi_volume_direction[i], SAMPLER_NEAREST_REPEAT), texel, 0).xyz * w;
		}
		if (p_channel != ~0u) {
			r_lit += texelFetch(sampler3D(gi_volume_shadow[i], SAMPLER_NEAREST_REPEAT), texel, 0)[p_channel] * w;
		}
	}
	if (sum.a < 1e-6) {
		return vec4(0.0);
	}
	r_direction /= sum.a;
	r_lit /= sum.a;
	return vec4(sum.rgb / sum.a, sum.a);
}

// The ambient light the GI volume holds at world point p for a surface facing n, blended over its own (p_ambient) where
// the volume has none.
vec3 gi_volume_ambient(vec3 p, vec3 n, vec3 p_ambient) {
	float left = 1.0; // how much of the result is still to come from coarser levels
	vec3 sum = vec3(0.0);
	for (int i = 0; i < 3 && left > 0.0; i++) {
		if (implementation_data.gi_volume_hi[i].w < 0.5) {
			break;
		}
		vec3 uvw;
		float w = gi_volume_level(i, p, uvw);
		if (w <= 0.0) {
			continue;
		}
		vec3 direction;
		float lit;
		vec4 light = gi_volume_probes(i, p, true, ~0u, direction, lit);
		if (light.a < 1e-3) {
			continue;
		}
		// Irradiance from the mean and its luminance's direction (L1): mean x (1 + 2/3 direction . n / luminance).
		float luminance = max(dot(light.rgb, vec3(0.2126, 0.7152, 0.0722)), 1e-6);
		vec3 here = light.rgb * max(1.0 + (2.0 / 3.0) * dot(direction, n) / luminance, 0.0);
		w *= smoothstep(0.0, 0.25, light.a); // next to probes inside things, the valid ones it has
		sum += here * w * left;
		left *= 1.0 - w;
	}
	return sum + p_ambient * left;
}

// The share of a traced shadow light's light (volume channel p_channel) reaching world point p by the GI volume's
// probes, blended over p_lit where the volume has none.
float gi_volume_lit(vec3 p, uint p_channel, float p_lit) {
	float left = 1.0;
	float sum = 0.0;
	for (int i = 0; i < 3 && left > 0.0; i++) {
		if (implementation_data.gi_volume_hi[i].w < 0.5) {
			break;
		}
		vec3 uvw;
		float w = gi_volume_level(i, p, uvw);
		if (w <= 0.0) {
			continue;
		}
		vec3 direction;
		float lit;
		float valid = gi_volume_probes(i, p, false, p_channel, direction, lit).a;
		if (valid < 1e-3) {
			continue;
		}
		w *= smoothstep(0.0, 0.25, valid);
		sum += lit * w * left;
		left *= 1.0 - w;
	}
	return sum + p_lit * left;
}

#ifndef USE_MULTIVIEW
#define TRACED_SHADOWS
// Where a transparent surface takes its traced shadows from the GI volume (w: 1): the screen's mask holds what's behind.
vec4 traced_shadow_volume_at = vec4(0.0);

// The traced shadow at screen_uv of a light whose traced_shadow is p_bits (non-zero), its opacity applied.
float traced_shadow_sample(uint p_bits, vec2 p_screen_uv) {
	uint layer = (p_bits & 0xFFu) - 1u;
	float lit = textureLod(sampler2DArray(traced_shadow_buffer, SAMPLER_NEAREST_CLAMP), vec3(p_screen_uv, float(layer)), 0.0).r;
	uint channel = (implementation_data.gi_volume_shadow_channels >> (4u * layer)) & 0xFu;
	if (traced_shadow_volume_at.w > 0.0 && channel != 0u) {
		lit = gi_volume_lit(traced_shadow_volume_at.xyz, channel - 1u, lit);
	}
	return mix(1.0, lit, float((p_bits >> 8u) & 0xFFu) / 255.0);
}
#endif

#endif

vec4 normal_roughness_compatibility(vec4 p_normal_roughness) {
	float roughness = p_normal_roughness.w;
	if (roughness > 0.5) {
		roughness = 1.0 - roughness;
	}
	roughness /= (127.0 / 255.0);
	return vec4(normalize(p_normal_roughness.xyz * 2.0 - 1.0) * 0.5 + 0.5, roughness);
}

// https://google.github.io/filament/Filament.html#toc5.3.4.7
// Note: We have an inverted Y-axis in the DFG; therefore, the roughness value must be inverted.
vec2 prefiltered_dfg(float lod, float NoV) {
	return textureLod(sampler2D(dfg, SAMPLER_LINEAR_CLAMP), vec2(NoV, 1.0 - lod), 0.0).rg;
}

// Compute multiscatter compensation
// https://google.github.io/filament/Filament.html#listing_energycompensationimpl
vec3 get_energy_compensation(vec3 f0, float env) {
	return 1.0 + f0 * (1.0 / env - 1.0);
}

#ifdef TEXTURE_STREAMING
// Texture streaming material feedback buffer access
layout(set = 1, binding = 38, std430) buffer restrict MaterialFeedbackBuffer {
	uint data[];
}
material_feedback;
#endif

/* Set 2 Skeleton & Instancing (can change per item) */

layout(set = 2, binding = 0, std430) restrict readonly buffer Transforms {
	vec4 data[];
}
transforms;

/* Set 3 User Material */
