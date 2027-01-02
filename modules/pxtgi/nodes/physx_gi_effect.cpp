/**************************************************************************/
/*  physx_gi_effect.cpp                                                   */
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

#include "physx_gi_effect.h"

#include "../godot_physx_render_thread.h"
#include "physx_compositor_effects.h"

#include "core/object/callable_mp.h"
#include "core/os/os.h"
#include "scene/3d/camera_3d.h"
#include "scene/resources/3d/world_3d.h"
#include "servers/rendering/renderer_rd/environment/sky.h"
#include "servers/rendering/renderer_rd/renderer_scene_render_rd.h"
#include "servers/rendering/renderer_rd/shaders/planet_fog_inc.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/sun_planets_inc.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/light_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/render_data_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_data_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/rendering_device_binds.h"
#include "servers/rendering/rendering_server.h"
#include "servers/rendering/rendering_server_globals.h"
#include "servers/rendering/storage/render_data.h"
#include "servers/rendering/storage/render_scene_data.h"

Mutex PhysXGIEffect::mutex;
std::atomic<int> PhysXGIEffect::settle{ 0 };
HashMap<ObjectID, PhysXGIEffect::Snapshot> PhysXGIEffect::settings;
HashMap<ObjectID, int> PhysXGIEffect::worlds;
LocalVector<PhysXGIEffect::DebugCell> PhysXGIEffect::debug_cells;
uint64_t PhysXGIEffect::debug_cell_serial = 0;
uint32_t PhysXGIEffect::debug_stats[PhysXGIEffect::STAT_COUNT] = {};
uint64_t PhysXGIEffect::debug_stat_serial = 0;
RID PhysXGIEffect::shaders[PASS_COUNT];
RID PhysXGIEffect::pipelines[PASS_COUNT];
RID PhysXGIEffect::mesh_walk_shaders[PASS_COUNT];
RID PhysXGIEffect::mesh_walk_pipelines[PASS_COUNT];
RID PhysXGIEffect::hardware_shaders[PASS_COUNT];
RID PhysXGIEffect::hardware_pipelines[PASS_COUNT];
bool PhysXGIEffect::hardware_failed = false;
RID PhysXGIEffect::linear_sampler;
RID PhysXGIEffect::mip_sampler;
RID PhysXGIEffect::repeat_sampler;
RID PhysXGIEffect::nearest_sampler;
bool PhysXGIEffect::shaders_failed = false;
HashMap<ObjectID, Ref<PhysXGIEffect>> PhysXGIEffect::effects;
Ref<PhysXGIEffect> PhysXGIEffect::parked_effect;

namespace {

// The frame's camera, shared by every pass at binding 9, and the view-space helpers. Positions are rebuilt from depth
// exactly as Godot's gi.glsl does (reverse-Z depth, linearised with the near / far planes); pixel_from_view is its
// inverse.
const char *COMMON = R"(
layout(set = 0, binding = 9, std140) uniform Frame {
	mat4 view_to_world;
	mat4 world_to_view;
	mat4 world_to_prev_view;
	vec4 proj_info;
	vec4 prev_proj_info;
	vec4 shift; // xy: how much further than last frame a temporal anti-aliasing shifted the picture, in pixels
	vec4 clip; // near, far, previous near, previous far
	ivec4 sizes; // xy: the frame, zw: the trace
	vec4 misc; // frame index, how far reflections search on screen, intensity, debug mode
	vec4 sun_direction; // toward the sun, world space
	vec4 sun_color; // w: the camera's exposure, which the shapes' glow is scaled by
	vec4 ambient; // w: how far a GI ray goes against the collision shapes
	ivec4 counts; // x: primitives, y: where their tree is in the geometry buffer (0: none), z: omni lights, w: spot lights
	vec4 omni_position[8]; // w: 1 / range
	vec4 omni_color[8]; // w: attenuation exponent
	vec4 spot_position[8]; // w: 1 / range
	vec4 spot_direction[8]; // w: cosine of the cone's half angle
	vec4 spot_color[8]; // w: attenuation exponent
	vec4 spot_cone[8]; // x: the cone edge's falloff exponent
	vec4 reflect; // x: mode (0 Godot's own, 1 screen space, 2 and the shapes, 3 and the probes), y: roughness cutoff, z: emissives, w: the light sources just changed
	vec4 emit_center[64]; // w: its shape's slot in the records (-1: none)
	vec4 emit_x[64]; // half axes; the three w: which way a one-sided glow faces (zero: all round)
	vec4 emit_y[64];
	vec4 emit_z[64];
	vec4 emit_color[64]; // w: its box's reach from its centre, squared (emissive_at's margin included)
	vec4 emit_box[64]; // its half axes' lengths, w: the axis whose face alone glows (-1: every face)
	vec4 emit_cdf[16]; // how often each is picked, as running totals (four to a vec4)
	uvec4 cache; // x: frame, y: slot mask, z: on, w: rays a texel
	// Reflection probes whose light replaces this pass's inside their box (Godot's scene shader overrides the GI
	// buffers there): world-to-local rows, and the box's inner half extents where the override is whole (w: 1 the
	// bounce light, 2 the reflections).
	vec4 probe_x[8];
	vec4 probe_y[8];
	vec4 probe_z[8];
	vec4 probe_core[8];
	ivec4 probes; // x: count, y: candidates a texel weighs for an emissive ray, z: emissive rays a texel
	// What a ray that leaves the scene sees: the sky's radiance map (at its roughest level: x the level, a layer or a
	// mip; y and z the map's border offset and scale; w its strength, 0: no sky map), turned by sky_x/y/z (the
	// world-to-sky rotation's rows), or else a background colour (sky_flat).
	vec4 sky;
	vec4 sky_x;
	vec4 sky_y;
	vec4 sky_z;
	vec4 sky_flat;
	// Traced + probes: the reflection probes whose capture colors a reflection's off-screen hits (probe_source) and
	// fills in the rest inside their box (probe_reflection): world-to-box rows, the box's half extents (w: the probe's
	// layer in Godot's reflection atlas times two, plus one when it's box projected), the capture point in the box (w:
	// the brightness the capture is scaled by) and in the world (w: the box's blend distance).
	vec4 src_x[8];
	vec4 src_y[8];
	vec4 src_z[8];
	vec4 src_box[8];
	vec4 src_offset[8];
	vec4 src_capture[8];
	ivec4 srcs; // x: count
	vec4 src_border; // x: the atlas maps' border, y: the scale inside it, z: the roughest level
	// The traced skinned meshes' world bounds (a little grown): a reflection doesn't take what the screen shows inside
	// them (the side of a character the camera sees), but traces the mesh.
	vec4 traced_lo[8];
	vec4 traced_hi[8];
	ivec4 traced; // x: count
	ivec4 counting; // x: the stats view's counters are summed
	// Traced shadows, a mask layer each: where the light is (w: its range), or toward a sun (w: 0); a spot's direction
	// (w: the cosine of its cone's half angle; -2 for an omni).
	vec4 shadow_light_pos[8];
	vec4 shadow_light_dir[8];
	vec4 shadow_light_size[2]; // a light each: its radius, or a sun's sine of its angular radius (0: a point)
	// x: count, y: how many of them (the first) have a size, filtered by PASS_SHADOW_FILTER, w: how many of those first
	// are emissives lit as lights (emissives 0 to w - 1, the resolve adds their light)
	ivec4 shadow_lights;
	// The lights' sizes, which Godot shades a surface with as well as its shadows: the omni lights' radii (0 and 1, four
	// to a vec4), the spot lights' (2 and 3); x of 4: the sine of the sun's angular radius.
	vec4 light_size[5];
	// Boxes around the shapes that moved lately (Snapshot::mover_lo / hi); lo's w: the most a shape in it moved in a frame.
	vec4 mover_lo[8];
	vec4 mover_hi[8];
	ivec4 movers; // x: count, y: the samples a cache cell averages (cache_history)
	// The emissives not lit as lights, their direct light in one shadow layer: x the layer (-1: none), y what its
	// samples' weights are scaled by (to fit the filter's half floats).
	vec4 nee;
	// The lights' volumetric fog energy: the omni lights' (0 and 1, four to a vec4), the spot lights' (2 and 3); x of 4:
	// the sun's.
	vec4 fog_energy[5];
	vec4 prev_fog; // x: 1 where last frame's provided fog is bound (60, 61), 2 where the fog was drawn by formula, y: its screen texels' size in pixels
	ivec4 fog_quality; // x: the most steps a fog screen texel's ray is marched in, y: there is a sun map
	vec4 tree_lo; // the shape tree's first two vec4s (see Geometry)
	vec4 tree_step;
	vec4 exposed; // x: the camera's exposure over last frame's, which light kept from that frame is scaled by
	// The planets that dim or hide the sun: how many; y: 1 when the fog is a planet's, whose light the sky's rays take too.
	ivec4 sun_planets;
	SunPlanet planets[MAX_SUN_PLANETS];
	PlanetFog fog; // a planet's or the environment's
	vec4 fog_glow; // the environment's
}
f;

#define PLANET_FOG f.fog
@PLANET_FOG@

float fog_altitude(vec3 x) {
	return f.fog.layer.z + dot(x - f.view_to_world[3].xyz, f.fog.up.xyz);
}

layout(set = 0, binding = 60) uniform sampler2D prev_fog_screen;
layout(set = 0, binding = 61) uniform sampler2D prev_fog_depth;

// Light c read off last frame's image at pixel pp (pd: the surface's depth then) without the fog shown over it there,
// which the scene shader applied as c * transmittance + in-scattered light. False where that fog isn't known (no fog
// texel on that surface) or hid the surface too much to take it back out.
bool screen_unfogged(vec2 pp, float pd, inout vec3 c) {
	if (f.prev_fog.x < 0.5) {
		return true;
	}
	if (f.prev_fog.x > 1.5) {
		// By formula, from about the same place.
		vec3 at = vec3(((pp - f.shift.xy) * f.prev_proj_info.xy + f.prev_proj_info.zw) * -pd, -pd);
		at.y = -at.y;
		vec3 d = normalize(at * mat3(f.world_to_prev_view));
		vec4 fog = fog_along(f.fog.layer.z, dot(d, f.fog.up.xyz), length(at), dot(d, f.fog.to_sun.xyz));
		if (fog.a < 0.25) {
			return false;
		}
		c = max(c - fog.rgb / f.exposed.x, vec3(0.0)) / fog.a;
		return true;
	}
	ivec2 q = min(ivec2(pp / f.prev_fog.y), textureSize(prev_fog_screen, 0) - 1);
	vec4 fog = texelFetch(prev_fog_screen, q, 0);
	if (abs(texelFetch(prev_fog_depth, q, 0).r - pd) > 0.1 * pd + 0.05 || fog.a < 0.25) {
		return false;
	}
	c = max(c - fog.rgb, vec3(0.0)) / fog.a;
	return true;
}

// Whether world point w is inside a traced mesh's bounds.
bool in_traced(vec3 w) {
	for (int i = 0; i < f.traced.x; i++) {
		if (all(greaterThanEqual(w, f.traced_lo[i].xyz)) && all(lessThanEqual(w, f.traced_hi[i].xyz))) {
			return true;
		}
	}
	return false;
}

// Whether a reflection probe replaces this kind of light (1 bounce, 2 reflections) at world point w anyway: then
// there's no point tracing it.
bool probe_overrides(vec3 w, int what) {
	for (int i = 0; i < f.probes.x; i++) {
		if ((int(f.probe_core[i].w) & what) == 0) {
			continue;
		}
		vec3 l = vec3(dot(f.probe_x[i].xyz, w) + f.probe_x[i].w, dot(f.probe_y[i].xyz, w) + f.probe_y[i].w, dot(f.probe_z[i].xyz, w) + f.probe_z[i].w);
		if (all(lessThanEqual(abs(l), f.probe_core[i].xyz))) {
			return true;
		}
	}
	return false;
}

// Godot packs roughness with a dynamic-object flag (above one half: mirrored) and a 127 / 255 scale.
// Unshaded materials write roughness 1 exactly (byte 127, or 128 when dynamic); lit ones stay below it (the scene
// shader's normal-roughness output).
bool unlit_pixel(float w) {
	float b = round(w * 255.0);
	return b == 127.0 || b == 128.0;
}

float decode_roughness(float w) {
	if (w > 0.5) {
		w = 1.0 - w;
	}
	return w / (127.0 / 255.0);
}

float linear_depth(float depth, float near, float far) {
	float z = depth * 2.0 - 1.0;
	return 2.0 * near * far / (far + near + z * (far - near));
}

// The view point at pixel px's center (px: its index; pixel_from_view gives continuous coordinates, its center at
// px + 0.5).
vec3 view_from_pixel(vec2 px, float depth, vec4 pi, float near, float far) {
	vec3 p;
	p.z = -linear_depth(depth, near, far);
	p.xy = ((px + 0.5) * pi.xy + pi.zw) * p.z;
	p.y = -p.y;
	return p;
}

// How the depth buffer changes by a pixel along way (x), from the side of px that goes on more evenly (a plane's values
// change evenly) and is on screen, and how uneven that side is (y).
vec2 depth_step(sampler2D depth_tex, ivec2 px, ivec2 way, float depth) {
	ivec2 last = f.sizes.xy - 1;
	float a = texelFetch(depth_tex, max(px - way, ivec2(0)), 0).r;
	float b = texelFetch(depth_tex, min(px + way, last), 0).r;
	float a_off = abs(2.0 * a - texelFetch(depth_tex, max(px - 2 * way, ivec2(0)), 0).r - depth);
	float b_off = abs(2.0 * b - texelFetch(depth_tex, min(px + 2 * way, last), 0).r - depth);
	bool a_side = any(greaterThan(px + 2 * way, last)) || (a_off < b_off && all(greaterThanEqual(px, 2 * way)));
	return a_side ? vec2(depth - a, a_off) : vec2(b - depth, b_off);
}

// The way a pixel's surface faces, without its normal map: by the depths around it. Its shaded normal n where the two are
// close (a mesh's smooth shading over flat triangles), or where the depths don't tell (a sliver).
vec3 surface_normal(sampler2D depth_tex, ivec2 px, float depth, vec3 p, vec3 n) {
	vec2 step_x = depth_step(depth_tex, px, ivec2(1, 0), depth);
	vec2 step_y = depth_step(depth_tex, px, ivec2(0, 1), depth);
	vec3 across_x = view_from_pixel(vec2(px) + vec2(1.0, 0.0), depth + step_x.x, f.proj_info, f.clip.x, f.clip.y) - p;
	vec3 across_y = view_from_pixel(vec2(px) + vec2(0.0, 1.0), depth + step_y.x, f.proj_info, f.clip.x, f.clip.y) - p;
	vec3 flat_n = normalize(cross(across_y, across_x));
	bool even = step_x.y + step_y.y < 0.02 * (abs(step_x.x) + abs(step_y.x)) + 1e-6 * depth;
	return dot(flat_n, n) > 0.95 || !even || any(isnan(flat_n)) ? n : flat_n;
}

// Where a pixel's rays start: off the surface toward the camera, where nothing is (along the normal, where bodies meet,
// the lowest pixels of one would start inside the other), and a little along the normal for a surface seen edge on.
vec3 ray_start(vec3 p, vec3 n) {
	return p - normalize(p) * (0.002 + 0.0005 * -p.z) + n * (0.002 + 0.0002 * -p.z);
}

vec2 pixel_from_view(vec3 v, vec4 pi) {
	vec2 ab = vec2(v.x, -v.y) / v.z;
	return (ab - pi.zw) / pi.xy;
}

vec3 view_from_linear(vec2 px, float linear, vec4 pi) {
	vec3 p;
	p.z = -linear;
	p.xy = ((px + 0.5) * pi.xy + pi.zw) * p.z;
	p.y = -p.y;
	return p;
}

bool on_screen(vec2 px) {
	return all(greaterThanEqual(px, vec2(0.0))) && all(lessThan(px, vec2(f.sizes.xy)));
}

// A march step found the ray behind the depth buffer: the crossing between the step before (in front) and this one,
// by bisection. Taking the step itself puts the hit at a slightly different spot on each texel and frame, which
// shows as glitter where a surface is seen in a mirror.
float refine_hit(sampler2D depth_tex, vec3 origin, vec3 dir, float in_front, float behind) {
	for (int i = 0; i < 6; i++) {
		float mid = 0.5 * (in_front + behind);
		vec3 q = origin + dir * mid;
		vec2 qp = clamp(pixel_from_view(q, f.proj_info), vec2(0.0), vec2(f.sizes.xy) - 1.0);
		float sd = texelFetch(depth_tex, ivec2(qp), 0).r;
		float surface = sd > 0.0 ? linear_depth(sd, f.clip.x, f.clip.y) : 1e9;
		if (-q.z > surface) {
			behind = mid;
		} else {
			in_front = mid;
		}
	}
	return behind;
}

// Interleaved gradient noise: a value in [0, 1) per pixel, unlike its neighbors'.
float ign(vec2 p) {
	return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

// Two directions across unit direction d (a disk facing along it).
mat2x3 across(vec3 d) {
	vec3 t = normalize(cross(abs(d.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), d));
	return mat2x3(t, cross(d, t));
}

// The way toward a point of a sphere light of radius p_size whose middle lies along to, dist away, picked by xi evenly
// over the cone it fills (a sun: 1 away, as big as the sine of its angular radius); reach: how far to inside it.
vec3 toward_light(vec3 to, float dist, float p_size, vec2 xi, out float r_reach) {
	vec3 l = to / max(dist, 1e-4);
	float s2 = min(p_size / max(dist, 1e-4), 1.0);
	s2 *= s2;
	float u = xi.x * s2 / (1.0 + sqrt(1.0 - s2)); // 1 less the cosine off l
	r_reach = dist * (1.0 - u);
	return normalize(l * (1.0 - u) + across(l) * (sqrt(u * (2.0 - u)) * vec2(cos(6.2831853 * xi.y), sin(6.2831853 * xi.y))));
}

// Where a current view-space point was on last frame's screen, less how far the camera shift (TAA, FSR) moved since:
// a still view finds the same pixel.
vec2 prev_pixel(vec3 v, out float prev_depth) {
	vec3 w = (f.view_to_world * vec4(v, 1.0)).xyz;
	vec3 pv = (f.world_to_prev_view * vec4(w, 1.0)).xyz;
	prev_depth = -pv.z;
	return pixel_from_view(pv, f.prev_proj_info) + f.shift.xy;
}

// A unit direction as two numbers within [-1, 1] (octahedral), and back.
vec2 oct_encode(vec3 n) {
	n /= abs(n.x) + abs(n.y) + abs(n.z);
	return n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
}

vec3 oct_decode(vec2 e) {
	vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
	if (n.z < 0.0) {
		n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
	}
	return normalize(n);
}

// How far off the ray an eye at the origin sees reflected at x (normal n) is from pointing at p_to: two places show the
// same reflection where that is small against the width of their roughness.
vec3 reflects_past(vec3 x, vec3 n, vec3 p_to) {
	return reflect(normalize(x), n) - normalize(p_to - x);
}

// How wide a roughness spreads a reflection, as an angle, squared: half the light falls within it. The normals' rounding
// (8 bits) turns the ray by up to 0.01 on its own: forgiven, but on a mirror, which would blur.
float reflected_width2(float rough) {
	float a = rough * rough;
	return a * a + 1e-4 * smoothstep(0.0, 0.05, rough) + 1e-6;
}

// A texel on a bent surface shows all the directions its ray turns through on the way to the next one: this much of that
// turn, squared, widens its lobe.
const float TEXEL_WIDTH2 = 0.35;

// A normal in one float, kept between frames (octahedral, 10 bits an axis; 0: none).
float pack_normal(vec3 n) {
	uvec2 q = uvec2(round(clamp(oct_encode(n) * 0.5 + 0.5, 0.0, 1.0) * 1023.0));
	return float(q.x * 1024u + q.y) + 1.0;
}

vec3 unpack_normal(float v) {
	uint u = uint(v - 1.0);
	return oct_decode(vec2(float(u >> 10u), float(u & 1023u)) / 1023.0 * 2.0 - 1.0);
}

// The light sources changed this frame (a lamp switched, an emitter gone): the GI's histories start over.
bool light_restart() {
	return f.reflect.w == 0.0;
}

// A pixel's linear depth (half float; 0: no lit surface) and view-space normal (octahedral, 8 bits an axis) in one uint.
uint pack_guide(float z, vec3 n) {
	uvec2 q = uvec2(round(clamp(oct_encode(n) * 0.5 + 0.5, 0.0, 1.0) * 255.0));
	return packHalf2x16(vec2(z, 0.0)) | (q.x << 16u) | (q.y << 24u);
}

vec3 guide_normal(uint g) {
	return oct_decode(vec2(uvec2(g >> 16u, g >> 24u) & 255u) / 255.0 * 2.0 - 1.0);
}

float pow8(float x) {
	x *= x;
	x *= x;
	return x * x;
}

float pow32(float x) {
	x = pow8(x);
	x *= x;
	return x * x;
}

// The frame pixel that texel t of one of our smaller buffers stands for (size: its texels; each covers a whole number of
// pixels), and where frame pixel p lies among those texels, both by index: texel_at(frame_pixel(t)) is t.
ivec2 frame_pixel(ivec2 t, ivec2 size) {
	ivec2 each = f.sizes.xy / size;
	return t * each + each / 2;
}

vec2 texel_at(vec2 p, ivec2 size) {
	ivec2 each = f.sizes.xy / size;
	return (p - vec2(each / 2)) / vec2(each);
}

// The frame pixel under pixel px of the GI buffer (size: its pixels), which Godot reads by the place on screen.
ivec2 shown_pixel(ivec2 px, ivec2 size) {
	return ivec2((vec2(px) + 0.5) * vec2(f.sizes.xy) / vec2(size));
}

// Value n of an additive sequence (0 to 1) of this step, a fraction in 1 / 2^32: exact however far n goes, where a
// float's product with it runs out of digits within hours of frames.
const uint STEP_G = 2654435769u; // 0.6180339887
const uvec2 STEP_R2 = uvec2(3242174889u, 2447445414u); // 0.7548776662, 0.5698402910
float sequence(uint n, uint step) {
	return float((n * step) >> 8) / 16777216.0;
}

vec2 sequence(uint n, uvec2 step) {
	return vec2((n * step) >> 8) / 16777216.0;
}

// Below this roughness (0.03 is kept as 4 / 127) a surface is a mirror: one exact ray a texel, built up to the full picture by PASS_MIRROR.
const float MIRROR_ROUGH = 0.035;

// Where on screen (continuous pixels) a mirror's reflection texel t looks this frame: each of its 2 x 2 pixels by turns,
// another than the texels beside it, and elsewhere in the pixel each round.
vec2 mirror_spot(ivec2 t) {
	uint turn = f.cache.x & 3u;
	ivec2 pixel = ivec2(int(turn == 1u || turn == 2u), int(turn & 1u)) ^ (t.yx & 1);
	return vec2(t * 2 + pixel) + sequence(((f.cache.x >> 2) & 15u) + 1u, STEP_R2);
}

// Where the plane through view point p facing n is at this place on screen (continuous pixels), close to p.
vec3 at_plane(vec3 p, vec3 n, vec2 at) {
	vec3 d = view_from_linear(at - 0.5, 1.0, f.proj_info);
	float k = dot(p, n) / min(dot(d, n), -1e-4);
	return d * clamp(k, -0.9 * p.z, -1.1 * p.z);
}

// The way a mirror faces, off pixels from the middle of pixel px. Finer than its normal nr is kept, whose steps show in
// what it reflects: a flat one's by the depths around, a bent one's smoothed over the pixels around.
vec3 mirror_normal(sampler2D depths, sampler2D normals, ivec2 px, float depth, vec4 nr, vec2 off) {
	const ivec2 WAYS[4] = ivec2[](ivec2(2, 0), ivec2(0, 2), ivec2(2, 2), ivec2(2, -2));
	ivec2 last = f.sizes.xy - 1;
	vec3 mid = normalize(nr.xyz * 2.0 - 1.0);
	vec3 sum = mid;
	vec3 lean[2] = vec3[](vec3(0.0), vec3(0.0));
	float count = 1.0;
	bool level = true;
	for (int k = 0; k < 4; k++) {
		vec3 a = normalize(texelFetch(normals, clamp(px + WAYS[k], ivec2(0), last), 0).xyz * 2.0 - 1.0);
		vec3 b = normalize(texelFetch(normals, clamp(px - WAYS[k], ivec2(0), last), 0).xyz * 2.0 - 1.0);
		level = level && a == mid && b == mid;
		if (length(a + b - 2.0 * mid) < 0.02) {
			sum += a + b;
			count += 2.0;
			if (k < 2) {
				lean[k] = 0.25 * (a - b);
			}
		}
	}
	vec3 n = normalize(sum / count + lean[0] * off.x + lean[1] * off.y);
	if (level) {
		// The depth buffer's values, and with them 1 / distance, change evenly over a plane.
		vec4 d = vec4(texelFetch(depths, max(px - WAYS[0], ivec2(0)), 0).r, texelFetch(depths, min(px + WAYS[0], last), 0).r, texelFetch(depths, max(px - WAYS[1], ivec2(0)), 0).r, texelFetch(depths, min(px + WAYS[1], last), 0).r);
		if (max(abs(d.x + d.y - 2.0 * depth), abs(d.z + d.w - 2.0 * depth)) < 1e-5 * depth) {
			float range = f.clip.y - f.clip.x;
			vec2 slope = 0.25 * (d.yw - d.xz) * range / f.proj_info.xy * vec2(1.0, -1.0);
			vec2 at = (vec2(px) + 0.5) * f.proj_info.xy + f.proj_info.zw;
			vec3 plane = normalize(vec3(-slope, depth * range + f.clip.x - slope.x * at.x + slope.y * at.y));
			n = distance(plane, n) < 0.01 ? plane : n;
		}
	}
	return n;
}

// A hit share rounded to the nearest half float before it's stored in one: the store may round down, and a closed
// room's 0.9999999 (a mean of ones) turns into 0.9995, Godot filling the rest with the sky's light.
vec4 round_hits(vec4 c) {
	if (c.a >= 0.25) {
		float steps = c.a >= 0.5 ? 2048.0 : 4096.0;
		c.a = floor(c.a * steps + 0.5) / steps;
	}
	return c;
}

// Light per ray that hit and the share that hit, as Godot's GI buffers take them: a half float near 1 is too coarse a
// share for a room under a bright sky (its steps show as bands), so what goes in is the rest, the share of Godot's own
// light the surface keeps, negative (scene_forward_clustered.glsl, over_own_light). Past 1 (light too bright for a half
// float, divided by it) it goes in as it is.
vec4 to_gi_buffer(vec4 c) {
	return vec4(c.rgb, c.a > 1.0 ? c.a : c.a - 1.0001);
}

// The direction of a texel's light, kept beside it: how its luminance (xy) and its hit share (zw) change as the surface's
// normal n turns, per unit the normal moves along these two directions across it. Texels facing about the same way have
// about the same two, so filters average their slopes as they are.
mat2x3 slope_axes(vec3 n) {
	// The axis is one few surfaces face: around it the two spin.
	vec3 t = normalize(cross(n, vec3(0.36, 0.48, 0.8)) + 1e-6);
	return mat2x3(t, cross(n, t));
}

// Light with slope s, as a surface whose normal is turn farther along the two axes would get it.
vec4 turned_light(vec4 light, vec4 s, vec2 turn) {
	float lum = dot(light.rgb, vec3(0.2126, 0.7152, 0.0722));
	float scale = lum > 1e-6 ? clamp(1.0 + dot(s.xy, turn) / lum, 0.0, 3.0) : 1.0;
	return vec4(light.rgb * scale, clamp(light.a + dot(s.zw, turn), 0.0, 1.0));
}

// The same for a normal map's tilt, up to edge on, over the light the flat surface gathers. Turned away, light from one
// direction fades with the cosine until it is behind, light from everywhere half as fast (the rest is the surface's own).
// Taken as six tenths of the first kind, which fits a path-traced crate best, lit from ahead or from the side.
vec4 tilted_light(vec4 light, vec4 s, vec2 turn) {
	float tilt = sqrt(max(1.0 - dot(turn, turn), 0.0));
	float open = 0.5 + 0.5 * tilt;
	float lum = dot(light.rgb, vec3(0.2126, 0.7152, 0.0722));
	float scale = lum > 1e-6 ? min(mix(open, max(tilt + dot(s.xy, turn) / (lum * 0.6), 0.0), 0.6), 3.0) : open;
	return vec4(light.rgb * scale, 1.0 - clamp((1.0 - light.a) * open - dot(s.zw, turn), 0.0, 1.0));
}

// Whether history texel t (linear depth z last frame) lies on the plane through world point w facing wn. Its center
// is up to a texel away from w: on a surface seen edge-on, a depth comparison would fail there.
bool on_history_plane(ivec2 t, float z, vec3 w, vec3 wn, float slack) {
	vec3 q = view_from_linear(vec2(frame_pixel(t, f.sizes.zw)), z, f.prev_proj_info);
	vec3 pw = (f.world_to_prev_view * vec4(w, 1.0)).xyz;
	return z > 0.0 && abs(dot(mat3(f.world_to_prev_view) * wn, q - pw)) < 0.02 + 0.01 * z + slack;
}

// Near a body that moved lately, the most it moved in a frame: a surface there may be that far off its plane of last
// frame.
float mover_step(vec3 w) {
	float step = 0.0;
	for (int i = 0; i < f.movers.x; i++) {
		if (all(greaterThanEqual(w, f.mover_lo[i].xyz)) && all(lessThanEqual(w, f.mover_hi[i].xyz))) {
			step = max(step, f.mover_lo[i].w);
		}
	}
	return step;
}

// The face of emissive i's box that glows toward x across its axis k (ax; ay and az the next two, l their half lengths):
// its centre and outward normal. False: none does.
bool emissive_face(int i, int k, vec3 x, vec3 ax, vec3 ay, vec3 az, vec3 l, out vec3 r_c, out vec3 r_n) {
	vec3 c = f.emit_center[i].xyz;
	r_c = c;
	r_n = vec3(0.0, 1.0, 0.0);
	int front = int(f.emit_box[i].w);
	if ((front >= 0 && k != front) || l.y < 1e-5 || l.z < 1e-5) {
		return false;
	}
	vec3 fn = l.x > 1e-5 ? ax / l.x : normalize(cross(ay, az));
	float side = dot(x - c, fn);
	if (front >= 0 ? dot(fn, vec3(f.emit_x[i].w, f.emit_y[i].w, f.emit_z[i].w)) < 0.0 : side < 0.0) {
		fn = -fn;
		side = -side;
	}
	if (side - l.x <= 1e-4) {
		return false;
	}
	r_c = c + fn * l.x;
	r_n = fn;
	return true;
}

// On to the next axis (the loops over a box's faces: arrays picked from by a loop's index cost more than this).
void next_axis(inout vec3 ax, inout vec3 ay, inout vec3 az, inout vec3 l) {
	vec3 was = ax;
	ax = ay;
	ay = az;
	az = was;
	l = l.yzx;
}

// One edge of a polygon (from unit direction a to b, seen from x) in Lambert's formula: the angle between them, times the
// cosine at x (normal n) of the plane through them, over 2 pi. The angle over its sine as fitted for area lights (Hill and
// Heitz 2016, the 2 pi included), within 0.1%.
vec3 lambert_edge_vector(vec3 a, vec3 b) {
	float x = dot(a, b);
	float y = abs(x);
	float v = (0.8543985 + (0.4965155 + 0.0145206 * y) * y) / (3.4175940 + (4.1616724 + y) * y);
	float theta_sin = x > 0.0 ? v : 0.5 * inversesqrt(max(1.0 - x * x, 1e-7)) - v;
	return theta_sin * cross(a, b);
}

float lambert_edge(vec3 a, vec3 b, vec3 n) {
	return dot(n, lambert_edge_vector(a, b));
}

// Edge a to b of a polygon (relative to x; da, db their heights over x's horizon) cut at the horizon: its part above,
// and where it goes below (r_down) or comes back up (r_up).
float horizon_edge(vec3 a, vec3 b, float da, float db, vec3 n, inout vec3 r_down, inout vec3 r_up) {
	if (da < 0.0 && db < 0.0) {
		return 0.0;
	}
	if (da >= 0.0 && db >= 0.0) {
		return lambert_edge(normalize(a), normalize(b), n);
	}
	vec3 m = normalize(a + (b - a) * (da / (da - db)));
	if (da >= 0.0) {
		r_down = m;
		return lambert_edge(normalize(a), m, n);
	}
	r_up = m;
	return lambert_edge(m, normalize(b), n);
}

// The emissive whose box holds world point w (a little grown), or -1.
int emissive_at(vec3 w) {
	for (int i = 0; i < int(f.reflect.z); i++) {
		vec3 d = w - f.emit_center[i].xyz;
		if (dot(d, d) > f.emit_color[i].w) {
			continue;
		}
		vec3 ax = f.emit_x[i].xyz;
		vec3 ay = f.emit_y[i].xyz;
		vec3 az = f.emit_z[i].xyz;
		vec3 l = f.emit_box[i].xyz;
		if (all(lessThanEqual(abs(vec3(dot(d, ax), dot(d, ay), dot(d, az))), l * (l + 0.03)))) {
			return i;
		}
	}
	return -1;
}

)"
					   R"(
// The light emissive i gives x (normal n) if nothing is in the way. r_light as the GI buffer holds light (irradiance /
// pi): its glow times the share of x's cosine-weighted hemisphere its faces cover, each cut at x's horizon (Lambert's
// formula for a polygon, exact for a diffuse surface). r_reflected, when p_sharpness > 0, as a reflection buffer holds
// it: its glow averaged over the specular lobe around r (a spherical Gaussian of p_sharpness, as GGX is fitted; p_norm
// its normalization over 2 pi, lobe_norm), each face a Gaussian of the solid angle and direction its vector form factor
// gives (as a sphere's, Heitz 2017).
float lobe_norm(float p_sharpness) {
	return p_sharpness / (1.0 - exp(-2.0 * p_sharpness));
}

void emissive_exact(vec3 x, vec3 n, vec3 r, float p_sharpness, float p_norm, int i, out vec3 r_light, out vec3 r_reflected) {
	float ff = 0.0;
	float reflected = 0.0;
	vec3 axis = f.emit_x[i].xyz;
	vec3 u = f.emit_y[i].xyz;
	vec3 v = f.emit_z[i].xyz;
	vec3 lens = f.emit_box[i].xyz;
	for (int a = 0; a < 3; a++, next_axis(axis, u, v, lens)) {
		vec3 fc;
		vec3 fn;
		if (!emissive_face(i, a, x, axis, u, v, lens, fc, fn)) {
			continue;
		}
		vec3 to = fc - x;
		float d2 = dot(to, to);
		vec3 vff; // the face's vector form factor, uncut
		if (d2 > 1024.0 * dot(u + v, u + v)) {
			// Far off, where the exact sum runs out of float precision: area times both cosines over pi d^2.
			vff = to * (4.0 * lens.y * lens.z * dot(-to, fn) / (3.14159265 * d2 * d2));
			ff += max(dot(n, vff), 0.0);
		} else {
			vec3 p0 = to - u - v;
			vec3 p1 = to + u - v;
			vec3 p2 = to + u + v;
			vec3 p3 = to - u + v;
			float h0 = dot(n, p0);
			float h1 = dot(n, p1);
			float h2 = dot(n, p2);
			float h3 = dot(n, p3);
			bool above = min(min(h0, h1), min(h2, h3)) >= 0.0;
			if (above || p_sharpness > 0.0) {
				vec3 q0 = normalize(p0);
				vec3 q1 = normalize(p1);
				vec3 q2 = normalize(p2);
				vec3 q3 = normalize(p3);
				vff = lambert_edge_vector(q0, q1) + lambert_edge_vector(q1, q2) + lambert_edge_vector(q2, q3) + lambert_edge_vector(q3, q0);
				vff = dot(vff, to) < 0.0 ? -vff : vff; // its winding either way
			}
			if (above) {
				// All of it above the horizon (most of the time): nothing to cut.
				ff += abs(dot(n, vff));
			} else {
				vec3 down = vec3(0.0);
				vec3 up = vec3(0.0);
				float s = horizon_edge(p0, p1, h0, h1, n, down, up) + horizon_edge(p1, p2, h1, h2, n, down, up) + horizon_edge(p2, p3, h2, h3, n, down, up) + horizon_edge(p3, p0, h3, h0, n, down, up);
				if (dot(down, down) > 0.0 && dot(up, up) > 0.0) {
					s += lambert_edge(down, up, n); // along the horizon, closing the part above it
				}
				ff += abs(s);
			}
		}
		float len2 = dot(vff, vff);
		if (p_sharpness > 0.0 && len2 > 1e-24) {
			float inv = inversesqrt(len2);
			vec3 dir = vff * inv;
			float rise = dot(n, dir);
			if (rise > 0.0) {
				// A sphere's form factor is sin^2 of its angular radius, its solid angle 2 pi (1 - cos): as a Gaussian,
				// of sharpness 2 pi over that.
				float len = min(len2 * inv, 1.0);
				float sharp = (1.0 + sqrt(1.0 - len)) / len;
				float c = dot(dir, r);
				float sp = sharp * p_sharpness;
				float m = sqrt(sharp * sharp + p_sharpness * p_sharpness + 2.0 * sp * c);
				// m - sharp - p_sharpness without the cancellation of large terms.
				float k = 2.0 * sp * (c - 1.0) / (m + sharp + p_sharpness);
				float g = exp(k);
				if (m < 8.0) {
					g -= exp(k - 2.0 * m);
				}
				reflected += g / m * min(rise * 4.0, 1.0);
			}
		}
	}
	r_light = f.emit_color[i].rgb * ff;
	r_reflected = f.emit_color[i].rgb * (reflected * p_norm);
}
)";

// The radiance cache's layout and lookup: part of WORLD, and in the resolve.
const char *CACHE = R"(
// The radiance cache. A cell's hash picks its entry in the lookup table, which holds its slot (low 17 bits) and a
// fingerprint of its key (high 15; 0: empty): found in one read, no search. A hash another cell holds has no cell.
// Before the table, cache_keys holds each slot's key (odd; 0: free) and lookup entry, the freed slots' stack and its
// counters. A slot's cell holds where it was first hit (w: the frame a pixel's ray last used it), its normal
// (w: refinements so far), its albedo, the bounce light arriving (a running mean, as the GI buffer holds it) and the
// light leaving it.
#ifndef CACHE_KEYS
#define CACHE_KEYS 6 // its binding, and the cells'
#define CACHE_CELLS 7
#define CACHE_ACCESS
#endif
layout(std430, set = 0, binding = CACHE_KEYS) restrict CACHE_ACCESS buffer CacheKeys {
	uint k[];
}
cache_keys;
struct Cell {
	vec4 pos;
	vec4 normal;
	vec4 albedo;
	vec4 incoming; // light, as outgoing and sources: at an exposure of 1 (it changes, and the views may differ)
	vec4 outgoing;
	vec4 cover; // x: the share of the cell's square on its plane that its surface covers, y: the tests it's from
	vec4 sources; // PT's: the light arriving straight from the emissives and the sky (a running mean); incoming then the bounce; w: the frame a mirror last read it
};
layout(std430, set = 0, binding = CACHE_CELLS) restrict CACHE_ACCESS buffer CacheCells {
	Cell c[];
}
cells;
const uint CACHE_N = 131072u; // CACHE_SLOTS
const uint CACHE_ENTRY = CACHE_N; // each slot's lookup entry
const uint CACHE_STACK = 2u * CACHE_N; // the freed slots
const uint CACHE_TOP = 3u * CACHE_N; // how many are on the stack
const uint CACHE_FRESH = CACHE_TOP + 1u; // the first slot never used yet
const uint CACHE_LOOKUP = CACHE_TOP + 4u;
const uint CACHE_LOOKUP_MASK = (1u << 21u) - 1u; // CACHE_LOOKUP_SIZE - 1
const uint CACHE_BUSY = 0xffffffffu; // an entry being claimed

uint hash_u(uint x) {
	x ^= x >> 16;
	x *= 0x7feb352du;
	x ^= x >> 15;
	x *= 0x846ca68bu;
	x ^= x >> 16;
	return x;
}

// The cache's level at x: cells a quarter meter across near the camera, doubling with each doubling of distance past 8 m.
uint cache_level(vec3 x) {
	float dist = length(x - f.view_to_world[3].xyz);
	return uint(clamp(floor(log2(max(dist, 1.0) / 8.0)) + 1.0, 0.0, 5.0));
}

uint cache_facing(vec3 n) {
	vec3 a = abs(n);
	return a.x > a.y && a.x > a.z ? (n.x > 0.0 ? 0u : 1u) : (a.y > a.z ? (n.y > 0.0 ? 2u : 3u) : (n.z > 0.0 ? 4u : 5u));
}

// A cell's lookup entry and key.
void cache_hash(ivec3 cell, uint facing, uint level, out uint r_entry, out uint r_key) {
	uint h = hash_u(uint(cell.x) + hash_u(uint(cell.y) + hash_u(uint(cell.z) + hash_u(facing * 8u + level))));
	r_entry = CACHE_LOOKUP + (h & CACHE_LOOKUP_MASK);
	r_key = hash_u(h ^ 0x9e3779b9u) | 1u;
}

// The fingerprint an entry holds for key: 1 to 0x7ffe, never an empty or busy entry's.
uint cache_print(uint key) {
	return (key >> 17u) % 0x7ffeu + 1u;
}
)";

// The collision shapes the rays fall back on (bindings 4 and 5), and the light leaving them; spliced in at @WORLD@ by
// the shaders that trace (which bind the depth and colour at 0 and 2).
const char *WORLD = R"(
struct Primitive {
	vec4 r0;
	vec4 r1;
	vec4 r2;
	vec4 shape;
	vec4 albedo;
	vec4 emission;
	vec4 glow_lo; // where on the shape the glow is, in its local frame (w 1: set; 2: on its glowing triangles; unset: all of it)
	vec4 glow_hi; // w: 1 for a traced skinned mesh
};
layout(std430, set = 0, binding = 4) restrict readonly buffer Primitives {
	Primitive p[];
}
prims;

// Hull planes (normal, offset), mesh triangles (three corners), and the trees over a mesh's triangles and over the shapes.
// A tree: its box's low corner (w: its root's link), what a step of its nodes' boxes is along each axis, then its nodes but
// the root, a vec4 each: x, y, z its box in steps (the low side's in the low 16 bits), w its link. A link: an inner node's
// first child, the second right after it; a leaf's LEAF, its shapes or triangles less one (2 bits), the first of them.
layout(std430, set = 0, binding = 10) restrict readonly buffer Geometry {
	vec4 v[];
}
geo;
const uint LEAF = 0x80000000u;

// 1 / d for the box tests, never dividing by zero: with a sun square to an axis (a component of exactly 0) scene_exit came
// out as 0 on some frames, a whole pass at a time, and the rays from the sky started under the roofs.
vec3 inverse_dir(vec3 d) {
	return 1.0 / mix(d, vec3(1e-8), lessThan(abs(d), vec3(1e-8)));
}

// The color of the triangle the last trace hit, plus 1 (a traced mesh's triangles carry their own); zero when it hit
// something else, or a triangle without one (its shape's albedo). x negative: the triangle glows (-0.25: no color).
vec3 traced_albedo = vec3(0.0);

// While set, traces see only static bodies' shapes (what a reflection probe's capture can be trusted to hold).
bool trace_static_only = false;

// Triangles nearer than this along a ray don't count: a triangle mesh is hit from either side, so a ray from a surface
// a little behind its mesh shape (not quite where the mesh drawn is) would hit it at once.
float mesh_min_t = 0.0;

#ifdef MESH_LOOKS
int traced_triangle = 0; // the mesh triangle the last trace hit, and where on it
vec2 traced_at = vec2(0.0);
#endif

vec3 triangle_albedo(int tris, int k) {
	return vec3(geo.v[tris + k * 3].w, geo.v[tris + k * 3 + 1].w, geo.v[tris + k * 3 + 2].w);
}

#ifdef INSIDE_SHAPE
// Inside round shape q (a sphere, capsule or cylinder), the nearest way out of it from local point lo, not
// normalized; outside, zero.
vec3 outward(Primitive q, vec3 lo, int type) {
	if (type == 1) {
		return dot(lo, lo) < q.shape.y * q.shape.y ? lo : vec3(0.0);
	} else if (type == 2) {
		float half_len = max(q.shape.z - q.shape.y, 0.0);
		vec3 v = lo - vec3(0.0, clamp(lo.y, -half_len, half_len), 0.0);
		return dot(v, v) < q.shape.y * q.shape.y ? v : vec3(0.0);
	}
	float side = q.shape.y - length(lo.xz);
	float cap = q.shape.z - abs(lo.y);
	if (min(side, cap) <= 0.0) {
		return vec3(0.0);
	}
	return side < cap ? vec3(lo.x, 0.0, lo.z) : vec3(0.0, sign(lo.y), 0.0);
}
#endif

// Shape q (not a mesh) along a world-space ray, if closer than best; its world normal.
bool hit_primitive(Primitive q, vec3 o, vec3 d, inout float best, out vec3 normal) {
	vec3 lo = vec3(dot(q.r0.xyz, o) + q.r0.w, dot(q.r1.xyz, o) + q.r1.w, dot(q.r2.xyz, o) + q.r2.w);
	vec3 ld = vec3(dot(q.r0.xyz, d), dot(q.r1.xyz, d), dot(q.r2.xyz, d));
	vec3 n;
	float t;
	int type = int(q.shape.x + 0.5);
	if (type == 4) {
		// Convex hull: the ray's span inside every plane's half space.
		int first = floatBitsToInt(q.shape.y);
		int count = floatBitsToInt(q.shape.z);
		float t_in = -1e30;
		float t_out = best;
		for (int i = first; i < first + count; i++) {
			vec4 plane = geo.v[i];
			float denom = dot(plane.xyz, ld);
			float dist = dot(plane.xyz, lo) - plane.w;
			if (abs(denom) < 1e-12) {
				if (dist > 0.0) {
					return false;
				}
				continue;
			}
			float th = -dist / denom;
			if (denom < 0.0) {
				if (th > t_in) {
					t_in = th;
					n = plane.xyz;
				}
			} else {
				t_out = min(t_out, th);
			}
		}
		if (t_in > t_out || t_in >= best) {
			return false;
		}
		t = t_in;
	} else if (type == 2 || type == 3) {
		// Capsule / cylinder along local y: the infinite cylinder first, then the end caps (spheres or discs).
		float r = q.shape.y;
		float half_len = type == 2 ? max(q.shape.z - r, 0.0) : q.shape.z;
		vec3 pa = vec3(0.0, -half_len, 0.0);
		vec3 ba = vec3(0.0, 2.0 * half_len, 0.0);
		vec3 oa = lo - pa;
		float baba = dot(ba, ba);
		float bard = dot(ba, ld);
		float baoa = dot(ba, oa);
		float a = baba * dot(ld, ld) - bard * bard;
		float b = baba * dot(oa, ld) - baoa * bard;
		float c = baba * dot(oa, oa) - baoa * baoa - r * r * baba;
		float h = b * b - a * c;
		if (h < 0.0) {
			return false;
		}
		h = sqrt(h);
		t = (-b - h) / a;
		float y = baoa + t * bard;
		if (y > 0.0 && y < baba) {
			n = (oa + ld * t - ba * (y / baba)) / r;
		} else if (type == 2) {
			// The sphere at the end the ray reached.
			vec3 oc = y <= 0.0 ? oa : lo - (pa + ba);
			float qa = dot(ld, ld);
			float qb = dot(oc, ld);
			float qc = dot(oc, oc) - r * r;
			float qh = qb * qb - qa * qc;
			if (qh < 0.0) {
				return false;
			}
			t = (-qb - sqrt(qh)) / qa;
			n = oc + ld * t;
		} else {
			// The disc at the end the ray reached.
			t = ((y < 0.0 ? 0.0 : baba) - baoa) / bard;
			if (abs(b + a * t) >= h) {
				return false;
			}
			n = vec3(0.0, y < 0.0 ? -1.0 : 1.0, 0.0);
		}
		if (t >= best) {
			return false;
		}
	} else if (type == 0) {
		vec3 inv = inverse_dir(ld);
		vec3 t0 = (-q.shape.yzw - lo) * inv;
		vec3 t1 = (q.shape.yzw - lo) * inv;
		vec3 lo_t = min(t0, t1);
		vec3 hi_t = max(t0, t1);
		t = max(max(lo_t.x, lo_t.y), lo_t.z);
		float out_t = min(min(hi_t.x, hi_t.y), hi_t.z);
		if (t > out_t || t >= best) {
			return false;
		}
		n = t == lo_t.x ? vec3(-sign(ld.x), 0.0, 0.0) : (t == lo_t.y ? vec3(0.0, -sign(ld.y), 0.0) : vec3(0.0, 0.0, -sign(ld.z)));
	} else {
		float a = dot(ld, ld);
		float b = dot(lo, ld);
		float c = dot(lo, lo) - q.shape.y * q.shape.y;
		float h = b * b - a * c;
		if (h < 0.0) {
			return false;
		}
		t = (-b - sqrt(h)) / a;
		if (t >= best) {
			return false;
		}
		n = lo + ld * t;
	}
	if (t <= 0.0) {
		// Behind the ray's start, or around it. A round shape's mesh is drawn a little inside it, so a ray can start
		// inside one: passed through on its way out (from the shape's own surface), blocked on its way in, as by the
		// mesh (the floor under a character). A box or a hull is drawn as it is: what's inside one is hidden.
#ifdef INSIDE_SHAPE
		if (type >= 1 && type <= 3 && dot(outward(q, lo, type), ld) < 0.0) {
			best = min(best, 1e-3);
			normal = d; // along the ray: its inside
			return true;
		}
#endif
		return false;
	}
	best = t;
	traced_albedo = vec3(0.0);
	// Local to world for a normal: the transpose of the world-to-local rows.
	normal = normalize(n.x * q.r0.xyz + n.y * q.r1.xyz + n.z * q.r2.xyz);
	return true;
}

// Where a ray enters a node's box (1e30: it misses it, or only beyond best): its plane at step q lies q * per_step + from
// along the ray.
float node_entry(uvec3 box, vec3 per_step, vec3 from, float best) {
	vec3 t0 = vec3(box & 0xffffu) * per_step + from;
	vec3 t1 = vec3(box >> 16u) * per_step + from;
	vec3 near_t = min(t0, t1);
	vec3 far_t = max(t0, t1);
	float enter = max(max(near_t.x, near_t.y), max(near_t.z, 0.0));
	float leave = min(min(far_t.x, far_t.y), min(far_t.z, best));
	return enter <= leave ? enter : 1e30;
}

)"
					R"(
#ifdef HARDWARE_RAYS
layout(set = 0, binding = 62) uniform accelerationStructureEXT scene_structure;
layout(std430, set = 0, binding = 63) restrict readonly buffer StructureSlots {
	int v[];
}
structure_slots;

// As the walk below, by a ray query: the scene holds triangle meshes alone.
int walk_world(vec3 o, vec3 d, inout float t, out vec3 normal, bool any_hit) {
	normal = vec3(0.0);
	if (f.counts.y == 0 || !(t > mesh_min_t)) {
		return -1;
	}
	uint mask = trace_static_only ? 1u : 0xffu;
	rayQueryEXT rq;
#ifdef BLOCKER_DISTANCE
	// Through a face it leaves a mesh by: the one it came in by is nearer, so it goes on.
	rayQueryInitializeEXT(rq, scene_structure, any_hit ? gl_RayFlagsNoOpaqueEXT : gl_RayFlagsOpaqueEXT, mask, o, mesh_min_t, d, t);
	while (rayQueryProceedEXT(rq)) {
		rayQueryConfirmIntersectionEXT(rq);
		if (!rayQueryGetIntersectionFrontFaceEXT(rq, false)) { // Vulkan's front is Godot's back
			rayQueryTerminateEXT(rq);
		}
	}
#else
	rayQueryInitializeEXT(rq, scene_structure, any_hit ? gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT : gl_RayFlagsOpaqueEXT, mask, o, mesh_min_t, d, t);
	while (rayQueryProceedEXT(rq)) {
	}
#endif
	if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionTriangleEXT) {
		return -1;
	}
	t = rayQueryGetIntersectionTEXT(rq, true);
	int hit = structure_slots.v[rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true) + rayQueryGetIntersectionGeometryIndexEXT(rq, true)];
	if (any_hit) {
		return hit;
	}
	int k = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
	Primitive q = prims.p[hit];
	int tris = floatBitsToInt(q.shape.z);
	vec4 a = geo.v[tris + k * 3];
	vec4 b = geo.v[tris + k * 3 + 1];
	vec4 c = geo.v[tris + k * 3 + 2];
	vec3 n = cross(b.xyz - a.xyz, c.xyz - a.xyz);
	normal = normalize(n.x * q.r0.xyz + n.y * q.r1.xyz + n.z * q.r2.xyz);
	if (dot(normal, d) > 0.0) {
		normal = -normal; // hit from either side
	}
	traced_albedo = vec3(a.w, b.w, c.w);
#ifdef MESH_LOOKS
	traced_triangle = k;
	traced_at = rayQueryGetIntersectionBarycentricsEXT(rq, true);
#endif
	return hit;
}
#else
// The walks' stacks, in shared memory rather than registers (an array indexed at run time takes a register an entry,
// and a chain of selects an access): a thread's entries a group apart. Shared memory bounds how many groups run at once:
// the passes with a thread a pixel keep only the first WALK_SHARED there, the rest (seldom reached) in an array big
// enough (256 bytes) that AMD's driver doesn't put it in registers.
#ifdef MESH_WALK
#define WALK_DEPTH 40
#else
#define WALK_DEPTH 16
#endif
#ifndef WALK_SHARED
#define WALK_SHARED WALK_DEPTH
#endif
const uint WALK_GROUP = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
shared uint walk_stack[WALK_GROUP * WALK_SHARED];
#define WALK_AT(i) walk_stack[uint(i) * WALK_GROUP + gl_LocalInvocationIndex]
#if WALK_SHARED < WALK_DEPTH
uint walk_rest[65];
#endif

void walk_push(int at, uint node) {
#if WALK_SHARED < WALK_DEPTH
	if (at >= WALK_SHARED) {
		walk_rest[at - WALK_SHARED] = node;
		return;
	}
#endif
	WALK_AT(at) = node;
}

uint walk_pop(int at) {
#if WALK_SHARED < WALK_DEPTH
	if (at >= WALK_SHARED) {
		return walk_rest[at - WALK_SHARED];
	}
#endif
	return WALK_AT(at);
}

// The nearest shape along the ray, walking the tree near child first (the far one waits on the stack, and is skipped
// when a hit closer than its box has been found by then). With any_hit, the first shape in the way will do (shadow
// rays): returns at once.
// With triangle meshes among the shapes (MESH_WALK), the shape tree and the meshes' trees are walked in one loop, a node a
// step, all from one buffer: rays in different meshes keep stepping together, where walking each mesh in a loop of its
// own leaves the rest of their group idle until it's done. The shape tree then has leaves of one shape; a mesh's nodes
// sit above the shape tree's on the stack, so popping one of the shape tree's means the mesh is done.
int walk_world(vec3 o, vec3 d, inout float t, out vec3 normal, bool any_hit) {
	int hit = -1;
	if (f.counts.y == 0) {
		return hit;
	}
	int nodes = f.counts.y;
	vec3 inv = inverse_dir(d);
	vec3 per_step = f.tree_step.xyz * inv;
	vec3 from = (f.tree_lo.xyz - o) * inv;
	if (node_entry(uvec3(0xffff0000u), per_step, from, t) >= 1e30) {
		return hit;
	}
	uint link = floatBitsToUint(f.tree_lo.w);
	int top = 0;
#ifdef MESH_WALK
	int mesh = -1; // the record whose mesh is being walked
	int mesh_top = 0; // where its nodes start on the stack
	int mesh_tris = 0;
	vec3 lo; // the ray in its space
	vec3 ld;
#endif
	while (true) {
		if ((link & LEAF) == 0u) {
			vec4 a = geo.v[nodes + int(link)];
			vec4 b = geo.v[nodes + int(link) + 1];
			float ta = node_entry(floatBitsToUint(a.xyz), per_step, from, t);
			float tb = node_entry(floatBitsToUint(b.xyz), per_step, from, t);
			if (min(ta, tb) < 1e30) {
				bool a_first = ta <= tb;
				if (max(ta, tb) < 1e30 && top < WALK_DEPTH) {
					walk_push(top, a_first ? link + 1u : link);
					top++;
				}
				link = a_first ? floatBitsToUint(a.w) : floatBitsToUint(b.w);
				continue;
			}
		} else {
			int first = int(link & 0x1fffffffu);
			int last = first + int((link >> 29u) & 3u);
#ifdef MESH_WALK
			if (mesh >= 0) {
				for (int k = first; k <= last; k++) {
					vec3 a = geo.v[mesh_tris + k * 3].xyz;
					vec3 e1 = geo.v[mesh_tris + k * 3 + 1].xyz - a;
					vec3 e2 = geo.v[mesh_tris + k * 3 + 2].xyz - a;
					vec3 pv = cross(ld, e2);
					float det = dot(e1, pv);
					if (abs(det) < 1e-12) {
						continue;
					}
					float inv_det = 1.0 / det;
					vec3 tv = lo - a;
					float u = dot(tv, pv) * inv_det;
					if (u < 0.0 || u > 1.0) {
						continue;
					}
					vec3 qv = cross(tv, e1);
					float w = dot(ld, qv) * inv_det;
					if (w < 0.0 || u + w > 1.0) {
						continue;
					}
					float th = dot(e2, qv) * inv_det;
					if (th > mesh_min_t && th < t) {
						t = th;
						vec3 n = cross(e1, e2);
						if (dot(n, ld) > 0.0) {
							n = -n; // hit from either side
						}
						Primitive q = prims.p[mesh];
						normal = normalize(n.x * q.r0.xyz + n.y * q.r1.xyz + n.z * q.r2.xyz);
						hit = mesh;
						traced_albedo = triangle_albedo(mesh_tris, k);
#ifdef MESH_LOOKS
						traced_triangle = k;
						traced_at = vec2(u, w);
#endif
#ifdef BLOCKER_DISTANCE
						// Through a face it leaves the mesh by: the one it came in by is nearer.
						bool enters = det * dot(q.r0.xyz, cross(q.r1.xyz, q.r2.xyz)) < 0.0;
#else
						const bool enters = true;
#endif
						if (any_hit && enters) {
							return hit;
						}
					}
				}
			} else if (int(prims.p[first].shape.x + 0.5) == 5) {
				if (!trace_static_only || prims.p[first].emission.w >= 0.5) {
					// Into a mesh: the ray in its space, its own tree from its root.
					Primitive q = prims.p[first];
					vec3 mo = vec3(dot(q.r0.xyz, o) + q.r0.w, dot(q.r1.xyz, o) + q.r1.w, dot(q.r2.xyz, o) + q.r2.w);
					vec3 md = vec3(dot(q.r0.xyz, d), dot(q.r1.xyz, d), dot(q.r2.xyz, d));
					int at = floatBitsToInt(q.shape.y);
					vec4 tree_lo = geo.v[at];
					vec3 minv = inverse_dir(md);
					vec3 m_step = geo.v[at + 1].xyz * minv;
					vec3 m_from = (tree_lo.xyz - mo) * minv;
					if (node_entry(uvec3(0xffff0000u), m_step, m_from, t) < 1e30) {
						mesh = first;
						mesh_top = top;
						mesh_tris = floatBitsToInt(q.shape.z);
						nodes = at;
						lo = mo;
						ld = md;
						per_step = m_step;
						from = m_from;
						link = floatBitsToUint(tree_lo.w);
						continue;
					}
				}
			} else
#endif
			{
				for (int i = first; i <= last; i++) {
					if (trace_static_only && prims.p[i].emission.w < 0.5) {
						continue;
					}
					vec3 n;
					if (hit_primitive(prims.p[i], o, d, t, n)) {
						hit = i;
						normal = n;
						if (any_hit) {
							return hit;
						}
					}
				}
			}
		}
		// The next waiting node that could still hold something nearer than what's been hit.
		bool found = false;
		while (top > 0) {
			top--;
#ifdef MESH_WALK
			if (mesh >= 0 && top < mesh_top) {
#ifdef BLOCKER_DISTANCE
				if (any_hit && hit >= 0) {
					return hit; // the mesh it hit is done
				}
#endif
				mesh = -1;
				nodes = f.counts.y;
				inv = inverse_dir(d);
				per_step = f.tree_step.xyz * inv;
				from = (f.tree_lo.xyz - o) * inv;
			}
#endif
			vec4 a = geo.v[nodes + int(walk_pop(top))];
			if (node_entry(floatBitsToUint(a.xyz), per_step, from, t) < 1e30) {
				link = floatBitsToUint(a.w);
				found = true;
				break;
			}
		}
		if (!found) {
			break;
		}
	}
	return hit;
}
#endif

int trace_world(vec3 o, vec3 d, inout float t, out vec3 normal) {
	return walk_world(o, d, t, normal, false);
}

// trace_world from a point on emissive own (-1: none), passing through it: a box can't light itself, but seen edge on,
// a pixel can pair one face's depth with another's normal, and its rays then hit the face beside it (its whole glow).
int trace_from(vec3 o, vec3 d, inout float t, out vec3 normal, int own) {
	float reach = t;
	float start = 0.0;
	int hit = -1;
	// One trace_world call site: a second one doubles the shader's biggest function.
	for (int k = 0; k < (own >= 0 ? 2 : 1); k++) {
		t = reach - start;
		hit = trace_world(o + d * start, d, t, normal);
		t += start;
		if (own < 0 || hit < 0 || emissive_at(o + d * t) != own) {
			break;
		}
		start = t + 1e-3;
	}
	return hit;
}

// Whether anything lies along the ray before reach (shadow rays).
bool blocked(vec3 o, vec3 d, float reach) {
	vec3 n;
	return walk_world(o, d, reach, n, true) >= 0;
}

// Where a ray from x along d leaves the box around every shape.
float scene_exit(vec3 x, vec3 d) {
	if (f.counts.y == 0) {
		return 1.0;
	}
	vec3 inv = inverse_dir(d);
	vec3 far_t = max((f.tree_lo.xyz - x) * inv, (f.tree_lo.xyz + 65535.0 * f.tree_step.xyz - x) * inv);
	return max(min(min(far_t.x, far_t.y), far_t.z), 0.0) + 1.0;
}

// How far off a surface its rays start and the shadow rays to it end: what precision needs. Further off, light slips past
// what stands on the surface.
const float RAY_OFF = 0.002;
// How far short of a light its shadow rays stop.
const float LIGHT_GAP = 0.01;

// Whether light from p_reach away along l gets to a surface at x (facing n). Traced from the light's side: where bodies
// meet (a character standing in the floor), x lies inside one, and a ray leaving it doesn't see it.
bool arrives(vec3 x, vec3 n, vec3 l, float p_reach) {
	return !blocked(x + n * RAY_OFF + l * p_reach, -l, p_reach);
}

// Whether a ray from o along d that hit nothing within p_reach sees the sky.
bool sees_sky(vec3 o, vec3 d, float p_reach) {
	float exit = scene_exit(o, d);
	return exit <= p_reach || !blocked(o + d * p_reach, d, exit - p_reach);
}

// Whether a traced shadow layer's light (f.shadow_light_pos) reaches world point x (1) or not (0), toward the point of
// it xi picks (over a sun's angular size, a light's radius). 1 out of its range, where it gives nothing.
float light_reaches(vec3 x, int layer, vec2 xi) {
	vec4 lp = f.shadow_light_pos[layer];
	vec3 to = lp.w <= 0.0 ? lp.xyz : lp.xyz - x;
	float dist = length(to);
	if (lp.w > 0.0 && dist >= lp.w) {
		return 1.0;
	}
	float reach;
	vec3 d = toward_light(to, dist, f.shadow_light_size[layer >> 2][layer & 3], xi, reach);
	return blocked(x, d, lp.w <= 0.0 ? scene_exit(x, d) : reach - LIGHT_GAP) ? 0.0 : 1.0;
}

@CACHE@
// Whether the world_light being worked out is for a pixel's ray: the cells it reads stay alive.
bool reading_for_pixels = false;
// Whether the last world_light took an emitter's glow: light, not a bounce (PT's cap leaves it alone).
bool hit_glow = false;
// Last frame's image still holds the old light (the frame the light sources change): no hit's light is read from it.
bool stale_image = false;
// The cells still hold the old light too (the cache pass, that frame): a hit takes its glow and direct light alone.
bool stale_cells = false;
// The emissives' light comes from sampling them (PT): a hit on one leaves its glow out, not only on those lit as lights.
bool glow_sampled = false;
// The hit world_light works out is closer than its cell is across (SHORT_HITS); short_lit: it was lit as one (no light
// from the screen or its cell), short_albedo its albedo, for the emissives' and the sky's light its caller samples.
bool short_hit = false;
bool short_lit = false;
vec3 short_albedo = vec3(0.0);

// A free slot for a new cell, a freed one first; -1 when every slot holds one. Only the cache pass frees them.
int cache_alloc() {
	uint top = atomicAdd(cache_keys.k[CACHE_TOP], 0xffffffffu);
	if (int(top) > 0) {
		return int(cache_keys.k[CACHE_STACK + top - 1u]);
	}
	atomicAdd(cache_keys.k[CACHE_TOP], 1u);
	if (cache_keys.k[CACHE_FRESH] >= CACHE_N) {
		return -1;
	}
	uint fresh = atomicAdd(cache_keys.k[CACHE_FRESH], 1u);
	return fresh < CACHE_N ? int(fresh) : -1;
}

// Frees slot's cell (the cache pass): its entry empties, the slot goes on the stack.
void cache_free(uint slot) {
	uint key = cache_keys.k[slot];
	cache_keys.k[slot] = 0u;
	atomicCompSwap(cache_keys.k[cache_keys.k[CACHE_ENTRY + slot]], (cache_print(key) << 17u) | slot, 0u);
	cache_keys.k[CACHE_STACK + atomicAdd(cache_keys.k[CACHE_TOP], 1u)] = slot;
}

// The slot of the cell holding x (facing n), claiming one when asked; -1 when there's none (another cell holds its
// entry, every slot is used).
int cache_slot(vec3 x, vec3 n, bool claim, out bool claimed) {
	claimed = false;
	uint level = cache_level(x);
	uint e, key;
	cache_hash(ivec3(floor(x / (0.25 * float(1u << level)))), cache_facing(n), level, e, key);
	uint was = cache_keys.k[e];
	uint print = cache_print(key);
	if (was >> 17u == print) {
		return int(was & (CACHE_N - 1u));
	}
	if (!claim || was != 0u || atomicCompSwap(cache_keys.k[e], 0u, CACHE_BUSY) != 0u) {
		return -1;
	}
	int slot = cache_alloc();
	if (slot < 0) {
		atomicExchange(cache_keys.k[e], 0u);
		return -1;
	}
	cache_keys.k[slot] = key;
	cache_keys.k[CACHE_ENTRY + uint(slot)] = e;
	atomicExchange(cache_keys.k[e], (print << 17u) | uint(slot));
	claimed = true;
	return slot;
}

// The light arriving at x (facing n), the light leaving it, or the bounce alone (what), blended from the eight refined cells
// around it as a texture is filtered: one cell's own value shows as a square patch where a reflection looks at it.
// Black when none is refined yet.
bool marks_cells = false; // the cells read are a mirror's: marked, their sources' w this frame
const int CACHE_ARRIVING = 0;
const int CACHE_LEAVING = 1;
const int CACHE_BOUNCE = 2; // the light arriving but straight from the emissives and the sky (PT's cells keep it apart)
vec3 smooth_cache(vec3 x, vec3 n, int what) {
	float dist = length(x - f.view_to_world[3].xyz);
	uint level = uint(clamp(floor(log2(max(dist, 1.0) / 8.0)) + 1.0, 0.0, 5.0));
	vec3 c = x / (0.25 * float(1u << level)) - 0.5;
	ivec3 base = ivec3(floor(c));
	vec3 t = c - vec3(base);
	uint facing = cache_facing(n);
	vec4 sum = vec4(0.0);
	for (int i = 0; i < 8; i++) {
		ivec3 o = ivec3(i & 1, (i >> 1) & 1, i >> 2);
		uint e, key;
		cache_hash(base + o, facing, level, e, key);
		uint was = cache_keys.k[e];
		uint slot = was & (CACHE_N - 1u);
		if (was >> 17u == cache_print(key) && cells.c[slot].normal.w > 0.5) {
			if (reading_for_pixels) {
				cells.c[slot].pos.w = uintBitsToFloat(f.cache.x);
			}
			if (marks_cells) {
				cells.c[slot].sources.w = uintBitsToFloat(f.cache.x);
			}
			vec3 w3 = mix(1.0 - t, t, vec3(o));
			float w = w3.x * w3.y * w3.z;
			vec3 c = what == CACHE_LEAVING ? cells.c[slot].outgoing.rgb : cells.c[slot].incoming.rgb + (what == CACHE_ARRIVING ? cells.c[slot].sources.rgb : vec3(0.0));
			sum += vec4(c * w, w);
		}
	}
	return sum.w > 1e-4 ? sum.rgb / sum.w * f.sun_color.w : vec3(0.0);
}

#ifdef SKY_OCTMAP_ARRAY
layout(set = 0, binding = 11) uniform sampler2DArray sky_tex;
#else
layout(set = 0, binding = 11) uniform sampler2D sky_tex;
#endif

// Godot's octahedral mapping of a direction into its sky radiance map (oct_inc.glsl).
vec2 sky_oct_wrap(vec2 v) {
	return (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

vec2 sky_oct(vec3 n) {
	n /= abs(n.x) + abs(n.y) + abs(n.z);
	n.xy = n.z >= 0.0 ? n.xy : sky_oct_wrap(n.xy);
	return (n.xy * 0.5 + 0.5) * f.sky.z + f.sky.y;
}

)"
					R"(
// The light from the background a ray sees when it leaves the scene going along d: the sky (blurred, as many rays
// average it), or the background colour.
vec3 background_light(vec3 d) {
	if (f.sky.w <= 0.0) {
		return f.sky_flat.rgb;
	}
	vec3 s = vec3(dot(f.sky_x.xyz, d), dot(f.sky_y.xyz, d), dot(f.sky_z.xyz, d));
#ifdef SKY_OCTMAP_ARRAY
	return textureLod(sky_tex, vec3(sky_oct(s), f.sky.x), 0.0).rgb * f.sky.w;
#else
	return textureLod(sky_tex, sky_oct(s), f.sky.x).rgb * f.sky.w;
#endif
}

)"
					R"(
// What planets leave of the sun's light on its way to x.
vec3 sun_left(vec3 x) {
	vec3 left = vec3(1.0);
	for (int i = 0; i < f.sun_planets.x; i++) {
		left *= sun_past_planet(f.planets[i], x - f.view_to_world[3].xyz, f.sun_direction.xyz, f.light_size[4].x);
	}
	return left;
}

// The light a planet's fog sends to x from along d, where a ray leaves the scene; p_through: what it lets through.
vec3 fog_over(vec3 x, vec3 d, out float p_through) {
	p_through = 1.0;
	if (f.sun_planets.y == 0) {
		return vec3(0.0);
	}
	return fog_to_sky(max(fog_altitude(x), 0.0), dot(d, f.fog.up.xyz), dot(d, f.fog.to_sun.xyz), p_through);
}

// background_light as x sees it, through a planet's fog.
vec3 background_from(vec3 x, vec3 d) {
	float through;
	vec3 fog = fog_over(x, d, through);
	return background_light(d) * through + fog;
}

// Of the light a sphere light of radius p_size p_dist away (a sun: 1 away, as big as the sine of its angular radius)
// would give a surface facing it, the share it gives one it stands at cosine p_nl to: as Godot's shading does
// (sphere_light_NdotL).
float sized_nl(float p_nl, float p_size, float p_dist) {
	float s = min(p_size / max(p_dist, 1e-4), 1.0);
	float s2 = s * s;
	if (p_nl * p_nl >= s2) {
		return max(p_nl, 0.0);
	}
	float t = p_nl / s;
	if (s2 < 0.01) {
		return s * (t * acos(-t) + sqrt(1.0 - t * t) * (2.0 + t * t) / 3.0) / 3.14159265;
	}
	float sin_theta = sqrt(1.0 - p_nl * p_nl);
	float x = sqrt(1.0 / s2 - 1.0);
	float y = clamp(-x * p_nl / sin_theta, -1.0, 1.0);
	float q = sin_theta * sqrt(1.0 - y * y);
	return max(p_nl * acos(y) - x * q + atan(q, x) / s2, 0.0) / 3.14159265;
}

// The light a surface patch receives straight from the sun and the omni lights (shadowed by the shapes), and the
// ambient light: what it shows times its albedo, before any bounce light. As Godot draws it, so what a ray reads off
// the screen and what it works out off it agree.
vec3 direct_light(vec3 x, vec3 n) {
	vec3 light = f.ambient.rgb;
	int k = -1; // the sun, then the omni lights, then the spot lights
	while (true) {
		// The next light that gives x some, on to it at once: the threads trace their shadow rays together (one blocked
		// call, whatever the light: each is another copy of the tree walk).
		vec3 given = vec3(0.0);
		vec3 l;
		float reach;
		for (; k < f.counts.z + f.counts.w && given == vec3(0.0); k++) {
			if (k < 0) {
				l = f.sun_direction.xyz;
				float lit = sized_nl(dot(n, l), f.light_size[4].x, 1.0);
				if (lit > 0.0 && f.sun_direction.w > 0.5) {
					given = f.sun_color.rgb * lit * sun_left(x);
					reach = scene_exit(x, l);
				}
				continue;
			}
			// Falling off as Godot's do.
			bool spot = k >= f.counts.z;
			int i = spot ? k - f.counts.z : k;
			vec4 at = spot ? f.spot_position[i] : f.omni_position[i];
			vec4 color = spot ? f.spot_color[i] : f.omni_color[i];
			vec3 to = at.xyz - x;
			float dist = length(to);
			l = to / max(dist, 1e-4);
			float nl = sized_nl(dot(n, l), f.light_size[(spot ? 2 : 0) + (i >> 2)][i & 3], dist);
			float nd = dist * at.w;
			if (nl <= 0.0 || nd >= 1.0) {
				continue;
			}
			nd *= nd;
			nd *= nd;
			nd = 1.0 - nd;
			float falloff = nd * nd * pow(max(dist, 1e-4), -color.w);
			if (spot) {
				// Inside a cone, its edge softened as Godot's are.
				float cos_cone = f.spot_direction[i].w;
				float scos = max(dot(-l, f.spot_direction[i].xyz), cos_cone);
				float rim = max(1e-4, (1.0 - scos) / (1.0 - cos_cone));
				falloff *= 1.0 - pow(rim, f.spot_cone[i].x);
			}
			given = color.rgb * max(nl * falloff, 0.0);
			reach = dist - LIGHT_GAP;
		}
		if (given == vec3(0.0)) {
			return light;
		}
		if (arrives(x, n, l, reach)) {
			light += given;
		}
	}
}

// Whether the sun, an omni or a spot light shines on point x facing n, shadows aside: Godot's shading of it then
// depends on the view (screen_edge_on).
bool godot_lit(vec3 x, vec3 n) {
	if (f.sun_direction.w > 0.5 && sized_nl(dot(n, f.sun_direction.xyz), f.light_size[4].x, 1.0) > 0.0) {
		return true;
	}
	for (int i = 0; i < f.counts.z; i++) {
		vec3 to = f.omni_position[i].xyz - x;
		float dist = length(to);
		if (dist * f.omni_position[i].w < 1.0 && sized_nl(dot(n, to / max(dist, 1e-4)), f.light_size[i >> 2][i & 3], dist) > 0.0) {
			return true;
		}
	}
	for (int i = 0; i < f.counts.w; i++) {
		vec3 to = f.spot_position[i].xyz - x;
		float dist = length(to);
		vec3 l = to / max(dist, 1e-4);
		if (dist * f.spot_position[i].w < 1.0 && dot(-l, f.spot_direction[i].xyz) > f.spot_direction[i].w && sized_nl(dot(n, l), f.light_size[2 + (i >> 2)][i & 3], dist) > 0.0) {
			return true;
		}
	}
	return false;
}

// The light leaving a shape's surface toward the ray: last frame's image where that point was on it; otherwise what it
// emits, plus its radiance cache cell (bounce light included) once that has been refined, or else the direct light on
// its albedo. A pixel's ray (from_pixels) claims the cell for the cache and keeps it alive. A sharp one (a reflection,
// which shows the point itself) takes the cells around it blended, as a cell is a quarter meter or more across, too
// coarse to show as it is; a mirror's (mirror_hit) lights the point directly and takes only their bounce light (a
// glossy surface's rays land somewhere new each frame, and lit directly they'd flicker between light and shadow).
// Whether the shape in record slot p_hit is one of the emissives lit as lights: the GI leaves their glow out, as the
// resolve adds their light exactly. Every other emissive glows wherever a ray finds it.
bool lit_emissive(int p_hit) {
	for (int i = 0; i < f.shadow_lights.w; i++) {
		if (int(f.emit_center[i].w) == p_hit) {
			return true;
		}
	}
	return false;
}

// Whether the shape in record slot p_hit is one of the emissives (the path-traced reference samples them directly).
bool sampled_emissive(int p_hit) {
	for (int i = 0; i < int(f.reflect.z); i++) {
		if (int(f.emit_center[i].w) == p_hit) {
			return true;
		}
	}
	return false;
}

// Whether world point x on shape hit is where its glow is: its glowing surface's box, when it has one; on a mesh traced
// where it stands, whether the triangle hit glows (p_triangle).
bool in_glow(int hit, vec3 x, bool p_triangle) {
	if (prims.p[hit].glow_lo.w > 1.5) {
		return p_triangle;
	}
	if (prims.p[hit].glow_lo.w < 0.5) {
		return true;
	}
	vec3 l = vec3(dot(prims.p[hit].r0.xyz, x) + prims.p[hit].r0.w, dot(prims.p[hit].r1.xyz, x) + prims.p[hit].r1.w, dot(prims.p[hit].r2.xyz, x) + prims.p[hit].r2.w);
	return all(greaterThanEqual(l, prims.p[hit].glow_lo.xyz)) && all(lessThanEqual(l, prims.p[hit].glow_hi.xyz));
}

// The glow (luminance) of a cell at x (normal n) on a glowing face of an emissive not lit as a light, as world_light
// gives a hit there; else 0.
float cell_glow(vec3 x, vec3 n) {
	int e = emissive_at(x);
	if (e < f.shadow_lights.w) {
		return 0.0;
	}
	int hit = int(f.emit_center[e].w);
	vec3 axis = f.emit_x[e].xyz;
	vec3 u = f.emit_y[e].xyz;
	vec3 v = f.emit_z[e].xyz;
	vec3 lens = f.emit_box[e].xyz;
	for (int a = 0; a < 3; a++, next_axis(axis, u, v, lens)) {
		vec3 c;
		vec3 fn;
		if (emissive_face(e, a, x + n * 0.05, axis, u, v, lens, c, fn) && dot(fn, n) > 0.9 && abs(dot(x - c, fn)) < 0.05 && in_glow(hit, x, true)) {
			return dot(prims.p[hit].emission.rgb * f.sun_color.w, vec3(0.2126, 0.7152, 0.0722));
		}
	}
	return 0.0;
}

#ifndef SCREEN_HELPERS
vec2 screen_prev(vec2 sp, vec3 v, out float r_depth) {
	return prev_pixel(v, r_depth);
}

bool screen_not_diffuse(vec2 sp) {
	return false;
}

bool screen_edge_on(vec2 sp) {
	return false;
}

bool screen_faces(vec2 sp, vec3 n) {
	return true;
}

bool prev_lit(vec2 pp, float pd, vec3 x, bool p_on_emissive) {
	return true;
}
#endif

vec3 world_light(vec3 x, vec3 n, int hit, sampler2D depth_tex, sampler2D color_tex, bool from_pixels, bool with_glow, bool sharp) {
	reading_for_pixels = from_pixels;
	// The hit triangle's own color, if it has one (read before any shadow ray traces again).
	vec3 triangle = traced_albedo;
	bool triangle_glows = triangle.x < 0.0;
	triangle.x = abs(triangle.x);
	// Without with_glow the emissives lit as lights go without their glow here (it would count them twice); every
	// other one glows as it is hit. Only where on the shape its glow is: a pot's light strip, not the pot.
	bool glowing_here = prims.p[hit].emission.rgb != vec3(0.0) && in_glow(hit, x, triangle_glows);
	bool glows = with_glow || !(glow_sampled ? sampled_emissive(hit) : lit_emissive(hit));
	hit_glow = glows && glowing_here;
	vec3 albedo = triangle.x > 0.5 ? triangle - 1.0 : prims.p[hit].albedo.rgb;
	// A shape's cell here (not a traced mesh's): a pixel's ray claims it or keeps it alive wherever it takes the light
	// from, so the bright list knows the sources on screen too.
	int slot = -1;
	bool claimed = false;
	if (f.cache.z != 0u && prims.p[hit].glow_hi.w < 0.5) {
		slot = cache_slot(x, n, from_pixels, claimed);
		if (slot >= 0 && claimed) {
			cells.c[slot].pos = vec4(x, uintBitsToFloat(f.cache.x));
			cells.c[slot].normal = vec4(n, 0.0);
			// w: its level + 1 (a surface's cell) and the glow the bounce rays see there, for the bright list.
			cells.c[slot].albedo = vec4(albedo, float(cache_level(x) + 1u));
			cells.c[slot].incoming = vec4(0.0);
			cells.c[slot].outgoing = vec4(0.0, 0.0, 0.0, glowing_here && !lit_emissive(hit) ? dot(prims.p[hit].emission.rgb, vec3(0.2126, 0.7152, 0.0722)) : 0.0);
			cells.c[slot].cover = vec4(1.0, 0.0, 0.0, 0.0);
			cells.c[slot].sources = vec4(0.0);
		} else if (slot >= 0 && from_pixels) {
#ifdef CELLS_FOLLOW_HITS
			// Its light is worked out where the pixels' rays land on it, not at one point of it: a shadow's edge across
			// the cell would light or darken the cell for all of them.
			cells.c[slot].pos = vec4(x, uintBitsToFloat(f.cache.x));
#else
			cells.c[slot].pos.w = uintBitsToFloat(f.cache.x);
#endif
		}
	}
	vec3 v = (f.world_to_view * vec4(x, 1.0)).xyz;
	// A traced mesh's hit doesn't take the screen's light either: what's there may be its other side. Nor a side facing
	// away from the camera: the screen shows the other side there (a wall's lit inside, for its outside).
	if (!stale_image && prims.p[hit].glow_hi.w < 0.5 && v.z < -f.clip.x && dot(mat3(f.world_to_view) * n, v) < 0.0) {
		vec2 sp = pixel_from_view(v, f.proj_info);
		if (on_screen(sp)) {
			float sd = texelFetch(depth_tex, ivec2(sp), 0).r;
			float surface = sd > 0.0 ? linear_depth(sd, f.clip.x, f.clip.y) : 1e9;
			// The pixel must show this surface, not an emissive close in front of it (a lamp just below the ceiling, at
			// a distance where the depth can't tell them apart): its whole glow would be taken for this surface's light.
			bool other_glow = !glowing_here && sd > 0.0 && emissive_at((f.view_to_world * vec4(view_from_pixel(floor(sp), sd, f.proj_info, f.clip.x, f.clip.y), 1.0)).xyz) >= 0;
			// Nor, for a bounce, one seen edge on where Godot's lights shine (a reflection keeps it: the cells are too
			// coarse to show).
			bool view_dependent = !sharp && screen_edge_on(sp) && godot_lit(x, n);
			if (!other_glow && abs(surface + v.z) < 0.1 + 0.02 * surface && !screen_not_diffuse(sp) && !view_dependent && screen_faces(sp, n)) {
				float pd;
				vec2 pp = screen_prev(sp, v, pd);
				if (on_screen(pp) && prev_lit(pp, pd, x, glowing_here)) {
					vec3 seen = texelFetch(color_tex, ivec2(pp), 0).rgb;
#ifdef SCREEN_CHECKED
					if (!screen_is(sp, sd, pp, x, v, n)) {
						// Another surface, now or on last frame's image.
					} else
#endif
					if (screen_unfogged(pp, pd, seen)) {
#ifdef SCREEN_CHECKED
						seen = without_film(seen, sp, pp, v, n);
#endif
						seen *= f.exposed.x;
						return glows || !glowing_here ? seen : max(seen - prims.p[hit].emission.rgb * f.sun_color.w, vec3(0.0));
					}
				}
			}
		}
	}
#ifdef PROBE_SOURCES
	// Off screen, a reflection probe's capture may have seen the point itself (textures and all).
	if (sharp && mirror_like) {
		vec3 seen;
		if (probe_source(x, n, hit, seen)) {
			return seen;
		}
	}
#endif
	vec3 glow = glows && glowing_here ? prims.p[hit].emission.rgb * f.sun_color.w : vec3(0.0);
	// Lit at the point itself below, with this bounce light (one direct_light call: see there).
	vec3 bounce = vec3(0.0);
#ifdef PROBE_SOURCES
	marks_cells = mirror_hit;
#endif
	if (stale_cells) {
		// Nothing but its glow and direct light.
	} else if (prims.p[hit].glow_hi.w > 0.5 && f.cache.z != 0u) {
		// A traced skinned mesh moves through the cache's cells: one at its surface is fresh (no bounce light yet)
		// where it has just moved to, and inside it once it moves on, a dark patch crossing it as it walks. Its bounce
		// light comes from cells out in the open in front of it (more than a cell's blend away), holding the light
		// arriving there (claimed white): true whatever passes by.
		vec3 xc = x + n * 0.4;
		bool claimed;
		int slot = cache_slot(xc, n, from_pixels, claimed);
		if (slot >= 0) {
			if (claimed) {
				cells.c[slot].pos = vec4(xc, uintBitsToFloat(f.cache.x));
				cells.c[slot].normal = vec4(n, 0.0);
				cells.c[slot].albedo = vec4(1.0, 1.0, 1.0, 0.0);
				cells.c[slot].incoming = vec4(0.0);
				cells.c[slot].sources = vec4(0.0);
			} else if (from_pixels) {
				cells.c[slot].pos.w = uintBitsToFloat(f.cache.x);
			}
		}
#ifdef PROBE_SOURCES
		bool lit_here = sharp && mirror_hit;
#else
		bool lit_here = sharp;
#endif
		// Elsewhere the cells' light leaving (white: the light arriving there, direct light included).
		vec3 arriving = smooth_cache(xc, n, lit_here ? CACHE_ARRIVING : CACHE_LEAVING);
		if (lit_here) {
			bounce = arriving;
		} else if (arriving != vec3(0.0)) {
			return glow + albedo * arriving;
		}
	} else {
#ifdef SHORT_HITS
	// Closer than its cell is across (a capsule's underside, from the floor it stands on), the cell's light, from
	// wherever on it the cell was made, can be light that doesn't reach here (a lit floor's, the open sky's): lit from
	// here instead, but for the bounce.
	short_lit = short_hit && f.cache.z != 0u;
	short_albedo = albedo;
	int arriving = short_lit ? CACHE_BOUNCE : CACHE_ARRIVING;
#else
	const bool short_lit = false;
	const int arriving = CACHE_ARRIVING;
#endif
	bool refined = slot >= 0 && !claimed && cells.c[slot].normal.w > 0.5 && !short_lit;
	if (refined && !sharp) {
		return glow + cells.c[slot].outgoing.rgb * f.sun_color.w;
	}
#ifdef PROBE_SOURCES
	if (refined && !mirror_hit) {
		return glow + smooth_cache(x, n, CACHE_LEAVING);
	}
#endif
	// A mirror's, or no refined cell here yet (just claimed, or not refined): the neighbors' bounce light, or a shaded
	// point would be black until its cell catches up.
	bounce = f.cache.z != 0u ? smooth_cache(x, n, arriving) : vec3(0.0);
	}
	return glow + albedo * (direct_light(x, n) + bounce);
}

)"
					R"(
// How far along l from x a ray enters emissive i's box grown by p_grow; 0 from inside it. A box flat along one axis (a
// panel) takes that axis from the other two.
float emissive_entry(vec3 x, vec3 l, int i, float p_grow) {
	vec3 c = f.emit_center[i].xyz;
	vec3 ax = f.emit_x[i].xyz;
	vec3 ay = f.emit_y[i].xyz;
	vec3 az = f.emit_z[i].xyz;
	vec3 lens = f.emit_box[i].xyz;
	vec3 ux = lens.x > 1e-5 ? ax / lens.x : normalize(cross(ay, az));
	vec3 uy = lens.y > 1e-5 ? ay / lens.y : normalize(cross(az, ax));
	vec3 uz = lens.z > 1e-5 ? az / lens.z : normalize(cross(ax, ay));
	vec3 h = lens + p_grow;
	vec3 o = vec3(dot(x - c, ux), dot(x - c, uy), dot(x - c, uz));
	vec3 d = vec3(dot(l, ux), dot(l, uy), dot(l, uz));
	d = mix(d, vec3(1e-6), lessThan(abs(d), vec3(1e-6)));
	vec3 t1 = (-h - o) / d;
	vec3 t2 = (h - o) / d;
	vec3 lo = min(t1, t2);
	return max(max(lo.x, max(lo.y, lo.z)), 0.0);
}

// The solid angle rectangle q + s * eu + t * ev (s in [0, lu], t in [0, lv], eu and ev unit, at right angles) covers
// from x; with r_point set to a point on it picked uniformly over that solid angle from xi (Urena et al. 2013).
float rect_sample(vec3 x, vec3 q, vec3 eu, float lu, vec3 ev, float lv, vec2 xi, out vec3 r_point) {
	vec3 ez = cross(eu, ev);
	vec3 dir = q - x;
	float z0 = dot(dir, ez);
	if (z0 > 0.0) {
		ez = -ez;
		z0 = -z0;
	}
	float x0 = dot(dir, eu);
	float y0 = dot(dir, ev);
	float x1 = x0 + lu;
	float y1 = y0 + lv;
	vec4 diff = vec4(x0, y1, x1, y0) - vec4(x1, y0, x0, y1);
	vec4 nz = vec4(y0, x1, y1, x0) * diff;
	nz = nz / sqrt(z0 * z0 * diff * diff + nz * nz);
	float g0 = acos(clamp(-nz.x * nz.y, -1.0, 1.0));
	float g1 = acos(clamp(-nz.y * nz.z, -1.0, 1.0));
	float g2 = acos(clamp(-nz.z * nz.w, -1.0, 1.0));
	float g3 = acos(clamp(-nz.w * nz.x, -1.0, 1.0));
	float k = 6.28318531 - g2 - g3;
	float s = g0 + g1 - k;
	float au = xi.x * s + k;
	float fu = (cos(au) * nz.x - nz.z) / sin(au);
	float cu = clamp(sign(fu) / sqrt(fu * fu + nz.x * nz.x), -1.0, 1.0);
	float xu = clamp(-(cu * z0) / max(sqrt(1.0 - cu * cu), 1e-7), x0, x1);
	float d = sqrt(xu * xu + z0 * z0);
	float h0 = y0 / sqrt(d * d + y0 * y0);
	float h1 = y1 / sqrt(d * d + y1 * y1);
	float hv = h0 + xi.y * (h1 - h0);
	float yv = hv * hv < 1.0 - 1e-6 ? hv * d / sqrt(1.0 - hv * hv) : y1;
	r_point = x + xu * eu + yv * ev + z0 * ez;
	return s;
}

// A point on the faces of emissive i's box that look toward x: a face picked by the solid angle it covers from x, a point
// on it uniform over that solid angle (a texel beside a thin side face gets that face as often as it lights it, and no
// one sample far brighter than the rest). Returns the light it would give x if nothing is in the way, as the GI buffer
// holds light (irradiance / pi), over the chance of picking it, and where a shadow ray must go to check that (r_dist 0:
// no point that lights x).
vec3 emissive_point(vec3 x, vec3 n, vec2 xi, int i, out vec3 r_dir, out float r_dist) {
	r_dir = vec3(0.0, 1.0, 0.0);
	r_dist = 0.0;
	vec3 axis = f.emit_x[i].xyz;
	vec3 u = f.emit_y[i].xyz;
	vec3 v = f.emit_z[i].xyz;
	vec3 lens = f.emit_box[i].xyz;
	vec3 fc;
	vec3 fn;
	bvec3 seen;
	for (int a = 0; a < 3; a++, next_axis(axis, u, v, lens)) {
		seen[a] = emissive_face(i, a, x, axis, u, v, lens, fc, fn);
	}
	// Each face's solid angle from x: exact up close, area over distance squared far off (where they agree, and the
	// exact one runs out of float precision).
	vec3 f_w = vec3(0.0);
	bool alone = int(seen.x) + int(seen.y) + int(seen.z) == 1; // one face: no need to weigh it
	for (int a = 0; a < 3; a++, next_axis(axis, u, v, lens)) {
		if (!seen[a]) {
			continue;
		}
		if (alone) {
			f_w[a] = 1.0;
			continue;
		}
		emissive_face(i, a, x, axis, u, v, lens, fc, fn);
		vec3 to = fc - x;
		float d2 = dot(to, to);
		if (d2 > 256.0 * (lens.y * lens.y + lens.z * lens.z)) {
			f_w[a] = 4.0 * lens.y * lens.z * dot(x - fc, fn) / (d2 * sqrt(d2));
		} else {
			vec3 unused;
			f_w[a] = max(rect_sample(x, fc - u - v, u / lens.y, 2.0 * lens.y, v / lens.z, 2.0 * lens.z, vec2(0.5), unused), 0.0);
		}
	}
	float w_total = f_w.x + f_w.y + f_w.z;
	if (w_total <= 0.0) {
		return vec3(0.0);
	}
	// The face whose share of the solid angle holds xi.x, and xi.x spread over it again.
	int a = 0;
	float r = xi.x * w_total;
	while (a < 2 && (f_w[a] <= 0.0 || r >= f_w[a])) {
		r -= f_w[a];
		a++;
		next_axis(axis, u, v, lens);
	}
	if (f_w[a] <= 0.0) {
		return vec3(0.0);
	}
	float p_face = f_w[a] / w_total;
	xi.x = clamp(r / max(f_w[a], 1e-12), 0.0, 1.0);
	emissive_face(i, a, x, axis, u, v, lens, fc, fn);
	float lu = lens.y;
	float lv = lens.z;
	vec3 to_face = fc - x;
	bool exact = dot(to_face, to_face) <= 256.0 * (lu * lu + lv * lv);
	vec3 point;
	// Light over the pdf of picking this point's direction (per solid angle), apart from the cosine at x.
	float weight;
	if (exact) {
		weight = rect_sample(x, fc - u - v, u / lu, 2.0 * lu, v / lv, 2.0 * lv, xi, point);
	} else {
		point = fc + u * (2.0 * xi.x - 1.0) + v * (2.0 * xi.y - 1.0);
	}
	vec3 to = point - x;
	float d2 = max(dot(to, to), 1e-8);
	float dist = sqrt(d2);
	vec3 l = to / dist;
	float cos_x = n == vec3(0.0) ? 1.0 : dot(n, l); // n zero: a point on no surface (a probe)
	float cos_e = dot(fn, -l);
	if (cos_x <= 0.0 || cos_e <= 0.0) {
		return vec3(0.0);
	}
	if (!exact) {
		weight = 4.0 * lu * lv * cos_e / d2;
	}
	r_dir = l;
	r_dist = dist;
	return f.emit_color[i].rgb * cos_x * weight / p_face / 3.14159265;
}

// One emissive from first on (picked by its share among those), one point on it (emissive_point), over the chance of
// picking both.
vec3 emissive_candidate(vec3 x, vec3 n, vec2 xi, float pick, int first, int count, out int r_index, out vec3 r_dir, out float r_dist) {
	r_index = 0;
	r_dir = vec3(0.0, 1.0, 0.0);
	r_dist = 0.0;
	// The emissive whose share of the running totals holds pick (a binary search), and its share.
	float skipped = first > 0 ? f.emit_cdf[(first - 1) >> 2][(first - 1) & 3] : 0.0;
	pick = skipped + pick * (1.0 - skipped);
	int lo = first;
	int hi = count - 1;
	while (lo < hi) {
		int mid = (lo + hi) >> 1;
		if (pick < f.emit_cdf[mid >> 2][mid & 3]) {
			hi = mid;
		} else {
			lo = mid + 1;
		}
	}
	int i = lo;
	float share = (f.emit_cdf[i >> 2][i & 3] - (i > 0 ? f.emit_cdf[(i - 1) >> 2][(i - 1) & 3] : 0.0)) / max(1.0 - skipped, 1e-6);
	if (share <= 0.0) {
		return vec3(0.0);
	}
	r_index = i;
	return emissive_point(x, n, xi, i, r_dir, r_dist) / share;
}

// How far the shadow ray from x along l to the point on emissive p_index goes (0 or less: up against it). It stops where it
// enters the emissive's box (a little grown): collision is often coarser than what is drawn, and a lamp mounted on a wall or
// ceiling sits partly inside it. That collision would hide part of the lamp from its own sample points, a different part
// each frame (a flicker); a real occluder lies outside the box.
float emissive_reach(vec3 x, vec3 l, float dist, int p_index) {
	return min(dist - 0.05, emissive_entry(x, l, p_index, 0.05) - LIGHT_GAP);
}

// Whether something lies between x and the point on emissive p_index.
bool emissive_blocked(vec3 x, vec3 n, vec3 l, float dist, int p_index) {
	float reach = emissive_reach(x, l, dist, p_index);
	return reach > 0.0 && !arrives(x, n, l, reach);
}

// One bright sample mustn't light its surroundings for many frames.
vec3 emissive_clamped(vec3 e) {
	float lum = dot(e, vec3(0.2126, 0.7152, 0.0722));
	return e * min(1.0, 8.0 / max(lum, 1e-4));
}

// One candidate, one shadow ray: the light it gives x.
vec3 sample_emissive(vec3 x, vec3 n, vec2 xi, float pick, int count) {
	int i;
	vec3 l;
	float dist;
	vec3 e = emissive_candidate(x, n, xi, pick, 0, count, i, l, dist);
	if (dist <= 0.0 || emissive_blocked(x, n, l, dist, i)) {
		return vec3(0.0);
	}
	return emissive_clamped(e);
}

)";

// The bright list: the cache's cells giving off more light than reaches them (lit directly, or glowing), each with its
// power (luminance times area) and the powers summed up to it, to pick one by power (PASS_CACHE lists, PASS_BRIGHT sums).
const char *BRIGHT = R"(
struct Bright {
	vec4 at; // a point of the cell's plane (in it), the cell's size
	vec4 facing; // the plane's normal, the cell's power
	vec4 sum; // x: the powers summed up to it (inclusive), y: its slot (bits)
};
const uint BRIGHT_MAX = 4096u;
layout(std430, set = 0, binding = 26) restrict buffer BrightCells {
	uint appended; // this frame's, until PASS_BRIGHT
	uint count;
	float total;
	float threshold; // a cell under this power is listed by chance (power / threshold), its power raised to it
	Bright e[];
}
bright;
)";

// Last frame's image as the rays read it: where a surface was on it, and which of its pixels to leave alone. Spliced in
// at @SCREEN@ (before @WORLD@, which takes these in place of its plain ones) by the passes that read it; they bind the
// normals at 1, the velocity at 21 and set SCREEN_VELOCITY.
const char *SCREEN = R"(
// Where the surface at pixel sp (view point v) was on last frame's image: by the motion vectors, so a moving body's
// light is read where it was; by the camera alone without them. r_depth: its depth then, by the camera.
#define SCREEN_HELPERS
// What last frame's image showed, from the resolve: how far off the surface was, negative an emissive's; 0: not to be read
// (unlit or glossy).
layout(set = 0, binding = 22) uniform sampler2D prev_shown;
vec2 screen_prev(vec2 sp, vec3 v, out float r_depth) {
	vec2 pp = prev_pixel(v, r_depth);
	if (SCREEN_VELOCITY) {
		pp = floor(sp) + 0.5 + texelFetch(velocity_tex, ivec2(sp), 0).xy * vec2(f.sizes.xy);
	}
	return pp;
}

// A pixel whose color isn't a diffuse bounce's light: a glossy one shows mostly what it reflects toward the camera (a
// highlight, a mirror's view); an unlit one (unshaded material) shows its own color whatever lights it. Emissive
// materials are what lights the scene.
bool screen_not_diffuse(vec2 sp) {
	float w = texelFetch(normal_tex, ivec2(sp), 0).w;
	return unlit_pixel(w) || decode_roughness(w) < 0.35;
}

// A pixel seen nearly edge on: where Godot's lights shine on it, their shading brightens toward grazing (a rough
// surface's diffuse, the specular's Fresnel), which a ray arriving from elsewhere doesn't see (see godot_lit).
bool screen_edge_on(vec2 sp) {
	vec3 to_eye = -normalize(view_from_linear(floor(sp), 1.0, f.proj_info));
	return dot(texelFetch(normal_tex, ivec2(sp), 0).xyz * 2.0 - 1.0, to_eye) < 0.5;
}

// Whether pixel sp faces about the way n does (world space). A hit on a face about a pixel thin on screen (a window's
// lintel from below) lands on its neighbor's pixel, as far away: the sunlit wall's light isn't the lintel's.
bool screen_faces(vec2 sp, vec3 n) {
	return dot(texelFetch(normal_tex, ivec2(sp), 0).xyz * 2.0 - 1.0, mat3(f.world_to_view) * n) > 0.5;
}

// Last frame's image showed no unlit or glossy pixel around pp, nor an emissive at it unless the hit is on one
// (p_on_emissive): one that moved away from where this frame's pixel is still shows there, and a highlight next to the
// pixel read is thousands of times a wall's light. A read for the surface beside an emissive lands on it a pixel off
// when the camera moves: its glow isn't that surface's light. Nor is the light of what hid the surface until now: at
// pp it was pd away (by the camera alone; x: its place).
bool prev_lit(vec2 pp, float pd, vec3 x, bool p_on_emissive) {
	ivec2 base = ivec2(floor(pp - 0.5));
	for (int k = 0; k < 4; k++) {
		ivec2 q = clamp(base + ivec2(k & 1, k >> 1), ivec2(0), f.sizes.xy - 1);
		if (texelFetch(prev_shown, q, 0).r == 0.0) {
			return false;
		}
	}
	float shown = texelFetch(prev_shown, clamp(ivec2(pp), ivec2(0), f.sizes.xy - 1), 0).r;
	if (shown < 0.0 && !p_on_emissive) {
		return false;
	}
	float off = abs(abs(shown) - pd) - 0.1 - 0.02 * pd;
	return off < 0.0 || off < mover_step(x);
}
)";

// The texels just uncovered, which PASS_PT_HOLD lists and PASS_PT_TRACE's second dispatch traces.
const char *FRESH = R"(
const uint FRESH_PER_GROUP = 4u; // the texels a group traces
layout(set = 0, binding = 24, std430) restrict buffer Fresh {
	uvec4 groups; // the dispatch's
	uvec4 counts; // x: listed (more than there's room for, at times), y: all there were
	uint texels[];
}
fresh;
)";

// The 16x16 pixel tiles whose shadows PASS_SHADOW traces in full (from the list's start) and at a ray per 2x2 pixels (from
// its end), as PASS_SHADOW_TILES sorts them.
const char *SHADOW_TILES = R"(
layout(set = 0, binding = 20, std430) restrict buffer Tiles {
	uvec4 full; // the dispatches': y: the tiles
	uvec4 sparse;
	uint list[]; // x, y: 16 bits each
}
tiles;
)";

// Rays to the bright list's cells, weighed against cosine-weighted ones (after @BRIGHT@ and an rng()).
const char *BRIGHT_SAMPLE = R"(
// A point on a cell of the bright list, picked by power, then evenly over the cell's plane within it: the direction
// from x and the cell's slot. False where the plane leaves the cell there, or the cell faces away.
bool bright_sample(vec3 x, out vec3 dir, out int slot) {
	float u = rng() * bright.total;
	uint lo = 0u;
	uint hi = bright.count - 1u;
	while (lo < hi) {
		uint mid = (lo + hi) / 2u;
		if (bright.e[mid].sum.x <= u) {
			lo = mid + 1u;
		} else {
			hi = mid;
		}
	}
	vec4 at = bright.e[lo].at;
	vec3 n = bright.e[lo].facing.xyz;
	slot = int(floatBitsToUint(bright.e[lo].sum.y));
	vec3 a = abs(n);
	int k = a.x > a.y && a.x > a.z ? 0 : (a.y > a.z ? 1 : 2);
	int i = (k + 1) % 3;
	int j = (k + 2) % 3;
	vec3 corner = floor(at.xyz / at.w) * at.w;
	vec3 y;
	y[i] = corner[i] + rng() * at.w;
	y[j] = corner[j] + rng() * at.w;
	y[k] = at[k] - (n[i] * (y[i] - at[i]) + n[j] * (y[j] - at[j])) / n[k];
	dir = normalize(y - x);
	return y[k] >= corner[k] && y[k] <= corner[k] + at.w && dot(n, dir) < 0.0;
}

// The bright-list rays' density toward dir, for a hit at h (facing hn) seen from x: that of picking the listed cell
// it's on (slot), then the point where dir meets the cell's plane, as a solid angle. 0 off the list.
float bright_density(vec3 x, vec3 dir, vec3 h, vec3 hn, out int slot) {
	bool claimed;
	slot = cache_slot(h, hn, false, claimed);
	uint listed = slot >= 0 ? uint(cells.c[slot].incoming.w + 0.5) : 0u;
	if (listed == 0u || listed > bright.count || floatBitsToUint(bright.e[listed - 1u].sum.y) != uint(slot)) {
		return 0.0;
	}
	vec4 at = bright.e[listed - 1u].at;
	vec4 facing = bright.e[listed - 1u].facing;
	float c = -dot(facing.xyz, dir);
	float t = c > 0.0 ? dot(x - at.xyz, facing.xyz) / c : -1.0;
	vec3 corner = floor(at.xyz / at.w) * at.w;
	vec3 y = x + dir * t;
	if (t <= 0.0 || any(lessThan(y, corner - 1e-3)) || any(greaterThan(y, corner + at.w + 1e-3))) {
		return 0.0;
	}
	float axis = max(max(abs(facing.x), abs(facing.y)), abs(facing.z));
	return facing.w / bright.total * axis / (at.w * at.w) * t * t / c;
}

// A ray's weight against a cosine-weighted one's: the cosine and bright-list rays' densities toward its hit h combined
// (the balance heuristic). 0 for a bright-list ray (bright_slot >= 0) that hit something else than its cell. Worked out
// where the hit is added, not carried through the tracing (registers).
float ray_weight(vec3 x, vec3 dir, vec3 n, float bright_share, vec3 h, vec3 hn, int bright_slot) {
	float c = dot(dir, n);
	if (c <= 0.0) {
		return 0.0;
	}
	float density = (1.0 - bright_share) * c / 3.14159265;
	if (bright_share > 0.0) {
		int slot;
		float p = bright_density(x, dir, h, hn, slot);
		if (bright_slot >= 0 && (slot != bright_slot || p <= 0.0)) {
			return 0.0;
		}
		density += bright_share * p;
	}
	return c / 3.14159265 / density;
}
)";

const char *SHADERS[23] = {
	// PASS_ATROUS: one pass of an edge-aware a-trous filter (3x3 taps, spaced by the pass's step) over neighbors on the
	// same surface (the same plane, facing the same way), within a reach set by how far what lights the texel is: a
	// fraction of its rays' harmonic mean hit distance, as an irradiance cache sizes a record's reach. Light from far away
	// changes slowly along a surface and is shared widely; a near wall's or a contact's isn't. A pair shares only within
	// the shorter of their reaches, so a contact's shade doesn't spread onto the open floor around it. No stop at a
	// step in brightness: against the path-traced reference it kept noise and held no edge the geometry tests miss.
	// PT's pixels too (their guide from PASS_CAP). One without light yet (a surface just uncovered) is filled by the
	// first pass, even with the filter off, from its neighbors and the pixels traced this frame around it; the others
	// filter it as theirs. A neighbor's light is taken as it would be facing this texel's way, so bumps aren't averaged out.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 step; // x: the tap spacing
	ivec4 tile; // PT's tiles: their size, and the pixel of each traced this frame
}
pc;
layout(set = 0, binding = 0) uniform sampler2D light_in;
layout(set = 0, binding = 2) uniform sampler2D guide_tex; // depth (0: no surface), view-space normal (octahedral), reach
layout(rgba32f, set = 0, binding = 4) uniform restrict writeonly image2D light_out;
layout(r16f, set = 0, binding = 5) uniform restrict image2D fill_reach; // a pixel filled by the first pass: its reach (-1: none)
layout(set = 0, binding = 6) uniform sampler2D slope_in; // the light's direction (slope_axes)
layout(rgba16f, set = 0, binding = 7) uniform restrict writeonly image2D slope_out;

// A pixel without light yet, filled from its neighbors and the pixels traced this frame around it (in tiles wider than
// 2, beyond the neighbors) on its surface; with their reach, for the later passes.
void fill(ivec2 px, vec3 pos, vec3 n, float tolerance, vec4 c) {
	ivec2 base = px - (px - pc.tile.zw + pc.tile.xy) % pc.tile.xy;
	vec2 fr = vec2(px - base) / vec2(pc.tile.xy);
	vec4 sum = vec4(0.0);
	vec4 slopes = vec4(0.0);
	mat2x3 axes = slope_axes(n);
	float weights = 0.0;
	float reaches = 0.0;
	for (int k = 0; k < 13; k++) {
		ivec2 q;
		float w;
		if (k < 9) {
			ivec2 o = ivec2(k % 3 - 1, k / 3 - 1);
			q = px + o;
			w = k == 4 ? 0.0 : (o.x == 0 || o.y == 0 ? 0.125 : 0.0625);
		} else {
			ivec2 o = ivec2((k - 9) & 1, (k - 9) >> 1);
			q = base + o * pc.tile.xy;
			w = all(lessThanEqual(abs(q - px), ivec2(1))) ? 0.0 : 0.0625 * (o.x == 1 ? fr.x : 1.0 - fr.x) * (o.y == 1 ? fr.y : 1.0 - fr.y);
		}
		if (w <= 0.0 || any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, f.sizes.zw))) {
			continue;
		}
		vec4 gq = texelFetch(guide_tex, q, 0);
		if (gq.x <= 0.0 || gq.w < 0.0) {
			continue;
		}
		vec3 d = view_from_linear(vec2(frame_pixel(q, f.sizes.zw)), gq.x, f.proj_info) - pos;
		vec3 nq = oct_decode(gq.yz);
		w *= exp(-abs(dot(n, d)) / tolerance) * pow32(max(dot(n, nq), 0.0));
		if (w <= 1e-4) {
			continue;
		}
		// Taps beyond the neighbors: nothing standing between them on screen, checked halfway.
		if (k >= 9) {
			ivec2 m = (px + q) / 2;
			float zm = texelFetch(guide_tex, m, 0).x;
			if (zm > 0.0 && dot(n, view_from_linear(vec2(frame_pixel(m, f.sizes.zw)), zm, f.proj_info) - pos) > 4.0 * tolerance) {
				continue;
			}
		}
		vec4 sq = texelFetch(slope_in, q, 0);
		sum += turned_light(texelFetch(light_in, q, 0), sq, -nq * axes) * w;
		slopes += sq * w;
		weights += w;
		reaches += gq.w * w;
	}
	imageStore(fill_reach, px, vec4(weights > 0.0 ? reaches / weights : -1.0));
	imageStore(light_out, px, weights > 0.0 ? sum / weights : c);
	imageStore(slope_out, px, weights > 0.0 ? slopes / weights : vec4(0.0));
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.zw))) {
		return;
	}
	vec4 c = texelFetch(light_in, px, 0);
	vec4 g = texelFetch(guide_tex, px, 0);
	float z = g.x;
	// A PT pixel without light yet (reach < 0) is filled by the first pass, then filtered as the others are, with the
	// reach of what filled it.
	bool first = pc.step.x == 1;
	float reach = g.w < 0.0 && !first ? imageLoad(fill_reach, px).r : g.w;
	bool none = reach < 0.0;
	reach = abs(reach);
	float texel = abs(f.proj_info.x) * z * float(f.sizes.x / f.sizes.z);
	// This pass's taps are all beyond the reach.
	if (z <= 0.0 || (!none && float(pc.step.x) * texel > 2.5 * reach)) {
		imageStore(light_out, px, c);
		imageStore(slope_out, px, texelFetch(slope_in, px, 0));
		return;
	}
	vec3 pos = view_from_linear(vec2(frame_pixel(px, f.sizes.zw)), z, f.proj_info);
	vec3 n = oct_decode(g.yz);
	float plane_tolerance = 0.02 + 0.01 * z;
	if (none && first) {
		fill(px, pos, n, plane_tolerance, c);
		return;
	}
	vec4 sum = none ? vec4(0.0) : c * 0.25;
	float weights = none ? 0.0 : 0.25;
	vec4 own = texelFetch(slope_in, px, 0);
	vec4 slopes = own * weights;
	mat2x3 axes = slope_axes(n);
	for (int k = 0; k < 9; k++) {
		ivec2 o = ivec2(k % 3 - 1, k / 3 - 1);
		ivec2 q = px + o * pc.step.x;
		if (k == 4 || any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, f.sizes.zw))) {
			continue;
		}
		vec4 gq = texelFetch(guide_tex, q, 0);
		float rq = gq.w < 0.0 && !first ? imageLoad(fill_reach, q).r : gq.w;
		if (gq.x <= 0.0 || rq < 0.0) {
			continue;
		}
		vec3 d = view_from_linear(vec2(frame_pixel(q, f.sizes.zw)), gq.x, f.proj_info) - pos;
		float r = min(reach, rq);
		float w = (o.x == 0 || o.y == 0 ? 0.125 : 0.0625) * exp(-abs(dot(n, d)) / plane_tolerance - (none ? 0.0 : dot(d, d) / (2.0 * r * r)));
		vec3 nq = oct_decode(gq.yz);
		w *= pow32(max(dot(n, nq), 0.0));
		if (w <= 1e-4) {
			continue;
		}
		// The same plane isn't the same surface when something stands between them on screen (the floor on both sides of
		// a wall): checked halfway.
		if (pc.step.x >= 2) {
			ivec2 m = px + o * (pc.step.x / 2);
			float zm = texelFetch(guide_tex, m, 0).x;
			if (zm > 0.0 && dot(n, view_from_linear(vec2(frame_pixel(m, f.sizes.zw)), zm, f.proj_info) - pos) > 4.0 * plane_tolerance) {
				continue;
			}
		}
		vec4 sq = texelFetch(slope_in, q, 0);
		sum += turned_light(texelFetch(light_in, q, 0), sq, -nq * axes) * w;
		slopes += sq * w;
		weights += w;
	}
	imageStore(light_out, px, weights > 0.0 ? sum / weights : c);
	imageStore(slope_out, px, weights > 0.0 ? slopes / weights : own);
}
)",
	// PASS_REFLECT: one reflection ray per texel at half size, the view mirrored about a normal drawn from the surface's
	// roughness (GGX), so a mirror's rays stay together and a rough surface's spread. Marched against the depth buffer,
	// then (traced mode) the collision shapes; stores the light found and whether anything was. Surfaces rougher than
	// the cutoff take the bounce light instead (PASS_RESOLVE); rays that find nothing leave it to Godot's (probes, sky).
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 size; // xy: the reflection texture's, zw: the first texel this dispatch covers
}
pc;
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2D color_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D dst;
layout(rgba16f, set = 0, binding = 16) uniform restrict writeonly image2D ray_out; // xy: where to (oct_encode), z: how far (0: no ray), w: the roughness it left
layout(r16f, set = 0, binding = 15) uniform restrict writeonly image2D reach_out; // how far the ray went (0: none, or unknown; 60000: out of the scene)
layout(set = 0, binding = 12) uniform sampler2DArray probe_atlas;
// The surfaces the rays leave from: the opaque ones (depth_tex, normal_tex) or the front layer's.
layout(set = 0, binding = 13) uniform sampler2D surface_depth_tex;
layout(set = 0, binding = 14) uniform sampler2D surface_normal_tex;

layout(set = 0, binding = 40) uniform sampler2D prev_guide; // PASS_REFLECT_TEMPORAL's guide_out, last frame's
layout(set = 0, binding = 41) uniform sampler2D prev_reflection; // the GI's reflection buffer, last frame's

layout(set = 0, binding = 42) uniform sampler2DArray mesh_textures; // the traced meshes' albedo textures

#define MESH_LOOKS
#define SCREEN_CHECKED
bool screen_is(vec2 sp, float sd, vec2 pp, vec3 x, vec3 v, vec3 n);
vec3 without_film(vec3 seen, vec2 sp, vec2 pp, vec3 v, vec3 n);

#define PROBE_SOURCES
bool probe_source(vec3 x, vec3 n, int hit, out vec3 seen);
// Whether this texel's ray may take its colour from a probe's capture, and isn't searched along the screen: always on
// mirror-like surfaces, never past a roughness of 0.25 (a blurred reflection shows neither the texture nor the search's
// errors), picked at random in between so the change is a blend rather than an edge.
bool mirror_like = false;
// Whether this texel's off-screen hits are lit at the point (a mirror's), or take the radiance cache's light (glossy).
bool mirror_hit = false;

@WORLD@

// The trace's hit on a mesh as it is drawn: its texture's color where it was hit, seen p_width wide (traced_albedo), and its
// smooth normal (n: the triangle's).
void mesh_looks(int hit, vec3 dir, float p_width, inout vec3 n) {
	Primitive q = prims.p[hit];
	int at = floatBitsToInt(q.shape.w);
	if (int(q.shape.x + 0.5) != 5 || at < 0) {
		return;
	}
	at += traced_triangle * 2; // PXTGI3D's triangle_looks
	uvec4 looks = floatBitsToUint(geo.v[at]);
	uvec2 more = floatBitsToUint(geo.v[at + 1].xy);
	int tri = floatBitsToInt(q.shape.z) + traced_triangle * 3;
	vec3 e1 = geo.v[tri + 1].xyz - geo.v[tri].xyz;
	vec3 e2 = geo.v[tri + 2].xyz - geo.v[tri].xyz;
	vec3 face = cross(e1, e2);
	float area = length(face);
	if (area <= 0.0) {
		return;
	}
	vec3 share = vec3(1.0 - traced_at.x - traced_at.y, traced_at);
	// Its corners' normals, along its first side, across it and out of it.
	vec2 lean = vec2(0.0);
	for (int k = 0; k < 3; k++) {
		lean += (vec2((uvec2(looks.w, more.x) >> (10 * k)) & 1023u) / 511.0 - 1.0) * share[k];
	}
	vec3 out_of = face / area * ((looks.w >> 30) != 0u ? -1.0 : 1.0);
	vec3 along = normalize(e1);
	vec3 smooth_n = along * lean.x + cross(out_of, along) * lean.y + out_of * sqrt(max(1.0 - dot(lean, lean), 0.0));
	smooth_n = normalize(smooth_n.x * q.r0.xyz + smooth_n.y * q.r1.xyz + smooth_n.z * q.r2.xyz);
	smooth_n = dot(smooth_n, n) < 0.0 ? -smooth_n : smooth_n;
	n = dot(smooth_n, dir) < 0.0 ? smooth_n : n;
	uint layer = more.y >> 24;
	if (layer == 255u) {
		return;
	}
	vec2 uv0 = unpackHalf2x16(looks.x);
	vec2 uv1 = unpackHalf2x16(looks.y) - uv0;
	vec2 uv2 = unpackHalf2x16(looks.z) - uv0;
	float texels = abs(uv1.x * uv2.y - uv1.y * uv2.x) * float(textureSize(mesh_textures, 0).x * textureSize(mesh_textures, 0).y);
	float level = 0.5 * log2(max(texels / area, 1e-8)) + log2(p_width * length(q.r0.xyz));
	vec4 color = textureLod(mesh_textures, vec3(uv0 + uv1 * traced_at.x + uv2 * traced_at.y, float(layer)), level);
	vec3 tint = unpackUnorm4x8(more.y).rgb;
	vec3 albedo = mix(abs(traced_albedo) - 1.0, color.rgb * tint * tint, color.a) + 1.0;
	traced_albedo = traced_albedo.x < 0.0 ? vec3(-albedo.x, albedo.yz) : albedo;
}

// Whether pixel sp (depth sd) shows the surface at x (view point v, world normal n), and last frame's image showed it too
// at pp and all around: next to an outline it held what stood there then.
bool screen_is(vec2 sp, float sd, vec2 pp, vec3 x, vec3 v, vec3 n) {
	vec3 nv = mat3(f.world_to_view) * n;
	float slack = 0.03 - 0.005 * v.z;
	if (dot(texelFetch(normal_tex, ivec2(sp), 0).xyz * 2.0 - 1.0, nv) < 0.5 || abs(dot(view_from_pixel(floor(sp), sd, f.proj_info, f.clip.x, f.clip.y) - v, nv)) > slack) {
		return false;
	}
	vec3 was = (f.world_to_prev_view * vec4(x, 1.0)).xyz;
	vec3 was_n = mat3(f.world_to_prev_view) * n;
	ivec2 size = textureSize(prev_guide, 0);
	ivec2 base = ivec2(floor(texel_at(pp - 0.5, size)));
	for (int k = 0; k < 4; k++) {
		ivec2 q = clamp(base + ivec2(k & 1, k >> 1), ivec2(0), size - 1);
		float depth = texelFetch(prev_guide, q, 0).x;
		if (depth <= 0.0 || abs(dot(view_from_linear(vec2(frame_pixel(q, size)), depth, f.prev_proj_info) - was, was_n)) > slack) {
			return false;
		}
	}
	return true;
}

// A pixel's color without the film of light the surface reflects toward the camera: a mirror shows it from elsewhere.
vec3 without_film(vec3 seen, vec2 sp, vec2 pp, vec3 v, vec3 n) {
	vec3 nv = mat3(f.world_to_view) * n;
	float rough = decode_roughness(texelFetch(normal_tex, ivec2(sp), 0).w);
	if (rough < 0.35) {
		return seen;
	}
	vec4 film = texelFetch(prev_reflection, ivec2(pp * vec2(textureSize(prev_reflection, 0)) / vec2(f.sizes.xy)), 0);
	float share = film.a > 0.0 ? 1.0 : film.a + 1.0001;
	vec3 r = normalize(mix(reflect(normalize(v), nv), nv, rough * rough));
	film.rgb = film.rgb * (film.a > 1.0 ? film.a : share) + background_light(mat3(f.view_to_world) * r) * (1.0 - share);
	// Karis' fit of what a plain (4%) surface reflects of the light around it.
	vec4 q = rough * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
	float a = min(q.x * q.x, exp2(-9.28 * max(dot(nv, -normalize(v)), 0.0))) * q.x + q.y;
	return max(seen - film.rgb * (0.04 * (-1.04 * a + q.z) + 1.04 * a + q.w), 0.2 * seen);
}

// The light a reflection probe's capture shows at world point x (facing n) on shape hit: from the first probe whose
// box holds x, when the shape doesn't move (the capture may be older than the frame), x faces the capture point and
// no static body's shape stands between them (the capture holds only the nearest thing in each direction). What moves
// doesn't count: the capture may not have it where it is now (or at all, left out by the probe's cull mask), and a
// character walking between a wall and the probe would shade its outline onto the wall.
bool probe_source(vec3 x, vec3 n, int hit, out vec3 seen) {
	seen = vec3(0.0);
	if (prims.p[hit].emission.w < 0.5) {
		return false;
	}
	for (int i = 0; i < f.srcs.x; i++) {
		vec3 l = vec3(dot(f.src_x[i].xyz, x) + f.src_x[i].w, dot(f.src_y[i].xyz, x) + f.src_y[i].w, dot(f.src_z[i].xyz, x) + f.src_z[i].w);
		if (any(greaterThan(abs(l), f.src_box[i].xyz))) {
			continue;
		}
		vec3 to = f.src_capture[i].xyz - x;
		float dist = length(to);
		if (dist < 0.05 || dot(n, to) <= 0.0) {
			continue;
		}
		trace_static_only = true;
		bool hidden = !arrives(x, n, to / dist, dist - LIGHT_GAP);
		trace_static_only = false;
		if (hidden) {
			continue;
		}
		// Godot's octahedral map of the capture, in the probe's own axes, inside the atlas border.
		vec3 d = l - f.src_offset[i].xyz;
		d /= abs(d.x) + abs(d.y) + abs(d.z);
		vec2 uv = d.z >= 0.0 ? d.xy : sky_oct_wrap(d.xy);
		uv = (uv * 0.5 + 0.5) * f.src_border.y + f.src_border.x;
		seen = textureLod(probe_atlas, vec3(uv, floor(f.src_box[i].w * 0.5)), 0.0).rgb * f.src_offset[i].w;
		return true;
	}
	return false;
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy) + pc.size.zw;
	if (any(greaterThanEqual(px, pc.size.xy))) {
		return;
	}
	ivec2 fp = frame_pixel(px, pc.size.xy);
	float depth = texelFetch(surface_depth_tex, fp, 0).r;
	vec4 nr = texelFetch(surface_normal_tex, fp, 0);
	float rough = decode_roughness(nr.w);
	// Where the texel's spot this frame is on a mirror, the ray is that pixel's.
	vec2 spot = mirror_spot(px);
	bool spotted = false;
	if (depth <= 0.0 || rough < MIRROR_ROUGH || rough > f.reflect.y) {
		float spot_depth = texelFetch(surface_depth_tex, ivec2(spot), 0).r;
		vec4 spot_nr = texelFetch(surface_normal_tex, ivec2(spot), 0);
		if (spot_depth > 0.0 && decode_roughness(spot_nr.w) < MIRROR_ROUGH) {
			spotted = true;
			fp = ivec2(spot);
			depth = spot_depth;
			nr = spot_nr;
			rough = decode_roughness(nr.w);
		}
	}
	if (depth <= 0.0 || int(f.reflect.x) == 0 || rough > f.reflect.y) {
		imageStore(dst, px, vec4(0.0));
		imageStore(reach_out, px, vec4(0.0));
		imageStore(ray_out, px, vec4(0.0));
		return;
	}
	vec3 n = normalize(nr.xyz * 2.0 - 1.0);
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	if (probe_overrides((f.view_to_world * vec4(p, 1.0)).xyz, 2)) {
		imageStore(dst, px, vec4(0.0));
		imageStore(reach_out, px, vec4(0.0));
		imageStore(ray_out, px, vec4(0.0));
		return;
	}
	if (rough < MIRROR_ROUGH) {
		n = mirror_normal(surface_depth_tex, surface_normal_tex, fp, depth, nr, spotted ? spot - vec2(fp) - 0.5 : vec2(0.0));
		p = spotted ? at_plane(p, n, spot) : p;
	}
	vec3 v = normalize(p);

	// One of the microfacets (GGX) the eye sees, low-discrepancy over frames. A near mirror's without the lobe's far tail,
	// whose few rays would show as specks.
	vec2 xi = vec2(fract(ign(vec2(px)) + f.misc.x * 0.7548776662), fract(ign(vec2(px) + vec2(47.0, 17.0)) + f.misc.x * 0.5698402910));
	xi.x *= rough < 0.06 ? 0.95 : 1.0;
	vec3 t = normalize(cross(n, abs(n.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(n, t);
	float alpha = max(rough * rough, 1e-4);
	vec3 eye = normalize(n * max(0.01 + dot(v, n), 0.0) - v);
	eye = normalize(vec3(alpha * dot(eye, t), alpha * dot(eye, b), dot(eye, n)));
	vec3 t1 = eye.z < 0.9999 ? normalize(cross(vec3(0.0, 0.0, 1.0), eye)) : vec3(1.0, 0.0, 0.0);
	vec2 h2 = sqrt(xi.x) * vec2(cos(6.2831853 * xi.y), sin(6.2831853 * xi.y));
	h2.y = mix(sqrt(1.0 - h2.x * h2.x), h2.y, 0.5 * (1.0 + eye.z));
	vec3 h = h2.x * t1 + h2.y * cross(eye, t1) + sqrt(max(0.0, 1.0 - dot(h2, h2))) * eye;
	h = normalize((t * h.x + b * h.y) * alpha + n * max(h.z, 1e-6));
	vec3 dir = reflect(v, h);
	if (rough < MIRROR_ROUGH || dot(dir, n) <= 0.0) {
		dir = reflect(v, n);
	}

	vec3 origin = p + n * (0.02 + 0.002 * -p.z);
	const int STEPS = 32;
	float reach = f.misc.y;
	float jitter = fract(ign(vec2(px) + vec2(13.0, 101.0)) + f.misc.x * 0.6180339887);
	mirror_like = fract(ign(vec2(px) + vec2(71.0, 29.0)) + f.misc.x * 0.3819660113) < 1.0 - smoothstep(0.15, 0.25, rough);
	mirror_hit = rough < 0.06;
	vec3 light = vec3(0.0);
	bool found = false;
	float went = 0.0;
	float last = 0.0;
	// A mirror's rays aren't searched along the screen: it takes what it shows for thicker than it is, and a mirror shows
	// that. The traced hit still takes its light from the screen.
	bool search = int(f.reflect.x) < 2 || !mirror_like;
	for (int s = 0; s < STEPS && search; s++) {
		float along = reach * pow((float(s) + jitter) / float(STEPS), 2.0);
		float in_front = last;
		last = along;
		float stride = reach * 2.0 * (float(s) + jitter + 1.0) / float(STEPS * STEPS);
		vec3 q = origin + dir * along;
		if (q.z > -f.clip.x) {
			break;
		}
		vec2 qp = pixel_from_view(q, f.proj_info);
		if (!on_screen(qp)) {
			break;
		}
		float sd = texelFetch(depth_tex, ivec2(qp), 0).r;
		if (sd <= 0.0) {
			continue;
		}
		float surface = linear_depth(sd, f.clip.x, f.clip.y);
		float behind = -q.z - surface;
		// Gone behind what the screen shows: see the diffuse trace.
		if (behind >= max(0.1 + 0.02 * surface, 1.5 * stride)) {
			break;
		}
		if (behind > 0.0) {
			vec2 hp = clamp(pixel_from_view(origin + dir * refine_hit(depth_tex, origin, dir, in_front, along), f.proj_info), vec2(0.0), vec2(f.sizes.xy) - 1.0);
			// Reached from behind: see the diffuse trace.
			if (dot(texelFetch(normal_tex, ivec2(hp), 0).xyz * 2.0 - 1.0, dir) > 0.0) {
				break;
			}
			float hd = texelFetch(depth_tex, ivec2(hp), 0).r;
			vec3 hv = view_from_pixel(floor(hp), hd > 0.0 ? hd : sd, f.proj_info, f.clip.x, f.clip.y);
			// Inside a traced mesh's bounds the screen shows only the side of it the camera sees (a character's back,
			// seen in a mirror in front of it): its triangles are traced instead.
			if (int(f.reflect.x) >= 2 && in_traced((f.view_to_world * vec4(hv, 1.0)).xyz)) {
				break;
			}
			float pd;
			vec2 pp = prev_pixel(hv, pd);
			if (on_screen(pp)) {
				light = texture(color_tex, pp / vec2(f.sizes.xy)).rgb;
				found = screen_unfogged(pp, pd, light);
				light *= f.exposed.x;
				went = length(hv - origin);
			}
			break;
		}
	}
	if (!found && int(f.reflect.x) >= 2 && f.counts.x > 0) {
		vec3 world_origin = (f.view_to_world * vec4(origin, 1.0)).xyz;
		vec3 world_dir = mat3(f.view_to_world) * dir;
		float far = scene_exit(world_origin, world_dir);
		vec3 wn;
		int hit = trace_world(world_origin, world_dir, far, wn);
		if (hit >= 0) {
			// How wide a texel's ray is there: its share of the view, turned by a bent mirror, and the lobe's.
			ivec2 beside = min(fp + f.sizes.xy / pc.size.xy, f.sizes.xy - 1);
			vec3 n1 = normalize(texelFetch(surface_normal_tex, ivec2(beside.x, fp.y), 0).xyz * 2.0 - 1.0);
			vec3 n2 = normalize(texelFetch(surface_normal_tex, ivec2(fp.x, beside.y), 0).xyz * 2.0 - 1.0);
			float turn = min(length(n1 - n), length(n2 - n));
			mesh_looks(hit, world_dir, (spotted ? 0.5 : 1.0) * (abs(2.0 * f.proj_info.y) * (far - p.z) + 2.0 * far * turn) + far * alpha, wn);
			light = world_light(world_origin + world_dir * far, wn, hit, depth_tex, color_tex, true, true, true);
			found = true;
		}
		went = hit >= 0 ? far : 60000.0;
	}
	vec4 result = found ? vec4(light, 1.0) : vec4(0.0);
	imageStore(dst, px, any(isnan(result)) || any(isinf(result)) ? vec4(0.0) : result);
	imageStore(reach_out, px, vec4(found || went >= 60000.0 ? went : 0.0));
	imageStore(ray_out, px, vec4(oct_encode(dir), found && went > 0.0 ? went : 60000.0, spotted ? -1.0 : rough));
}
)",
	// PASS_REFLECT_TEMPORAL: this frame's reflection rays, shared among the texels around, blended into what last frame's
	// texels that showed the same reflection accumulated: a few frames of it for a mirror, more the rougher the surface.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 size; // xy: the reflection texture, z: there is history, w: velocity_tex is valid
	ivec4 region; // xy: the first texel this dispatch covers
	ivec4 prev_region; // the texels last frame's covered (xy to zw): the history holds nothing else
}
pc;
layout(set = 0, binding = 0) uniform sampler2D trace_tex;
layout(set = 0, binding = 1) uniform sampler2D prev_accum;
layout(set = 0, binding = 2) uniform sampler2D prev_guide;
layout(set = 0, binding = 3) uniform sampler2D depth_tex;
layout(set = 0, binding = 4) uniform sampler2D normal_tex;
layout(rgba32f, set = 0, binding = 5) uniform restrict writeonly image2D accum; // a: the share of rays that hit, plus 2 for each quarter of a frame summed
layout(rgba16f, set = 0, binding = 6) uniform restrict writeonly image2D guide_out; // x: depth (0: no surface), yz: normal (oct_encode), w: 1 / how far the rays go (-1: too rough for any)
layout(set = 0, binding = 7) uniform sampler2D ray_tex;
layout(set = 0, binding = 14) uniform sampler2D velocity_tex;
// For PASS_MIRROR, xy: how far off (in pixels) last frame showed what the texel's spot reflects, z: how many looks at it
// may be kept (0: it wasn't shown).
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D way_out;

const int TAPS = 16;
const float TAPS_RADIUS = 8.0;

// The light of the rays of this texel and of TAPS around it, each ray weighted by how likely this texel was to send it
// over how likely all of them were: one near the mirror's way stays its own texel's, a rare one far off it, which any of
// them might have sent, is spread over all. r_near: 1 / how far they go, r_range: the least and most of that in the lobe,
// r_rays: how many rays that is (1 on an edge with nothing like it around).
vec4 shared_rays(ivec2 px, vec3 p, vec3 n, float rough, out float r_near, out vec2 r_range, out float r_rays) {
	vec3 v = normalize(p);
	// How far the lobe of a texel at the rim of the taps is turned from this one's, by the surface's bend and the view's.
	vec2 bend = vec2(1e-6);
	for (int k = 0; k < 4; k++) {
		ivec2 q = clamp(px + (ivec2(k & 1, k >> 1) * 2 - 1) * 3, ivec2(0), pc.size.xy - 1);
		vec4 nq = texelFetch(normal_tex, frame_pixel(q, pc.size.xy), 0);
		vec3 d = normalize(nq.xyz * 2.0 - 1.0) - n;
		bend += vec2(dot(d, d), 1.0) * exp(-abs(decode_roughness(nq.w) - rough) / 0.05) * step(dot(d, d), 0.6);
	}
	float bent = sqrt(bend.x / bend.y) * TAPS_RADIUS / 4.243;
	float turned = 0.5 * TAPS_RADIUS * length(f.proj_info.xy) / 1.414 * float(f.sizes.x / pc.size.x);

	vec4 light[TAPS + 1];
	vec3 ray[TAPS + 1]; // x: how well its surface fits, y: the squared slope of the facet that sends it here, z: 1 / its length
	float others = 0.0;
	float turn = 6.2831853 * fract(ign(vec2(px)) + f.misc.x * 0.6180339887);
	for (int k = 0; k <= TAPS; k++) {
		ray[k] = vec3(0.0);
		float angle = turn + 2.3999632 * float(k);
		ivec2 q = px + (k == 0 ? ivec2(0) : ivec2(round(TAPS_RADIUS * sqrt((float(k) - 0.5) / float(TAPS)) * vec2(cos(angle), sin(angle)))));
		if (any(lessThan(q, pc.region.xy)) || any(greaterThanEqual(q, pc.size.xy))) {
			continue;
		}
		vec4 went = texelFetch(ray_tex, q, 0);
		ivec2 fq = frame_pixel(q, pc.size.xy);
		float dq = texelFetch(depth_tex, fq, 0).r;
		if (went.z <= 0.0 || dq <= 0.0) {
			continue;
		}
		vec3 from = view_from_pixel(vec2(fq), dq, f.proj_info, f.clip.x, f.clip.y) - p;
		vec3 to = from + oct_decode(went.xy) * went.z;
		float len = max(length(to), 0.02);
		float up = max(dot(normalize(to / len - v), n), 0.05);
		float fits = exp(-abs(dot(from, n)) / (0.02 - 0.01 * p.z) - abs(max(went.w, 0.0) - rough) / 0.05);
		others += k == 0 ? 0.0 : fits;
		ray[k] = vec3(dot(to, n) > 0.0 ? fits : 0.0, 1.0 / (up * up) - 1.0, 1.0 / len);
		light[k] = texelFetch(trace_tex, q, 0);
	}
	float a2 = max(rough * rough, 1e-3);
	a2 *= a2;
	a2 += TEXEL_WIDTH2 * bent * bent / (TAPS_RADIUS * TAPS_RADIUS);
	vec4 sum = vec4(0.0);
	r_near = 0.0;
	r_range = vec2(1e9, 0.0);
	float weights = 1e-6;
	float squares = 1e-12;
	for (int k = 0; k <= TAPS; k++) {
		if (ray[k].x <= 0.0) {
			continue;
		}
		// GGX at that slope, and its mean over the lobes of a disc of texels (both times pi).
		float rim = bent + turned * (1.0 - p.z * ray[k].z);
		rim = max(rim * rim, 1e-8);
		float a = a2 + ray[k].y;
		float own = a2 / (a * a);
		// Two forms of one formula, each exact where the other loses its digits (and turns negative).
		float root = sqrt(max((a + rim) * (a + rim) - 4.0 * ray[k].y * rim, 1e-16));
		float mean = a > rim ? 2.0 * a2 / (root * (root + a - rim)) : 0.5 * (root + rim - a) / (root * rim);
		float w = ray[k].x * own / (own + others * mean);
		sum += light[k] * w;
		r_near += ray[k].z * w;
		if (own * a2 > 0.1) {
			r_range = vec2(min(r_range.x, ray[k].z), max(r_range.y, ray[k].z));
		}
		weights += w;
		squares += w * w;
	}
	r_rays = weights * weights / squares;
	r_near /= weights;
	r_range = vec2(min(r_range.x, r_near), max(r_range.y, r_near));
	return sum / weights;
}

// A lone ray that finds a lamp would flash: what to scale its light by, so that it is no brighter than most. alone: 1 for
// one ray, 0 for enough of them.
float no_flash(vec3 light, vec3 most, float alone) {
	const vec3 LUM = vec3(0.2126, 0.7152, 0.0722);
	return min((dot(most, LUM) + 1e-3) / max(dot(light, LUM) * alone, 1e-6), 1.0);
}

// What last frame's texel t showed, where, and its normal, in that frame's view. False: no reflection there.
bool held(ivec2 t, out vec3 x, out vec3 n, out float r_near) {
	if (any(lessThan(t, pc.prev_region.xy)) || any(greaterThanEqual(t, pc.prev_region.zw))) {
		return false;
	}
	vec4 g = texelFetch(prev_guide, t, 0);
	if (g.x <= 0.0 || g.w < 0.0) {
		return false;
	}
	x = view_from_linear(vec2(frame_pixel(t, pc.size.xy)), g.x, f.prev_proj_info);
	n = oct_decode(g.yz);
	r_near = g.w;
	return true;
}

// Where (in texels) last frame's surface showed the thing that p, facing n, reflects at this distance. at: where the
// surface was (still: it doesn't move), expected: how far away. r_to: the thing, in last frame's view, r_slope: how fast
// the mirrored ray turns, by texel.
// As the camera moves a reflection slides over its surface: to between where the surface was and where a flat mirror
// would have shown it, or past that, to the texel whose mirrored ray pointed at the same thing.
vec2 reflected_at(vec3 p, vec3 n, float far, vec2 at, bool still, float expected, out vec3 r_to, out float r_slope) {
	mat4 to_prev = f.world_to_prev_view * f.view_to_world;
	vec3 v = normalize(p);
	r_to = (to_prev * vec4(p + reflect(v, n) * far, 1.0)).xyz;
	r_slope = 0.0;
	vec3 image = (to_prev * vec4(p + v * far, 1.0)).xyz;
	vec2 way = texel_at(pixel_from_view(image, f.prev_proj_info) + f.shift.xy - 0.5, pc.size.xy) - at;
	float len = length(way);
	if (image.z >= -f.clip.x || len < 0.01 || !still) {
		return at;
	}
	vec3 x;
	vec3 nx;
	float near_x;
	vec3 xs = (to_prev * vec4(p, 1.0)).xyz;
	vec3 ns = mat3(to_prev) * n;
	for (int side = 1; side >= -1; side -= 2) {
		if (held(ivec2(round(at + way * (max(len, 3.0) / len * float(side)))), x, nx, near_x) && distance(nx, ns) < 0.002 && abs(dot(x - xs, ns)) < 0.002 * expected) {
			return at + way; // flat
		}
	}
	vec3 off = reflects_past(xs, ns, r_to);
	for (int side = 1; side >= -1; side -= 2) {
		ivec2 t = ivec2(round(at + way * (max(len, 2.0) / len * float(side))));
		if (held(t, x, nx, near_x) && distance(x, xs) < 0.1 * expected && dot(nx, ns) > 0.7) {
			vec3 change = reflects_past(x, nx, r_to) - off;
			float turns = max(dot(change, change), 1e-12);
			vec2 over = vec2(t) - at + f.shift.xy * vec2(pc.size.xy) / vec2(f.sizes.xy);
			r_slope = sqrt(turns) / length(over);
			return at + over * clamp(-dot(off, change) / turns, -1.5, 1.5);
		}
	}
	return at;
}

// On a bent mirror: where last frame showed the thing (to, in that frame's view) that p, at pixel px, reflects. By how the
// mirrored ray turns over the surface around, all of this frame, so that the normals' rounding only counts as far as the
// camera moved. False: not evenly bent.
bool bent_way(ivec2 px, vec3 p, vec3 n, vec3 to, mat4 to_prev, out vec2 r_at) {
	const int WIDE = 5;
	r_at = vec2(0.0);
	vec3 xs[4];
	vec3 off[4];
	vec3 sum = vec3(0.0);
	for (int k = 0; k < 4; k++) {
		ivec2 q = px + ((k & 2) == 0 ? ivec2(WIDE, 0) : ivec2(0, WIDE)) * (1 - 2 * (k & 1));
		if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, f.sizes.xy))) {
			return false;
		}
		vec3 nq = normalize(texelFetch(normal_tex, q, 0).xyz * 2.0 - 1.0);
		vec3 x = view_from_pixel(vec2(q), texelFetch(depth_tex, q, 0).r, f.proj_info, f.clip.x, f.clip.y);
		if (dot(nq, n) < 0.9 || abs(dot(x - p, n)) > 0.3 * distance(x, p)) {
			return false;
		}
		sum += nq;
		xs[k] = (to_prev * vec4(x, 1.0)).xyz;
		off[k] = reflects_past(xs[k], mat3(to_prev) * nq, to);
	}
	if (distance(0.25 * sum, n) > 0.02) {
		return false;
	}
	vec3 at = (to_prev * vec4(p, 1.0)).xyz;
	vec3 now = reflects_past(at, mat3(to_prev) * n, to);
	vec3 turn_x = off[0] - off[1];
	vec3 turn_y = off[2] - off[3];
	mat2 m = mat2(dot(turn_x, turn_x), dot(turn_x, turn_y), dot(turn_x, turn_y), dot(turn_y, turn_y));
	if (determinant(m) < 1e-4 * m[0][0] * m[1][1]) {
		return false;
	}
	vec2 over = -inverse(m) * vec2(dot(turn_x, now), dot(turn_y, now));
	if (dot(over, over) > 4.0) {
		return false;
	}
	at += (xs[0] - xs[1]) * over.x + (xs[2] - xs[3]) * over.y;
	r_at = pixel_from_view(at, f.prev_proj_info) + f.shift.xy;
	return true;
}

// way_out for the spot of texel px, whose ray went this far.
vec4 mirror_way(ivec2 px, float went) {
	if (pc.size.z == 0) {
		return vec4(0.0);
	}
	vec2 spot = mirror_spot(px);
	ivec2 fp = ivec2(spot);
	float depth = texelFetch(depth_tex, fp, 0).r;
	vec3 n = mirror_normal(depth_tex, normal_tex, fp, depth, texelFetch(normal_tex, fp, 0), spot - vec2(fp) - 0.5);
	vec3 p = at_plane(view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y), n, spot);
	float expected;
	vec2 still = prev_pixel(p, expected);
	vec2 pp = pc.size.w != 0 ? spot + texelFetch(velocity_tex, fp, 0).xy * vec2(f.sizes.xy) : still;
	vec3 to;
	float slope;
	vec2 at = reflected_at(p, n, went, texel_at(pp - 0.5, pc.size.xy), distance(still, pp) < 1.0, expected, to, slope);
	mat4 to_prev = f.world_to_prev_view * f.view_to_world;
	vec2 found;
	if (slope > 0.0 && bent_way(fp, p, n, to, to_prev, found)) {
		at = texel_at(found - 0.5, pc.size.xy);
	}
	vec3 x;
	vec3 nx;
	float near_x;
	vec3 ns = mat3(to_prev) * n;
	if (!held(ivec2(round(at)), x, nx, near_x) || dot(nx, ns) < 0.7 || abs(-x.z - expected) > 0.1 * expected) {
		return vec4(0.0);
	}
	vec2 way = (at - texel_at(spot - 0.5, pc.size.xy)) * vec2(f.sizes.xy / pc.size.xy);
	bool moves = mover_step((f.view_to_world * vec4(p + reflect(normalize(p), n) * went, 1.0)).xyz) > 0.0;
	return vec4(dot(way, way) < 1e-4 ? vec2(0.0) : way, moves ? 2.0 : 8.0, 0.0);
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy) + pc.region.xy;
	if (any(greaterThanEqual(px, pc.size.xy))) {
		return;
	}
	ivec2 fp = frame_pixel(px, pc.size.xy);
	float depth = texelFetch(depth_tex, fp, 0).r;
	vec4 went = texelFetch(ray_tex, px, 0);
	if (went.w < 0.0) {
		imageStore(way_out, px, mirror_way(px, went.z));
	}
	// Without a surface or a reflection only the guide, which every read of the light checks first.
	if (depth <= 0.0) {
		imageStore(guide_out, px, vec4(0.0));
		return;
	}
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	vec4 nr = texelFetch(normal_tex, fp, 0);
	float rough = clamp(decode_roughness(nr.w), 0.0, 1.0);
	vec3 n = normalize(nr.xyz * 2.0 - 1.0);
	if (rough > f.reflect.y) {
		imageStore(guide_out, px, vec4(-p.z, oct_encode(n), -1.0));
		return;
	}
	float near;
	vec2 range;
	float rays = 1.0;
	vec4 light;
	bool mirror = rough < MIRROR_ROUGH;
	if (mirror) {
		light = texelFetch(trace_tex, px, 0);
		near = 1.0 / max(went.z, 0.02);
		n = mirror_normal(depth_tex, normal_tex, fp, depth, nr, vec2(0.0));
	} else {
		light = shared_rays(px, p, n, rough, near, range, rays);
	}
	float frames = 0.0;
	if (pc.size.z != 0 && !mirror) {
		float expected;
		vec2 still = prev_pixel(p, expected);
		vec2 pp = pc.size.w != 0 ? vec2(fp) + 0.5 + texelFetch(velocity_tex, fp, 0).xy * vec2(f.sizes.xy) : still;
		vec2 surface = texel_at(pp - 0.5, pc.size.xy);
		vec2 at = surface;
		vec3 to;
		float slope;
		at = reflected_at(p, n, 1.0 / max(near, 1e-3), at, distance(still, pp) < 1.0, expected, to, slope);
		vec3 x;
		vec3 nx;
		float near_x;
		float width = reflected_width2(rough) + slope * slope;
		float alike = 0.1 + 0.4 * clamp(rough * 5.0, 0.0, 1.0);
		vec4 was_light = vec4(0.0);
		float was_near = 0.0;
		float taken = 0.0;
		// Few rays don't tell what a wide lobe holds: on an edge, whether one of them finds a lamp is chance.
		float alone = smoothstep(0.15, 0.25, rough) * (1.0 - smoothstep(1.0, 4.0, rays));
		if (alone > 0.0) {
			// It finds none of its own from one frame to the next: the closest there is counts.
			float closest = 1e9;
			for (int k = 0; k < 4; k++) {
				if (held(ivec2(floor(surface)) + ivec2(k & 1, k >> 1), x, nx, near_x) && abs(-x.z - expected) < 0.1 * expected) {
					vec3 off = reflects_past(x, nx, to);
					closest = min(closest, dot(off, off));
				}
			}
			width += closest < 1e8 ? closest * alone : 0.0;
		}
		for (int k = 0; k < 12; k++) {
			// Off the surface there: halfway back to where the surface was, then there, as far as the roughness allows.
			if ((k & 3) == 0 && taken > 0.1) {
				break;
			}
			vec2 from = mix(at, surface, 0.5 * float(k >> 2));
			vec2 ft = fract(from);
			ivec2 q = ivec2(floor(from)) + ivec2(k & 1, (k >> 1) & 1);
			if (!held(q, x, nx, near_x) || abs(-x.z - expected) > 0.1 * expected) {
				continue;
			}
			vec4 c = texelFetch(prev_accum, q, 0);
			float quarters = floor(c.a * 0.5);
			vec3 off = reflects_past(x, nx, to);
			// Its rays went less far than any of this texel's, or farther: they saw another thing, in front or gone since.
			float reach = 1.0 / max(distance(x, to), 0.02);
			vec2 seen = range * reach / max(near, 1e-3);
			float beyond = max(max(seen.x - near_x, near_x - seen.y), 0.0);
			float other = smoothstep(alike, alike + 0.35, beyond / (max(near_x, seen.y) + 0.02));
			float w = (1.0 - other * (1.0 - alone)) * ((k & 1) != 0 ? ft.x : 1.0 - ft.x) * ((k & 2) != 0 ? ft.y : 1.0 - ft.y) * exp(-0.5 * dot(off, off) / width);
			was_light += vec4(c.rgb, c.a - 2.0 * quarters) * w;
			was_near += near_x * w;
			frames += 0.25 * quarters * w;
			taken += w;
		}
		if (taken > 0.01 && !any(isnan(was_light))) {
			was_light /= taken;
			was_near /= taken;
			frames = min(frames / taken * min(2.0 * taken, 1.0), (1.5 / mix(0.45, 0.06, min(sqrt(rough * 2.5), 1.0)) - 1.5) * (1.0 + 3.0 * alone));
			was_light.rgb *= f.exposed.x;
			light.rgb *= no_flash(light.rgb, was_light.rgb * (1.0 + 0.6 * (frames + 1.0)), alone);
			light = mix(was_light, light, 1.0 / (frames + 1.0));
			near = mix(was_near, near, 1.0 / (frames + 1.0));
		} else {
			frames = 0.0;
			// No history, as where the camera shift finds a thin edge only now and then: by the surfaces around.
			if (alone > 0.0) {
				vec4 around = vec4(0.0);
				for (int k = 0; k < 25; k++) {
					ivec2 q = ivec2(round(surface)) + ivec2(k % 5, k / 5) - 2;
					if (held(q, x, nx, near_x) && abs(-x.z - expected) < 0.1 * expected) {
						around += vec4(texelFetch(prev_accum, q, 0).rgb, 1.0);
					}
				}
				if (around.a > 0.0) {
					light.rgb *= no_flash(light.rgb, around.rgb / around.a * f.exposed.x * 1.6, alone);
				}
			}
		}
	}
	light.a = clamp(light.a, 0.0, 1.0) + 2.0 * floor(4.0 * frames + 4.5);
	imageStore(accum, px, light);
	imageStore(guide_out, px, vec4(-p.z, oct_encode(n), near));
}
)",
	// PASS_CACHE: every cell in use takes one more ray, cosine-weighted about its normal: the light arriving from what
	// it hits (that point on last frame's image, or its own cell: so bounce light builds up over frames) joins the
	// cell's running mean, and the light leaving the cell is its albedo times that plus its direct light. With PT, the
	// emissives' light (a point sampled on one, with a shadow ray) and the sky's are kept apart from the bounce. A cell no
	// pixel's ray has used for a while is freed. Last frame's image is read as the GI rays read it: not where it shows
	// a glossy surface (a highlight there is thousands of times a wall's light, and a cell keeps it for many frames).
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2D color_tex;
layout(set = 0, binding = 21) uniform sampler2D velocity_tex;
layout(push_constant, std430) uniform Params {
	ivec4 screen; // x: velocity_tex is valid
}
pc;
#define SCREEN_VELOCITY (pc.screen.x != 0)
@SCREEN@
@WORLD@
@BRIGHT@

void main() {
	uint slot = gl_GlobalInvocationID.y * 512u + gl_GlobalInvocationID.x;
	if (slot > f.cache.y || (cache_keys.k[slot] & 1u) == 0u) {
		return;
	}
	Cell cell = cells.c[slot];
	if (f.cache.x - floatBitsToUint(cell.pos.w) > 600u) {
		cache_free(slot);
		return;
	}
	float exposure = f.sun_color.w;
	cell.incoming.rgb *= exposure;
	cell.sources.rgb *= exposure;
	cell.outgoing.w *= exposure;
	vec3 n = normalize(cell.normal.xyz);
	vec3 origin = cell.pos.xyz + n * RAY_OFF;
	// Inside an emissive (a lamp shown or moved where the cell was made): its rays would start in the lamp, and its samples
	// of the lamp all but touch it, each as bright as a sample may be.
	for (int i = 0; i < int(f.reflect.z); i++) {
		vec3 d = origin - f.emit_center[i].xyz;
		vec3 ax = f.emit_x[i].xyz;
		vec3 ay = f.emit_y[i].xyz;
		vec3 az = f.emit_z[i].xyz;
		if (abs(dot(d, ax)) < dot(ax, ax) && abs(dot(d, ay)) < dot(ay, ay) && abs(dot(d, az)) < dot(az, az)) {
			cache_free(slot);
			return;
		}
	}
	vec3 t = normalize(cross(n, abs(n.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(n, t);
	float jitter = float(hash_u(slot) & 0xffffu) / 65536.0;
	// A cell a mirror lately showed takes more: the mirror shows its noise as it is.
	uint rays = f.cache.x - floatBitsToUint(cell.sources.w) < 3u ? 4u : 1u;
	int emissives = int(f.reflect.z);
	// The frame the light sources change, what it hits holds the old light (last frame's image, the cells).
	stale_image = stale_cells = light_restart();
	// The cells sample the emissives as the pixels do (the ray leaves their glow out), and keep their light and the sky's
	// apart from the bounce.
	glow_sampled = true;
	vec3 arriving = vec3(0.0);
	vec3 sources_now = vec3(0.0);
	for (uint ray = 0u; ray < rays; ray++) {
		uint turn_at = f.cache.x * rays + ray;
		vec2 turn = sequence(turn_at, STEP_R2);
		float u = fract(jitter + turn.x);
		float phi = 6.2831853 * fract(float(hash_u(slot ^ 0x5bd1e995u) & 0xffffu) / 65536.0 + turn.y);
		vec3 dir = normalize(t * (sqrt(u) * cos(phi)) + b * (sqrt(u) * sin(phi)) + n * sqrt(max(0.0, 1.0 - u)));
		float far = f.ambient.w;
		vec3 wn;
		int hit = trace_world(origin, dir, far, wn);
		if (hit >= 0) {
			arriving += world_light(origin + dir * far, wn, hit, depth_tex, color_tex, false, false, false);
		} else {
			// Past the GI's reach the sky's only an any-hit test away: a shallow ray in a wide world (a door's light)
			// leaves the scene's box far out.
			if (sees_sky(origin, dir, f.ambient.w)) {
				sources_now += background_from(origin, dir);
			}
		}
		if (emissives > 0) {
			uint h = hash_u(slot ^ 0x27d4eb2du);
			vec2 xi = fract(vec2(float(h & 0xffffu), float(h >> 16u)) / 65536.0 + turn);
			float pick = fract(float(hash_u(slot ^ 0x165667b1u) & 0xffffu) / 65536.0 + sequence(turn_at, STEP_G));
			sources_now += sample_emissive(cell.pos.xyz, n, xi, pick, emissives);
		}
	}
	arriving /= float(rays);
	sources_now /= float(rays);
	// A cell averages its last cache_history samples. The frame the light sources change (a lamp switched off, an
	// emitter gone) it starts over, then averages only its last 4 for a while: the light bounced between cells settles
	// quickly. So does one near a body that moved lately, whose light changes as the body covers or uncovers it.
	bool near_mover = false;
	for (int i = 0; i < f.movers.x; i++) {
		near_mover = near_mover || (all(greaterThanEqual(cell.pos.xyz, f.mover_lo[i].xyz)) && all(lessThanEqual(cell.pos.xyz, f.mover_hi[i].xyz)));
	}
	float window = f.reflect.w < 60.0 || near_mover ? 4.0 : 1e9;
	float samples = min((light_restart() ? 0.0 : cell.normal.w) + 1.0, min(window, float(max(f.movers.y, 1))));
	vec3 incoming = mix(cell.incoming.rgb, arriving, 1.0 / samples);
	if (any(isnan(incoming)) || any(isinf(incoming))) {
		incoming = vec3(0.0);
	}
	vec3 sources = mix(cell.sources.rgb, sources_now, 1.0 / samples);
	if (any(isnan(sources)) || any(isinf(sources))) {
		sources = vec3(0.0);
	}
	cells.c[slot].sources = vec4(sources / exposure, cell.sources.w);
	cells.c[slot].normal.w = samples;
	vec3 leaving = cell.albedo.rgb * (direct_light(cell.pos.xyz, n) + sources + incoming);
	// Its glow, set when it was made, read again when the light sources change: a lamp switched on goes on the bright
	// list that frame, one switched off comes off it.
	if (light_restart()) {
		cell.outgoing.w = cell_glow(cell.pos.xyz, n);
	}
	cells.c[slot].outgoing = vec4(leaving, cell.outgoing.w) / exposure;
	// A source (lit directly, or glowing: more light leaving than arriving) goes on the bright list, by power: its
	// luminance times its area in the cell. incoming.w: its place there + 1.
	float listed = 0.0;
	// Not an emissive's glow: the pixels sample the emissives, so the bright list's rays would find it left out.
	float shine = dot(leaving, vec3(0.2126, 0.7152, 0.0722)) + (cell.outgoing.w > 0.0 && emissive_at(cell.pos.xyz) >= 0 ? 0.0 : cell.outgoing.w);
	if (cell.albedo.w > 0.5 && shine > 2.0 * dot(incoming + sources, vec3(0.2126, 0.7152, 0.0722))) {
		float size = 0.25 * float(1u << uint(cell.albedo.w - 0.5));
		// How much of the cell's square its surface covers (a lamp's thin edge, a corner's): a point of it as the bright
		// list's rays pick one, looked for from just in front. The rays aimed where it isn't find nothing; its power counts
		// only what is there, so they go there that much less.
		vec3 a = abs(n);
		int k = a.x > a.y && a.x > a.z ? 0 : (a.y > a.z ? 1 : 2);
		int ci = (k + 1) % 3;
		int cj = (k + 2) % 3;
		vec3 corner = floor(cell.pos.xyz / size) * size;
		uint ch = hash_u(slot ^ hash_u(f.cache.x ^ 0x2545f491u));
		vec3 y;
		y[ci] = corner[ci] + float(ch & 0xffffu) / 65536.0 * size;
		y[cj] = corner[cj] + float(ch >> 16u) / 65536.0 * size;
		y[k] = cell.pos[k] - (n[ci] * (y[ci] - cell.pos[ci]) + n[cj] * (y[cj] - cell.pos[cj])) / n[k];
		float there = 0.0;
		if (y[k] >= corner[k] && y[k] <= corner[k] + size) {
			float reach = 0.02 + 0.02 * size;
			float t = 2.0 * reach;
			vec3 tn;
			there = trace_world(y + n * reach, -n, t, tn) >= 0 && dot(tn, n) > 0.9 ? 1.0 : 0.0;
		}
		float tests = min(cell.cover.y + 1.0, 32.0);
		float cover = mix(cell.cover.x, there, 1.0 / tests);
		cells.c[slot].cover = vec4(cover, tests, 0.0, 0.0);
		float power = shine / exposure * size * size * cover / max(max(abs(n.x), abs(n.y)), abs(n.z));
		// Under the threshold, listed by chance, standing for those that weren't.
		float keep = bright.threshold > 0.0 ? min(1.0, power / bright.threshold) : 1.0;
		if (power > 0.0 && float(hash_u(slot ^ hash_u(f.cache.x)) >> 8) / 16777216.0 < keep) {
			uint i = atomicAdd(bright.appended, 1u);
			if (i < BRIGHT_MAX) {
				bright.e[i].at = vec4(cell.pos.xyz, size);
				bright.e[i].facing = vec4(n, power / keep);
				bright.e[i].sum = vec4(0.0, uintBitsToFloat(slot), 0.0, 0.0);
				listed = float(i + 1u);
			}
		}
	}
	cells.c[slot].incoming = vec4(incoming / exposure, listed);
}
)",
	// PASS_RESOLVE: up to Godot's GI buffer size, each pixel taking the accumulated texels around it that lie on the
	// same surface (close in depth, facing the same way). Written as Godot's ambient buffer: rgb the light the hits
	// saw, alpha the fraction that hit, which the surface shader mixes over its own ambient light, then multiplies by
	// the albedo. The reflection buffer takes the traced reflections and, on surfaces too rough for them, that same light
	// (a broad reflection sees about what a diffuse bounce does); what saw nothing is left to Godot's reflection (sky).
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 out_size;
	ivec4 mode; // x: 1 for the front layer (RB_SCOPE_FRONT_LAYER): its reflection only, into reflection_buffer; yz: the
	            // first pixel this dispatch covers; w: velocity_tex is valid
}
pc;
layout(set = 0, binding = 0) uniform sampler2D accum_tex;
layout(set = 0, binding = 1) uniform sampler2D guide_tex; // the trace's depth and view-space normal (PASS_CAP)
layout(set = 0, binding = 2) uniform sampler2D depth_tex;
layout(set = 0, binding = 3) uniform sampler2D normal_tex;
layout(set = 0, binding = 6) uniform sampler2D color_tex;
layout(rgba16f, set = 0, binding = 4) uniform restrict writeonly image2D ambient_buffer;
layout(rgba16f, set = 0, binding = 5) uniform restrict writeonly image2D reflection_buffer;
layout(set = 0, binding = 7) uniform sampler2D reflect_tex;
layout(set = 0, binding = 8) uniform sampler2D reflect_guide_tex; // PASS_REFLECT_TEMPORAL's guide_out
layout(set = 0, binding = 11) uniform sampler2D mirror_tex; // PASS_MIRROR's
layout(set = 0, binding = 15) uniform sampler2D mirror_looks;
layout(r16f, set = 0, binding = 10) uniform restrict writeonly image2D shown_out; // for next frame's rays: their prev_shown
// The stats view (PXTGI3D debug_view 3, f.counting.x): counters summed over the frame, read back after the resolve.
layout(std430, set = 0, binding = 16) restrict buffer Stats {
	uint s[];
}
stats;
layout(set = 0, binding = 12) uniform sampler2DArray probe_atlas;
layout(set = 0, binding = 14) uniform sampler2D slope_tex; // the light's direction (slope_axes)
layout(set = 0, binding = 13) uniform sampler2DArray shadow_mask; // the traced shadows (f.shadow_lights)
layout(set = 0, binding = 19) uniform sampler2D velocity_tex;
layout(rg32ui, set = 0, binding = 20) uniform restrict uimage2D thin_light; // kept between frames: thin strips' light (pack_thin)

// Traced + probes: the reflection a probe gives world point w along r at this roughness, as Godot's own probe
// reflection would (the smallest box holding w, box projected if the probe is, the capture's level for the roughness),
// and how much of it applies there (r_weight: 0 outside every box, fading to the edge over its blend distance).
vec3 probe_reflection(vec3 w, vec3 r, float rough, out float r_weight) {
	r_weight = 0.0;
	int best = -1;
	float best_volume = 1e30;
	vec3 l = vec3(0.0);
	for (int i = 0; i < f.srcs.x; i++) {
		vec3 li = vec3(dot(f.src_x[i].xyz, w) + f.src_x[i].w, dot(f.src_y[i].xyz, w) + f.src_y[i].w, dot(f.src_z[i].xyz, w) + f.src_z[i].w);
		vec3 e = f.src_box[i].xyz;
		float volume = e.x * e.y * e.z;
		if (all(lessThanEqual(abs(li), e)) && volume < best_volume) {
			best = i;
			best_volume = volume;
			l = li;
		}
	}
	if (best < 0) {
		return vec3(0.0);
	}
	vec3 e = f.src_box[best].xyz;
	r_weight = 1.0;
	float blend = f.src_capture[best].w;
	if (blend > 0.0) {
		vec3 axis = min(vec3(blend), e);
		vec3 b = clamp(1.0 - (abs(l) - e + axis) / axis, 0.0, 1.0);
		r_weight = pow(b.x * b.y * b.z, 2.0);
	}
	vec3 d = normalize(vec3(dot(f.src_x[best].xyz, r), dot(f.src_y[best].xyz, r), dot(f.src_z[best].xyz, r)));
	if (mod(f.src_box[best].w, 2.0) > 0.5) {
		vec3 to_max = (e - l) / d;
		vec3 to_min = (-e - l) / d;
		vec3 far_side = mix(to_min, to_max, greaterThan(d, vec3(0.0)));
		d = l + d * min(min(far_side.x, far_side.y), far_side.z) - f.src_offset[best].xyz;
	}
	d /= abs(d.x) + abs(d.y) + abs(d.z);
	vec2 uv = d.z >= 0.0 ? d.xy : (1.0 - abs(d.yx)) * vec2(d.x >= 0.0 ? 1.0 : -1.0, d.y >= 0.0 ? 1.0 : -1.0);
	uv = (uv * 0.5 + 0.5) * f.src_border.y + f.src_border.x;
	return textureLod(probe_atlas, vec3(uv, floor(f.src_box[best].w * 0.5)), sqrt(rough) * f.src_border.z).rgb * f.src_offset[best].w;
}

#define CACHE_KEYS 17
#define CACHE_CELLS 18
#define CACHE_ACCESS readonly
@CACHE@
// The light arriving at x on its surface (facing n), the emissives' and the sky's included, by the cells around it on about
// the same plane. False with none.
bool cells_light(vec3 x, vec3 n, out vec3 r_light) {
	uint level = cache_level(x);
	float size = 0.25 * float(1u << level);
	vec3 c = x / size - 0.5;
	ivec3 base = ivec3(floor(c));
	vec4 sum = vec4(0.0);
	for (int i = 0; i < 8; i++) {
		ivec3 o = ivec3(i & 1, (i >> 1) & 1, i >> 2);
		uint e, key;
		cache_hash(base + o, cache_facing(n), level, e, key);
		uint was = cache_keys.k[e];
		uint slot = was & (CACHE_N - 1u);
		if (was >> 17u != cache_print(key)) {
			continue;
		}
		vec4 facing = cells.c[slot].normal;
		if (facing.w < 0.5 || dot(facing.xyz, n) < 0.9) {
			continue;
		}
		vec3 w3 = mix(vec3(1.0) - (c - vec3(base)), c - vec3(base), vec3(o));
		float w = (w3.x * w3.y * w3.z + 1e-3) * min(facing.w / 32.0, 1.0) * exp(-abs(dot(cells.c[slot].pos.xyz - x, n)) / (0.25 * size));
		sum += vec4(cells.c[slot].incoming.rgb + cells.c[slot].sources.rgb, 1.0) * w;
	}
	r_light = sum.rgb / max(sum.w, 1e-9) * f.sun_color.w;
	return sum.w > 1e-6;
}

const float THIN_MOST = 5.0; // the most weight a thin strip's average has against a frame's texels (at most 0.75)

// What thin_light holds. x: the light (9 bits each and a shared exponent); y: the depth's logarithm (12 bits), the
// world-space normal (octahedral, 4 bits an axis), the share that hit (6), the average's weight (its root, 4), the frame
// (2). dither, 0 to 1, decides the rounding: always to the nearest, an average stops short of where it's going.
uvec2 pack_thin(vec4 light, float z, vec3 n, float weight, float dither) {
	int e = clamp(int(floor(log2(max(max(light.r, max(light.g, light.b)), 1e-5)))) + 1, -15, 16);
	uvec3 m = min(uvec3(max(light.rgb, vec3(0.0)) * exp2(9.0 - float(e)) + dither), uvec3(511u));
	uvec2 q = uvec2(round(clamp(oct_encode(n) * 0.5 + 0.5, 0.0, 1.0) * 15.0));
	uint depth = uint(clamp(log2(z) * 128.0 + 1024.5, 1.0, 4095.0));
	uint hit = min(uint(clamp(light.a, 0.0, 1.0) * 63.0 + dither), 63u);
	uint w = min(uint(sqrt(min(weight / THIN_MOST, 1.0)) * 15.0 + dither), 15u);
	return uvec2(m.r | m.g << 9u | m.b << 18u | uint(e + 15) << 27u, depth | q.x << 12u | q.y << 16u | hit << 20u | w << 26u | (f.cache.x & 3u) << 30u);
}

// r_weight: 0 if it isn't last frame's.
vec4 unpack_thin(uvec2 v, out float r_z, out vec3 r_n, out float r_weight) {
	r_z = exp2((float(v.y & 4095u) - 1024.0) / 128.0);
	r_n = oct_decode(vec2(uvec2(v.y >> 12u, v.y >> 16u) & 15u) / 15.0 * 2.0 - 1.0);
	float w = float((v.y >> 26u) & 15u) / 15.0;
	r_weight = (((f.cache.x & 3u) - (v.y >> 30u)) & 3u) == 1u ? w * w * THIN_MOST : 0.0;
	return vec4(vec3(uvec3(v.x, v.x >> 9u, v.x >> 18u) & 511u) * exp2(float(v.x >> 27u) - 24.0), float((v.y >> 20u) & 63u) / 63.0);
}

const float FAR_AWAY = 65504.0; // the largest half float

// Sets shown_out where this pixel of the GI buffer is: 2 x 2 of the frame's when Godot halves the buffer.
void set_shown(ivec2 px, float shown) {
	ivec2 each = max(f.sizes.xy / pc.out_size.xy, ivec2(1));
	for (int k = 0; k < each.x * each.y; k++) {
		imageStore(shown_out, px * each + ivec2(k % each.x, k / each.x), vec4(shown));
	}
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy) + pc.mode.yz;
	if (any(greaterThanEqual(px, pc.out_size.xy))) {
		return;
	}
	ivec2 fp = shown_pixel(px, pc.out_size.xy);
	float depth = texelFetch(depth_tex, fp, 0).r;
	vec4 nr = texelFetch(normal_tex, fp, 0);
	bool front = pc.mode.x == 1;
	// The front layer's: read only where it has a surface.
	if (depth <= 0.0) {
		if (!front) {
			set_shown(px, FAR_AWAY);
			imageStore(ambient_buffer, px, to_gi_buffer(vec4(0.0)));
			imageStore(reflection_buffer, px, to_gi_buffer(vec4(0.0)));
		}
		return;
	}
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	if (!front) {
		bool glow_pixel = emissive_at((f.view_to_world * vec4(p, 1.0)).xyz) >= 0;
		float away = min(-p.z, FAR_AWAY);
		set_shown(px, unlit_pixel(nr.w) || decode_roughness(nr.w) < 0.35 ? 0.0 : (glow_pixel ? -away : away));
	} else {
		// Under a see-through surface the image shows it over what the depth has (its reflections, its tint).
		set_shown(px, 0.0);
	}
	vec3 n = normalize(nr.xyz * 2.0 - 1.0);
	float d = -p.z;
	// The emissives lit as lights: their shadows here, read early (used last).
	vec4 emissive_shadow = vec4(0.0);
	for (int i = 0; i < min(f.shadow_lights.w, 4); i++) {
		emissive_shadow[i] = texelFetch(shadow_mask, ivec3(fp, i), 0).r;
	}
	// The other emissives' shadow: the share of their light the shared layer finds reaching.
	float reaching = f.nee.x >= 0.0 ? texelFetch(shadow_mask, ivec3(fp, int(f.nee.x)), 0).r : 0.0;

	// Reflections: the half-size texels around this pixel, those that show about what it does; alpha is how many of their
	// rays found something, the rest left to Godot's reflection (probes, sky).
	vec4 reflection = vec4(0.0);
	float rough = clamp(decode_roughness(nr.w), 0.0, 1.0);
	// How much of the reflection the rays and the probes leave open: all of it on a surface too rough to be traced.
	float untraced = int(f.reflect.x) != 0 ? 1.0 : 0.0;
	// Only surfaces smooth enough to have taken reflection rays gather them.
	if (int(f.reflect.x) != 0 && rough < MIRROR_ROUGH && texelFetch(mirror_looks, px, 0).r > 0.0) {
		reflection = texelFetch(mirror_tex, px, 0);
		reflection.rgb /= max(reflection.a, 1e-3);
		untraced = 0.0;
	} else if (int(f.reflect.x) != 0 && rough <= f.reflect.y) {
		// This pixel in reflection texels.
		vec2 rc = texel_at(vec2(fp), pc.out_size.zw);
		ivec2 rb = ivec2(floor(rc));
		// How far the rays go here, by the four nearest texels on this surface, so what this pixel's mirrored one points at.
		vec2 near = vec2(0.0, 1e-9);
		vec4 g[4];
		for (int k = 0; k < 4; k++) {
			g[k] = texelFetch(reflect_guide_tex, clamp(rb + ivec2(k & 1, k >> 1), ivec2(0), pc.out_size.zw - 1), 0);
			near += g[k].x > 0.0 && g[k].w >= 0.0 ? vec2(g[k].w, 1.0) * (exp(-abs(g[k].x - d) / (0.03 * d + 0.01)) + 1e-6) : vec2(0.0);
		}
		vec3 to = p + reflect(normalize(p), n) / max(near.x / near.y, 1e-3);
		// Where all four show something else (a mirror that turns fast, a normal map), the closest still counts.
		float closest = 1e9;
		for (int k = 0; k < 4; k++) {
			if (g[k].x > 0.0 && g[k].w >= 0.0) {
				vec3 off = reflects_past(view_from_linear(vec2(frame_pixel(rb + ivec2(k & 1, k >> 1), pc.out_size.zw)), g[k].x, f.proj_info), oct_decode(g[k].yz), to);
				closest = min(closest, dot(off, off));
			}
		}
		float width = reflected_width2(rough) + closest;
		float spread = min(0.35 + 5.0 * rough, 0.6);
		vec4 rsum = vec4(0.0);
		float rweights = 0.0;
		for (int y = -1; y <= 2; y++) {
			for (int x = -1; x <= 2; x++) {
				ivec2 t = clamp(rb + ivec2(x, y), ivec2(0), pc.out_size.zw - 1);
				vec4 gt = texelFetch(reflect_guide_tex, t, 0);
				// Past the cutoff a texel traced nothing: taken as a miss, it lets the sky through in specks where a
				// roughness texture crosses the cutoff.
				if (gt.x <= 0.0 || gt.w < 0.0) {
					continue;
				}
				vec3 off = reflects_past(view_from_linear(vec2(frame_pixel(t, pc.out_size.zw)), gt.x, f.proj_info), oct_decode(gt.yz), to);
				vec2 o = vec2(t) - rc;
				float w = exp(-0.5 * dot(o, o) / (spread * spread) - abs(gt.x - d) / (0.03 * d + 0.01) - 0.5 * dot(off, off) / width);
				rsum += texelFetch(reflect_tex, t, 0) * w;
				rweights += w;
			}
		}
		if (rweights > 1e-9) {
			vec4 r = rsum / rweights;
			// Faded out over the last quarter of the cutoff, so neighboring roughnesses on either side of it don't
			// switch between two different reflections.
			float fade = smoothstep(0.0, 1.0, (f.reflect.y - rough) / max(0.25 * f.reflect.y, 1e-3));
			reflection = vec4(r.a > 1e-3 ? r.rgb / r.a : vec3(0.0), r.a * fade);
			untraced = 1.0 - fade;
		}
	}
	// Traced + probes: inside a probe's box, what the rays leave (misses, the cutoff's fade, rougher surfaces) is the
	// probe's reflection rather than Godot's sky, under the traced light. Not where a probe Godot draws replaces it all.
	if (f.srcs.x > 0) {
		vec3 w = (f.view_to_world * vec4(p, 1.0)).xyz;
		if (!probe_overrides(w, 2)) {
			vec3 nw = normalize(mat3(f.view_to_world) * n);
			vec3 r = normalize(mix(reflect(normalize(w - f.view_to_world[3].xyz), nw), nw, rough * rough));
			float weight;
			vec3 from_probe = probe_reflection(w, r, rough, weight);
			if (weight > 0.0) {
				float a = reflection.a;
				float alpha = a + (1.0 - a) * weight;
				reflection = vec4((reflection.rgb * a + from_probe * (1.0 - a) * weight) / alpha, alpha);
				untraced *= 1.0 - weight;
			}
		}
	}
	// The emissives' exact light here, each times its shadow (its own layer, or the share the shared layer finds
	// reaching), and their reflection where the lobe is left to Godot's sky, which doesn't hold them (traced rays
	// and probes see them, and a mirror's ray that found nothing found no lamp): added over the sky with a small alpha, as the
	// ambient light's is.
	vec3 emitted = vec3(0.0);
	vec3 glint = vec3(0.0);
	if (!front && int(f.reflect.z) > 0 && (reaching > 0.0 || max(max(emissive_shadow.x, emissive_shadow.y), max(emissive_shadow.z, emissive_shadow.w)) > 0.0)) {
		vec3 xw = (f.view_to_world * vec4(p + n * (0.001 + 0.0003 * d), 1.0)).xyz;
		vec3 nw = normalize(mat3(f.view_to_world) * n);
		vec3 view = normalize(p);
		vec3 rw = normalize(mat3(f.view_to_world) * reflect(view, n));
		float a2 = max(rough * rough, 0.005);
		a2 *= a2;
		float unseen = mix(1.0 - reflection.a, untraced, int(f.reflect.x) >= 2 && f.counts.x > 0 ? 1.0 - smoothstep(0.15, 0.25, rough) : 0.0);
		float sharpness = unseen > 0.001 ? clamp(0.5 / (a2 * max(dot(n, -view), 0.05)), 0.1, 1e5) : 0.0;
		float norm = sharpness > 0.0 ? lobe_norm(sharpness) : 0.0;
		for (int i = 0; i < int(f.reflect.z); i++) {
			float shadow = i < int(f.shadow_lights.w) ? emissive_shadow[min(i, 3)] : reaching;
			if (shadow > 0.0) {
				vec3 light;
				vec3 reflected;
				emissive_exact(xw, nw, rw, sharpness, norm, i, light, reflected);
				emitted += light * shadow;
				glint += reflected * shadow;
			}
		}
		glint *= unseen * f.misc.z;
	}
	if (front) {
		imageStore(reflection_buffer, px, to_gi_buffer(reflection));
		return;
	}

	int debug = int(f.misc.w);
	if (debug != 0 && debug != 6) {
		imageStore(reflection_buffer, px, to_gi_buffer(reflection)); // most of these views end early
	}
	if (debug == 7 && f.shadow_lights.x > 0) {
		return; // the shadow passes show the mask
	}
	if (debug == 1) {
		float pd;
		vec2 pp = prev_pixel(p, pd);
		imageStore(ambient_buffer, px, vec4(texture(color_tex, pp / vec2(f.sizes.xy)).rgb, 1.0));
		return;
	}
	if (debug == 5) {
		// World position, one-metre bands: the floor at y = 0 should show a clean band edge at its surface.
		vec3 w = (f.view_to_world * vec4(p, 1.0)).xyz;
		imageStore(ambient_buffer, px, vec4(fract(w), 1.0));
		return;
	}
	if (debug == 2) {
		float err = length(pixel_from_view(p, f.proj_info) - vec2(fp) - 0.5);
		imageStore(ambient_buffer, px, vec4(clamp(err, 0.0, 1.0), clamp(1.0 - err, 0.0, 1.0), 0.0, 1.0));
		return;
	}

	// This pixel in trace texels, as above.
	vec2 tc = texel_at(vec2(fp), f.sizes.zw);
	ivec2 mid = clamp(ivec2(floor(tc + 0.5)), ivec2(0), f.sizes.zw - 1);
	// Without a normal map the nearest texel faces as this pixel does: no need to look at the depths around.
	vec4 near = texelFetch(guide_tex, mid, 0);
	bool plain = near.x > 0.0 && abs(near.x - d) < 0.02 * d && dot(oct_decode(near.yz), n) > 0.99;
	vec3 surface = plain ? n : surface_normal(depth_tex, fp, depth, p, n);
	// The 3 x 3 texels around, weighted by a quadratic B-spline: smooth, and each tap costs.
	vec2 e = tc - vec2(mid);
	mat2x3 spline = mat2x3(vec3(0.5 - e.x, 0.0, 0.5 + e.x), vec3(0.5 - e.y, 0.0, 0.5 + e.y));
	spline = mat2x3(0.5 * spline[0] * spline[0], 0.5 * spline[1] * spline[1]);
	spline[0].y = 0.75 - e.x * e.x;
	spline[1].y = 0.75 - e.y * e.y;
	vec4 sum = vec4(0.0);
	vec4 slopes = vec4(0.0);
	vec3 facing = vec3(0.0); // the texels' normals
	float weights = 0.0;
	for (int k = 0; k < 9; k++) {
		ivec2 o = ivec2(k % 3, k / 3);
		ivec2 t = clamp(mid + o - 1, ivec2(0), f.sizes.zw - 1);
		vec4 g = texelFetch(guide_tex, t, 0);
		vec4 light = texelFetch(accum_tex, t, 0);
		if (g.x <= 0.0 || light.a < 0.0) {
			continue; // no surface, or no light yet: taken as one whose rays hit nothing, it would let the whole sky in
		}
		vec3 tn = oct_decode(g.yz);
		float w = spline[0][o.x] * spline[1][o.y] * exp(-abs(g.x - d) / (0.03 * d + 0.01)) * pow8(max(dot(tn, surface), 0.0));
		sum += light * w;
		slopes += texelFetch(slope_tex, t, 0) * w;
		facing += tn * w;
		weights += w;
	}
	mat2x3 axes = slope_axes(surface);
	slopes /= max(weights, 1e-6);
	vec4 gi = vec4(0.0);
	vec3 xw = (f.view_to_world * vec4(p, 1.0)).xyz;
	vec3 sw = normalize(mat3(f.view_to_world) * surface);
	vec3 cached;
	if (weights > 1e-4) {
		// As this pixel, facing its own way, gets it.
		gi = tilted_light(sum / weights, slopes, (n - facing / weights) * axes);
	} else if (f.cache.z != 0u && cells_light(xw, sw, cached)) {
		// A sliver of a surface (a face seen edge on) that no texel shares.
		gi = vec4(max(cached - emitted, vec3(0.0)), 1.0);
		slopes = vec4(0.0);
	} else {
		// No cell there either: the texels around at a similar depth, whichever way they face, rather than none (which left
		// the sliver black).
		float near_weights = weights;
		ivec2 base = ivec2(floor(tc));
		for (int y = -1; y <= 2; y++) {
			for (int x = -1; x <= 2; x++) {
				ivec2 t = clamp(base + ivec2(x, y), ivec2(0), f.sizes.zw - 1);
				float tz = texelFetch(guide_tex, t, 0).x;
				if (tz <= 0.0) {
					continue;
				}
				vec4 light = texelFetch(accum_tex, t, 0);
				if (light.a < 0.0) {
					continue;
				}
				vec2 o = vec2(t) - tc;
				float w = exp(-dot(o, o) * 0.5) * max(exp(-abs(tz - d) / (0.1 * d + 0.05)), 0.001);
				sum += light * w;
				near_weights += w;
			}
		}
		gi = near_weights > 1e-6 ? sum / near_weights : vec4(0.0);
	}
	// A strip narrower than the texels' spacing gets the light of the one spot of it a texel lies on, or of none: another
	// one with each camera shift of a temporal anti-aliasing. In a still picture it's averaged over the frames, so it
	// doesn't flicker.
	bool thin = weights < 0.75;
	float moved = 0.0; // pixels since last frame
	if (thin) {
		float pd;
		moved = length(pc.mode.w != 0 ? texelFetch(velocity_tex, fp, 0).xy * vec2(f.sizes.xy) : prev_pixel(p, pd) - vec2(fp) - 0.5);
		thin = moved < 1.0;
	}
	if (thin) {
		// Not a surface seen at a low angle, whose texels weigh little for their depths.
		float on_plane = 0.0;
		for (int k = 0; k < 9; k++) {
			ivec2 o = ivec2(k % 3, k / 3);
			ivec2 t = clamp(mid + o - 1, ivec2(0), f.sizes.zw - 1);
			vec4 g = texelFetch(guide_tex, t, 0);
			vec3 off = view_from_linear(vec2(frame_pixel(t, f.sizes.zw)), g.x, f.proj_info) - p;
			if (g.x > 0.0 && abs(dot(off, surface)) < 0.02 + 0.005 * d && dot(oct_decode(g.yz), surface) > 0.8) {
				on_plane += spline[0][o.x] * spline[1][o.y];
			}
		}
		thin = on_plane < 0.75;
	}
	if (thin) {
		float weight = max(weights, 0.02);
		float was_z;
		vec3 was_n;
		float was_weight;
		vec4 was = unpack_thin(imageLoad(thin_light, px).xy, was_z, was_n, was_weight);
		was_weight *= light_restart() ? 0.0 : 1.0 - moved;
		vec3 off = view_from_linear(vec2(fp), was_z, f.prev_proj_info) - (f.world_to_prev_view * vec4(xw, 1.0)).xyz;
		if (was_weight > 0.0 && abs(dot(mat3(f.world_to_prev_view) * sw, off)) < 0.02 + 0.005 * d && dot(was_n, sw) > 0.8) {
			float before = dot(gi.rgb, vec3(1.0));
			gi = mix(gi, was, was_weight / (was_weight + weight));
			slopes.xy *= before > 1e-6 ? min(dot(gi.rgb, vec3(1.0)) / before, 4.0) : 1.0;
			weight += was_weight;
		}
		imageStore(thin_light, px, uvec4(pack_thin(gi, d, sw, weight, ign(vec2(px) + float(f.cache.x & 63u) * 5.588238)), 0u, 0u));
	}
	if (debug == 4) {
		imageStore(ambient_buffer, px, vec4(vec3(gi.a), 1.0));
		return;
	}
	// A rough surface's reflection: Godot's own is the sky with nothing in the way, a pale film over everything indoors.
	// The light this spot's rays found stands in for it, the sky showing only by the share of them that got out, both
	// leaning to the side the reflection looks. (The light from one direction changes one and a half times as fast as the
	// light a surface facing it gathers; a rougher surface gathers more broadly.)
	vec3 reflected_light = reflection.rgb * reflection.a + glint;
	float covered = reflection.a;
	if (untraced > 0.0) {
		vec3 r = normalize(mix(reflect(normalize(p), n), n, rough * rough)) * mix(1.5, 1.0, rough);
		vec4 broad = turned_light(gi, slopes, (r - n * dot(r, n)) * axes);
		reflected_light += broad.rgb * f.misc.z * untraced;
		covered += broad.a * untraced;
	}
	float brightest = max(reflected_light.r, max(reflected_light.g, reflected_light.b));
	if (brightest > 0.0) {
		covered = max(covered, max(1e-3, brightest / 30000.0));
	}
	imageStore(reflection_buffer, px, to_gi_buffer(vec4(covered > 0.0 ? reflected_light / covered : vec3(0.0), covered)));
	gi.rgb += emitted;
	// rgb is premultiplied by the fraction of rays that hit (alpha), so the surface shader's mix with its own ambient
	// light gives ambient * (1 - alpha) + rgb; light from the emissive samples alone (no ray hit) keeps a small alpha,
	// enough that rgb stays within half floats.
	float alpha = gi.a;
	if (max(gi.r, max(gi.g, gi.b)) > 0.0) {
		alpha = max(alpha, max(1e-3, max(gi.r, max(gi.g, gi.b)) * f.misc.z / 30000.0));
	}
	vec3 light = alpha > 0.0 ? gi.rgb / alpha : vec3(0.0);
	if (f.counting.x != 0) {
		atomicAdd(stats.s[0], 1u);
		atomicAdd(stats.s[1], uint(clamp(alpha, 0.0, 1.0) * 1000.0 + 0.5));
		if (alpha < 0.999) {
			atomicAdd(stats.s[2], 1u);
		}
	}
	imageStore(ambient_buffer, px, to_gi_buffer(vec4(light * f.misc.z, alpha)));
}
)",
	// PASS_REFLECT_FILTER: one pass of an a-trous filter over the accumulated reflections (5x5 taps, spaced by the pass's
	// step), among the texels that show about the same reflection. A mirror's is left as it is, and so is the history: this
	// only feeds the resolve.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 step; // x: the tap spacing, zw: the reflection texture's size
	ivec4 region; // xy: the first texel this dispatch covers
}
pc;
layout(set = 0, binding = 0) uniform sampler2D light_in;
layout(set = 0, binding = 1) uniform sampler2D guide_tex; // PASS_REFLECT_TEMPORAL's guide_out
layout(set = 0, binding = 2) uniform sampler2D normal_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D light_out;

vec4 light_at(ivec2 t) {
	vec4 c = texelFetch(light_in, t, 0);
	c.a -= 2.0 * floor(c.a * 0.5); // without the count of frames
	return c;
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy) + pc.region.xy;
	ivec2 size = pc.step.zw;
	if (any(greaterThanEqual(px, size))) {
		return;
	}
	vec4 g = texelFetch(guide_tex, px, 0);
	// Nothing reads it.
	if (g.x <= 0.0 || g.w < 0.0) {
		return;
	}
	float rough = clamp(decode_roughness(texelFetch(normal_tex, frame_pixel(px, size), 0).w), 0.0, 1.0);
	if (rough < 0.05) {
		imageStore(light_out, px, round_hits(light_at(px)));
		return;
	}
	vec3 p = view_from_linear(vec2(frame_pixel(px, size)), g.x, f.proj_info);
	vec3 to = p + reflect(normalize(p), oct_decode(g.yz)) / max(g.w, 1e-3);
	float width = reflected_width2(rough);
	// How far the ray turns from one texel to the next, on the flatter side: the texel shows all of that.
	vec2 turn = vec2(1e9);
	for (int i = 0; i < 4; i++) {
		ivec2 q = clamp(px + ((i & 2) == 0 ? ivec2(i * 2 - 1, 0) : ivec2(0, i * 2 - 5)), ivec2(0), size - 1);
		vec4 gq = texelFetch(guide_tex, q, 0);
		if (gq.x > 0.0 && gq.w >= 0.0) {
			vec3 off = reflects_past(view_from_linear(vec2(frame_pixel(q, size)), gq.x, f.proj_info), oct_decode(gq.yz), to);
			turn[i >> 1] = min(turn[i >> 1], dot(off, off));
		}
	}
	turn = mix(turn, vec2(0.0), greaterThan(turn, vec2(1e8)));
	width += TEXEL_WIDTH2 * max(turn.x, turn.y);
	const float k[3] = float[](0.375, 0.25, 0.0625);
	vec4 sum = vec4(0.0);
	float weights = 0.0;
	for (int y = -2; y <= 2; y++) {
		for (int x = -2; x <= 2; x++) {
			ivec2 q = px + ivec2(x, y) * pc.step.x;
			if (any(lessThan(q, pc.region.xy)) || any(greaterThanEqual(q, size))) {
				continue;
			}
			vec4 gq = texelFetch(guide_tex, q, 0);
			if (gq.x <= 0.0 || gq.w < 0.0) {
				continue;
			}
			ivec2 fq = frame_pixel(q, size);
			vec3 off = reflects_past(view_from_linear(vec2(fq), gq.x, f.proj_info), oct_decode(gq.yz), to);
			float w = k[abs(x)] * k[abs(y)] * exp(-0.5 * dot(off, off) / width - abs(decode_roughness(texelFetch(normal_tex, fq, 0).w) - rough) / 0.05);
			sum += light_at(q) * w;
			weights += w;
		}
	}
	imageStore(light_out, px, round_hits(sum / weights));
}
)",
	// PASS_REFERENCE (PXTGI3D path_traced_reference): the GI buffers, bounce light and reflections, path traced against the
	// collision shapes alone (no screen rays, cache, reuse or filter), summed over frames while nothing changes. A ground
	// truth to hold the rest against, true where the shapes are the scene.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D ambient_buffer;
layout(rgba16f, set = 0, binding = 5) uniform restrict writeonly image2D reflection_buffer;
layout(rgba32f, set = 0, binding = 8) uniform image2D sum_img; // rgb: light (premultiplied, as the trace's), a: first rays that hit
layout(rgba32f, set = 0, binding = 12) uniform restrict image2D reflect_sum_img; // the reflections'
layout(push_constant, std430) uniform Params {
	ivec4 ref; // x: paths summed so far (0: start over), y: paths to add, zw: the GI buffer's size
}
pc;
#define INSIDE_SHAPE
@WORLD@

uint rng_state;
float rng() {
	rng_state = rng_state * 747796405u + 2891336453u;
	uint w = ((rng_state >> ((rng_state >> 28u) + 4u)) ^ rng_state) * 277803737u;
	return float(((w >> 22u) ^ w) >> 8u) / 16777216.0;
}

vec3 cosine_dir(vec3 n) {
	vec3 t = normalize(cross(n, abs(n.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(n, t);
	float u = rng();
	float phi = 6.2831853 * rng();
	return normalize(t * (sqrt(u) * cos(phi)) + b * (sqrt(u) * sin(phi)) + n * sqrt(max(0.0, 1.0 - u)));
}

// Whether the light from p_from reaches x. Traced from the light's side: where bodies meet (a character standing in the
// floor), a point just off the floor lies inside the body, and a ray leaving it doesn't see the body.
bool lit_from(vec3 p_from, vec3 x) {
	vec3 d = x - p_from;
	float len = length(d);
	return len < 0.003 || !blocked(p_from, d / len, len - 0.002);
}

// The direct light on x, as direct_light() gives it, its shadow rays traced from the lights.
vec3 lights_on(vec3 x, vec3 n) {
	vec3 light = f.ambient.rgb;
	float lit = sized_nl(dot(n, f.sun_direction.xyz), f.light_size[4].x, 1.0);
	if (lit > 0.0 && f.sun_direction.w > 0.5 && lit_from(x + f.sun_direction.xyz * scene_exit(x, f.sun_direction.xyz), x)) {
		light += f.sun_color.rgb * lit * sun_left(x);
	}
	for (int i = 0; i < f.counts.z; i++) {
		vec3 to = f.omni_position[i].xyz - x;
		float dist = length(to);
		float nl = sized_nl(dot(n, to / max(dist, 1e-4)), f.light_size[i >> 2][i & 3], dist);
		float nd = dist * f.omni_position[i].w;
		nd *= nd;
		nd *= nd;
		nd = max(1.0 - nd, 0.0);
		float falloff = nd * nd * pow(max(dist, 1e-4), -f.omni_color[i].w);
		if (nl > 0.0 && falloff > 0.0 && lit_from(f.omni_position[i].xyz, x)) {
			light += f.omni_color[i].rgb * nl * falloff;
		}
	}
	for (int i = 0; i < f.counts.w; i++) {
		vec3 to = f.spot_position[i].xyz - x;
		float dist = length(to);
		vec3 l = to / max(dist, 1e-4);
		float nl = sized_nl(dot(n, l), f.light_size[2 + (i >> 2)][i & 3], dist);
		float cos_cone = f.spot_direction[i].w;
		float scos = max(dot(-l, f.spot_direction[i].xyz), cos_cone);
		float rim = max(1e-4, (1.0 - scos) / (1.0 - cos_cone));
		float nd = dist * f.spot_position[i].w;
		nd *= nd;
		nd *= nd;
		nd = max(1.0 - nd, 0.0);
		float falloff = nd * nd * pow(max(dist, 1e-4), -f.spot_color[i].w) * (1.0 - pow(rim, f.spot_cone[i].x));
		if (nl > 0.0 && falloff > 0.0 && lit_from(f.spot_position[i].xyz, x)) {
			light += f.spot_color[i].rgb * nl * falloff;
		}
	}
	return light;
}

// The emissives straight onto x: a point on one of them and a shadow ray, unclamped.
vec3 emissive_light(vec3 x, vec3 n) {
	int count = int(f.reflect.z);
	if (count == 0) {
		return vec3(0.0);
	}
	int i;
	vec3 l;
	float dist;
	vec2 xi = vec2(rng(), rng());
	vec3 e = emissive_candidate(x, n, xi, rng(), 0, count, i, l, dist);
	return dist <= 0.0 || emissive_blocked(x, n, l, dist, i) ? vec3(0.0) : e;
}

// Where light seen from v (toward the eye) after one reflection comes from: by the surface's microfacets (GGX) that
// v sees, less those whose reflected light others block, or that point into the flat surface.
vec3 reflected_dir(vec3 v, vec3 n, vec3 flat_n, float rough) {
	v = normalize(v + n * max(0.01 - dot(v, n), 0.0));
	float alpha = max(rough * rough, 1e-4);
	vec3 t = normalize(cross(n, abs(n.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(n, t);
	vec3 stretched = normalize(vec3(alpha * dot(v, t), alpha * dot(v, b), dot(v, n)));
	vec3 t1 = stretched.z < 0.9999 ? normalize(cross(vec3(0.0, 0.0, 1.0), stretched)) : vec3(1.0, 0.0, 0.0);
	vec3 t2 = cross(stretched, t1);
	for (int i = 0; i < 16; i++) {
		float r = sqrt(rng());
		float phi = 6.2831853 * rng();
		float p1 = r * cos(phi);
		float s = 0.5 * (1.0 + stretched.z);
		float p2 = (1.0 - s) * sqrt(1.0 - p1 * p1) + s * r * sin(phi);
		vec3 h = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * stretched;
		h = normalize(vec3(alpha * h.x, alpha * h.y, max(h.z, 1e-6)));
		vec3 l = reflect(-v, t * h.x + b * h.y + n * h.z);
		float nl = dot(l, n);
		if (nl > 0.0 && dot(l, flat_n) > 0.0 && rng() < 2.0 * nl / (nl + sqrt(alpha * alpha + (1.0 - alpha * alpha) * nl * nl))) {
			return l;
		}
	}
	return reflect(-v, n);
}

// One path from x, along dir first: the light it brings back (nothing when that ray misses: Godot's ambient light and
// reflections take those) and whether it hit. The emissives: sampled at each bounce, but a reflection's first ray sees them.
vec4 path(vec3 x, vec3 n, vec3 dir, bool reflection) {
	vec3 light = reflection ? vec3(0.0) : emissive_light(x, n);
	vec3 weight = vec3(1.0);
	float first_hit = 0.0;
	int own = int(f.reflect.z) > 0 ? emissive_at(x) : -1;
	for (int bounce = 0; bounce < 16; bounce++) {
		if (bounce > 0) {
			dir = cosine_dir(n);
		}
		float t = 1e4;
		vec3 hn;
		int hit = trace_from(x, dir, t, hn, bounce == 0 ? own : -1);
		if (hit < 0) {
			if (bounce == 0) {
				float through;
				light += fog_over(x, dir, through);
				first_hit = 1.0 - through;
			} else if (scene_exit(x, dir) <= 1e4) { // else it ran out of reach in the scene (a long tunnel)
				light += weight * background_from(x, dir);
			}
			break;
		}
		first_hit = 1.0;
		// The inside of a shape (the start was in one): no light there.
		if (dot(hn, dir) > 0.0) {
			break;
		}
		vec3 y = x + dir * t;
		vec3 triangle = traced_albedo;
		bool triangle_glows = triangle.x < 0.0;
		triangle.x = abs(triangle.x);
		vec3 albedo = triangle.x > 0.5 ? triangle - 1.0 : prims.p[hit].albedo.rgb;
		if (prims.p[hit].emission.rgb != vec3(0.0) && in_glow(hit, y, triangle_glows) && ((reflection && bounce == 0) || !sampled_emissive(hit))) {
			light += weight * prims.p[hit].emission.rgb * f.sun_color.w;
		}
		x = y + hn * 0.002;
		n = hn;
		light += weight * albedo * (lights_on(x, n) + emissive_light(x, n));
		weight *= albedo;
		// Past a few bounces, Russian roulette: a white room's long tail ends without cutting it short.
		if (bounce >= 2) {
			float keep = min(max(weight.r, max(weight.g, weight.b)), 0.95);
			if (rng() >= keep) {
				break;
			}
			weight /= keep;
		}
	}
	return vec4(light, first_hit);
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, pc.ref.zw))) {
		return;
	}
	ivec2 fp = shown_pixel(px, pc.ref.zw);
	float depth = texelFetch(depth_tex, fp, 0).r;
	if (depth <= 0.0) {
		imageStore(sum_img, px, vec4(0.0));
		imageStore(reflect_sum_img, px, vec4(0.0));
		imageStore(ambient_buffer, px, to_gi_buffer(vec4(0.0)));
		imageStore(reflection_buffer, px, to_gi_buffer(vec4(0.0)));
		return;
	}
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	vec4 nr = texelFetch(normal_tex, fp, 0);
	vec3 n = normalize(nr.xyz * 2.0 - 1.0);
	vec3 x = (f.view_to_world * vec4(ray_start(p, n), 1.0)).xyz;
	vec3 xn = normalize(mat3(f.view_to_world) * n);
	rng_state = hash_u(uint(px.x) | (uint(px.y) << 16u)) ^ hash_u(uint(pc.ref.x) * 0x9e3779b9u + 1u);
	vec4 sum = pc.ref.x > 0 ? imageLoad(sum_img, px) : vec4(0.0);
	for (int i = 0; i < pc.ref.y; i++) {
		sum += path(x, xn, cosine_dir(xn), false);
	}
	imageStore(sum_img, px, sum);
	// The reflections, unless they're Godot's.
	if (int(f.reflect.x) != 0) {
		vec3 to_eye = normalize(f.view_to_world[3].xyz - x);
		vec3 flat_n = mat3(f.view_to_world) * surface_normal(depth_tex, fp, depth, p, n);
		float rough = clamp(decode_roughness(nr.w), 0.0, 1.0);
		sum = pc.ref.x > 0 ? imageLoad(reflect_sum_img, px) : vec4(0.0);
		for (int i = 0; i < pc.ref.y; i++) {
			sum += path(x, xn, reflected_dir(to_eye, xn, flat_n, rough), true);
		}
		imageStore(reflect_sum_img, px, sum);
		vec4 seen = sum / float(max(pc.ref.x + pc.ref.y, 1));
		if (max(seen.r, max(seen.g, seen.b)) > 0.0) {
			seen.a = max(seen.a, 1e-3);
		}
		imageStore(reflection_buffer, px, to_gi_buffer(vec4(seen.a > 0.0 ? seen.rgb / seen.a : vec3(0.0), seen.a)));
		sum = imageLoad(sum_img, px);
	}
	if (int(f.misc.w) == 7 && f.shadow_lights.x > 0) {
		return; // the shadow passes show the mask
	}
	// As the resolve writes it: the light per ray that hit, and the share that hit.
	vec4 gi = sum / float(max(pc.ref.x + pc.ref.y, 1));
	float alpha = gi.a;
	if (alpha < 1e-3 && max(gi.r, max(gi.g, gi.b)) > 0.0) {
		alpha = 1e-3;
	}
	imageStore(ambient_buffer, px, to_gi_buffer(vec4(alpha > 0.0 ? gi.rgb / alpha * f.misc.z : vec3(0.0), alpha)));
}
)",
	// PASS_SHADOW: per pixel and light, whether the light reaches the surface (1) or not (0), as a shadow map would
	// say; Godot's light shading reads it in place of one. A light with a size gets one ray to a random point on it,
	// which PASS_SHADOW_FILTER averages into its penumbra.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
// The lights with a size: x 0 lit, or how far away it's blocked; y the sample's weight (0: none, the surface faces away
// from the point picked: that light reaches it at no angle, shadow or not).
layout(rg16f, set = 0, binding = 2) uniform restrict writeonly image2DArray raw_img;
layout(r8, set = 0, binding = 3) uniform restrict writeonly image2DArray mask_img;
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D ambient_buffer; // the Shadow Mask debug view's
layout(push_constant, std430) uniform Params {
	ivec4 out_size; // xy: the GI buffer's size, z: the reference is on, w: 0 every pixel, 1 the full tiles, 2 the sparse ones
}
pc;
@SHADOW_TILES@
#define INSIDE_SHAPE
// An any-hit ray stops at a mesh's near side, not the first triangle it tests: t is then where the blocker starts.
#define BLOCKER_DISTANCE
#define WALK_SHARED 16
@WORLD@

// A pixel's random numbers for light i this frame. xy: a lattice over the pixels (x g1 + y g2, searched for the
// least error over 7x7 windows cut by an edge), so the pixels a filter tap sums take points spread evenly over the
// light every frame; stepped along R2 frame by frame (all in 32-bit fixed point). z (an emissive's pick): per pixel. The
// steps repeat every 4 frames, the frames PASS_SHADOW_FILTER averages; the reference's don't.
vec3 light_xi(ivec2 px, int i) {
	uint turn = uint(pc.out_size.z != 0 ? int(f.misc.x) : int(f.misc.x) & 3);
	uint l = hash_u(uint(i) + 0x632be5abu);
	uvec2 s = uint(px.x) * uvec2(2436135515u, 3179010238u) + uint(px.y) * uvec2(4087945577u, 1555186183u) + turn * STEP_R2 + uvec2(l, hash_u(l));
	uint h = hash_u((uint(px.x) | (uint(px.y) << 16u)) ^ l);
	return vec3(vec2(s >> 8u) / 16777216.0, fract(float(h >> 8u) / 16777216.0 + float(turn) * 0.5497004779));
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	bool sparse = pc.out_size.w == 2;
	if (pc.out_size.w != 0) {
		uint tile = tiles.list[sparse ? tiles.list.length() - 1 - int(gl_WorkGroupID.y) : int(gl_WorkGroupID.y)];
		ivec2 within = ivec2(gl_WorkGroupID.x & 1u, gl_WorkGroupID.x >> 1u);
		within = (sparse ? within.yx : within) * ivec2(gl_WorkGroupSize.xy) + ivec2(gl_LocalInvocationID.xy);
		px = ivec2(tile & 0xffffu, tile >> 16u) * 16 + within * (sparse ? 2 : 1);
	}
	if (any(greaterThanEqual(px, f.sizes.xy))) {
		return;
	}
	int count = f.shadow_lights.x;
	int soft = f.shadow_lights.y;
	float depth = texelFetch(depth_tex, px, 0).r;
	vec4 nr = texelFetch(normal_tex, px, 0);
	// A sparse tile's 2x2 pixels share the ray of one, another each frame.
	ivec2 shares[3];
	vec3 shares_n[3]; // world space; 0: no lit surface
	if (sparse) {
		ivec2 corner = px;
		bool found = false;
		for (int k = 0; k < 4; k++) {
			int j = (k + int(f.misc.x)) & 3;
			ivec2 q = corner + ivec2(j == 1 || j == 2, j & 1);
			float qd = 0.0;
			vec4 qn = vec4(0.0);
			if (all(lessThan(q, f.sizes.xy))) {
				qd = texelFetch(depth_tex, q, 0).r;
				qn = texelFetch(normal_tex, q, 0);
			}
			bool on = qd > 0.0 && !unlit_pixel(qn.w);
			if (k == 0 || (on && !found)) {
				if (k > 0) {
					shares[k - 1] = px;
					shares_n[k - 1] = vec3(0.0);
				}
				px = q;
				depth = qd;
				nr = qn;
				found = on;
			} else {
				shares[k - 1] = q;
				shares_n[k - 1] = on ? normalize(mat3(f.view_to_world) * (qn.xyz * 2.0 - 1.0)) : vec3(0.0);
			}
		}
	}
	bool show = int(f.misc.w) == 7 && soft == 0; // with soft lights, the filter shows the mask
	ivec2 shown = ivec2(vec2(px) * vec2(pc.out_size.xy) / vec2(f.sizes.xy));
	// The sky, and unlit materials: no light shading reads it.
	if (depth <= 0.0 || unlit_pixel(nr.w)) {
		for (int i = 0; i < count; i++) {
			if (i < soft) {
				imageStore(raw_img, ivec3(px, i), vec4(0.0));
				for (int k = 0; k < 3 && sparse; k++) {
					imageStore(raw_img, ivec3(shares[k], i), vec4(0.0));
				}
			} else {
				imageStore(mask_img, ivec3(px, i), vec4(1.0));
			}
		}
		if (show) {
			imageStore(ambient_buffer, shown, vec4(0.0, 0.0, 0.3, 1.0));
		}
		return;
	}
	float all_lit = 1.0;
	vec3 p = view_from_pixel(vec2(px), depth, f.proj_info, f.clip.x, f.clip.y);
	vec3 n = normalize(nr.xyz * 2.0 - 1.0);
	// The rays leave from just off the surface (see hit_primitive for the shapes they start inside): by what the positions'
	// precision needs on a flat one, as a shadow's edge moves by as much (a window frame all in shade gets a sunlit line,
	// thinner than a pixel, which shows as dashes). Farther off a curved one: its triangles are flat, and near the edge of
	// its shade a ray would graze the next.
	vec3 x = (f.view_to_world * vec4(p, 1.0)).xyz;
	vec3 xn = normalize(mat3(f.view_to_world) * n);
	float off = 0.0001 + 0.00003 * -p.z + 0.000001 * max(max(abs(x.x), abs(x.y)), abs(x.z));
	bool grazed = f.nee.x >= 0.0; // by a light: only then does the curve matter
	for (int i = 0; i < count && !grazed; i++) {
		vec4 lp = f.shadow_light_pos[i];
		vec3 to = lp.w <= 0.0 ? lp.xyz : lp.xyz - x;
		float facing = dot(xn, to) / max(length(to), 1e-4);
		grazed = facing < 0.5 && facing > -0.3;
	}
	for (int k = 0; k < 4 && grazed; k++) {
		ivec2 q = clamp(px + (k < 2 ? ivec2(k * 20 - 10, 0) : ivec2(0, k * 20 - 50)), ivec2(0), f.sizes.xy - 1);
		float same = dot(normalize(texelFetch(normal_tex, q, 0).xyz * 2.0 - 1.0), n);
		off = same > 0.9 && same < 0.99999 ? max(off, 0.001 + 0.0003 * -p.z) : off;
	}
	x += xn * off;
	mesh_min_t = 0.005 + 0.001 * -p.z;
	for (int i = 0; i < count; i++) {
		vec4 lp = f.shadow_light_pos[i];
		vec4 ld = f.shadow_light_dir[i];
		bool pooled = float(i) == f.nee.x; // the emissives not lit as lights, all in this one layer
		bool emissive = i < f.shadow_lights.w || pooled;
		vec3 to = lp.w <= 0.0 ? lp.xyz : lp.xyz - x;
		float dist = length(to);
		// Out of its range or cone the light gives nothing there: lit or not makes no difference.
		bool reached = lp.w <= 0.0 || (dist < lp.w && (ld.w < -1.5 || dot(-to / max(dist, 1e-4), ld.xyz) > ld.w - 0.01));
		vec3 l = to / max(dist, 1e-4);
		int e = i; // the emissive sampled
		float weight = 1.0;
		if (pooled) {
			// One of them (picked by its share) and a point on it, weighted by the light it gives x unshadowed: the
			// filter's mean is then the share of their light that reaches x.
			vec3 xi = light_xi(px, i);
			vec3 dir;
			float d;
			vec3 carried = emissive_candidate(x, xn, xi.xy, xi.z, f.shadow_lights.w, int(f.reflect.z), e, dir, d);
			reached = d > 0.0;
			if (reached) {
				l = dir;
				dist = d;
				weight = dot(carried, vec3(0.2126, 0.7152, 0.0722)) * f.nee.y;
			}
		} else if (emissive) {
			// An emissive lit as a light: a point on the faces x sees, picked over their solid angle; weighted by the
			// cosine at x, so the samples count as its light arrives. The ray stops at its box, as emissive_blocked's does.
			vec3 dir;
			float d;
			emissive_point(x, xn, light_xi(px, i).xy, i, dir, d);
			reached = d > 0.0;
			if (reached) {
				l = dir;
				dist = d;
				weight = dot(xn, dir);
			}
		} else if (i < soft) {
			// A point on the light: a different one each frame, and from the pixels around; picked again (a few times)
			// where it's below the surface's horizon, as that part of the light doesn't reach it. Weighted by the cosine
			// at x, as above.
			vec2 xi = light_xi(px, i).xy;
			float middle = dist;
			for (int k = 0; k < 4; k++) {
				l = toward_light(to, middle, f.shadow_light_size[i >> 2][i & 3], xi, dist);
				if (dot(xn, l) > 0.0) {
					break;
				}
				xi = fract(xi + vec2(0.7548776662, 0.5698402910));
			}
			weight = dot(xn, l);
		}
		float reach = emissive ? emissive_reach(x, l, dist, e) : (lp.w <= 0.0 ? scene_exit(x, l) : dist - LIGHT_GAP);
		float lit = 1.0;
		float blocker = 0.0;
		if (emissive && !reached) {
			// No part of it is above the surface's horizon: no sample.
			weight = 0.0;
		} else if (emissive && reach <= 0.0) {
			// Up against its box.
		} else if (reached && dot(xn, l) <= 0.0) {
			lit = 0.0;
			weight = 0.0;
		} else if (reached) {
			float t = reach;
			vec3 hn;
			if (walk_world(x, l, t, hn, true) >= 0) {
				lit = 0.0;
				blocker = t;
			}
		}
		// The shared layer's blocker as the width of the penumbra it casts: its emissives differ in size and distance.
		if (pooled && blocker > 0.0) {
			float size = length(f.emit_box[e].xyz);
			blocker = 2.0 * size * blocker / max(dist - blocker, 0.05 * dist);
		}
		if (i < soft) {
			imageStore(raw_img, ivec3(px, i), vec4(blocker, weight, 0.0, 0.0));
			for (int k = 0; k < 3 && sparse; k++) {
				float nl = dot(shares_n[k], l);
				imageStore(raw_img, ivec3(shares[k], i), vec4(blocker, reached && !emissive ? max(nl, 0.0) : weight * step(1e-3, dot(shares_n[k], shares_n[k])), 0.0, 0.0));
			}
		} else {
			imageStore(mask_img, ivec3(px, i), vec4(lit));
		}
		all_lit *= lit;
	}
	if (show) {
		imageStore(ambient_buffer, shown, vec4(vec3(all_lit), 1.0));
	}
}
)",
	// PASS_SHADOW_FILTER: the lights with a size, their random samples averaged into penumbras: over the surface around,
	// as far as the blockers nearby make the penumbra wide (a blocker near the surface casts a sharp edge), then over the
	// last 4 frames at the same surface (their samples' cycle; more in a wide penumbra while the view moves), their mean
	// kept within what this frame's samples allow.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2DArray raw_tex; // PASS_SHADOW's samples
// and their weights summed over 7x7 pixels (PASS_SHADOW_PREFILTER): the lit ones', all, times the blocker's distance,
// squared
layout(set = 0, binding = 7) uniform sampler2DArray sums_tex;
layout(set = 0, binding = 10) uniform usampler2D guide_tex; // the pixels' depth and normal (pack_guide)
layout(set = 0, binding = 11) uniform usampler2D prev_guide_tex; // last frame's
layout(set = 0, binding = 12) uniform usampler2D kinds_tex; // what the samples of each 16x16 pixels are (PASS_SHADOW_PREFILTER)
layout(r8, set = 0, binding = 3) uniform restrict image2DArray mask_img;
// The last 3 frames' shadows, newest first (-1: none; the third a running mean of the older ones), and the linear depth
// they were for; the reference's: its lit samples and its samples.
layout(set = 0, binding = 4) uniform sampler2DArray prev_history;
layout(rgba16f, set = 0, binding = 5) uniform restrict writeonly image2DArray history_img;
layout(set = 0, binding = 6) uniform sampler2D velocity_tex;
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D ambient_buffer; // the Shadow Mask debug view's
layout(push_constant, std430) uniform Params {
	// x: the layers whose history is their light's (a bit each), y: velocity_tex is valid, z: the frames the reference
	// summed so far (-1: off)
	ivec4 history;
	ivec4 out_size; // xy: the GI buffer's size, z: the reference adds this frame's samples, w: the third history's weight (thousandths)
}
pc;

const int SEARCH = 4;
const int TAPS = 16;

// Whether a shape that moved lately (f.mover_lo / hi, grown by grow) lies on the way from o along d, up to t_max.
bool mover_between(vec3 o, vec3 d, float t_max, float grow) {
	vec3 inv = 1.0 / vec3(abs(d.x) < 1e-6 ? 1e-6 : d.x, abs(d.y) < 1e-6 ? 1e-6 : d.y, abs(d.z) < 1e-6 ? 1e-6 : d.z);
	for (int i = 0; i < f.movers.x; i++) {
		vec3 a = (f.mover_lo[i].xyz - grow - o) * inv;
		vec3 b = (f.mover_hi[i].xyz + grow - o) * inv;
		vec3 near = min(a, b);
		vec3 far = max(a, b);
		float t0 = max(max(near.x, near.y), near.z);
		float t1 = min(min(far.x, far.y), far.z);
		if (t1 >= max(t0, 0.0) && t0 <= t_max) {
			return true;
		}
	}
	return false;
}

// The width of the penumbra a blocker t away casts across the light: a sun's (size: the tangent of its half angle), or
// a light's of radius size, to_light away.
float penumbra_width(float t, float size, bool sun, float to_light) {
	return sun ? 2.0 * size * t : 2.0 * size * t / max(to_light - t, 0.05 * to_light);
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.xy))) {
		return;
	}
	int count = f.shadow_lights.x;
	int soft = f.shadow_lights.y;
	float depth = texelFetch(depth_tex, px, 0).r;
	bool show = int(f.misc.w) == 7;
	ivec2 shown = ivec2(vec2(px) * vec2(pc.out_size.xy) / vec2(f.sizes.xy));
	if (depth > 0.0 && pc.history.z < 0) {
		// All lit or all blocked within 24 pixels, as most of the screen is: nothing to average.
		vec2 corner = vec2((px - 24) >> 4) + 1.0;
		vec2 size = vec2(textureSize(kinds_tex, 0));
		uvec4 near = textureGather(kinds_tex, corner / size) | textureGather(kinds_tex, (corner + vec2(2.0, 0.0)) / size) | textureGather(kinds_tex, (corner + vec2(0.0, 2.0)) / size) | textureGather(kinds_tex, (corner + 2.0) / size);
		uint kinds = near.x | near.y | near.z | near.w;
		bool even = true;
		for (int s = 0; s < soft; s++) {
			uint kind = (kinds >> uint(3 * s)) & 7u;
			even = even && (kind == 1u || kind == 4u);
		}
		if (even) {
			float all_lit = 1.0;
			float z = linear_depth(depth, f.clip.x, f.clip.y);
			for (int s = 0; s < soft; s++) {
				float lit = float((kinds >> uint(3 * s)) & 1u);
				imageStore(mask_img, ivec3(px, s), vec4(lit));
				imageStore(history_img, ivec3(px, s), vec4(lit, lit, lit, z));
				all_lit *= lit;
			}
			if (show) {
				imageStore(ambient_buffer, shown, vec4(vec3(all_lit), 1.0));
			}
			return;
		}
	}
	vec4 nr = texelFetch(normal_tex, px, 0);
	if (depth <= 0.0 || unlit_pixel(nr.w)) {
		for (int s = 0; s < soft; s++) {
			imageStore(mask_img, ivec3(px, s), vec4(1.0));
			imageStore(history_img, ivec3(px, s), vec4(1.0, -1.0, -1.0, 0.0));
		}
		if (show) {
			imageStore(ambient_buffer, shown, vec4(0.0, 0.0, 0.3, 1.0));
		}
		return;
	}
	vec3 p = view_from_pixel(vec2(px), depth, f.proj_info, f.clip.x, f.clip.y);
	vec3 n = normalize(nr.xyz * 2.0 - 1.0);
	vec3 xw = (f.view_to_world * vec4(p, 1.0)).xyz;
	vec3 nw = normalize(mat3(f.view_to_world) * n);
	float pixel = abs(f.proj_info.x) * -p.z; // a pixel's width at p
	float expected;
	vec2 pp = prev_pixel(p, expected);
	if (pc.history.y != 0) {
		pp = vec2(px) + 0.5 + texelFetch(velocity_tex, px, 0).xy * vec2(f.sizes.xy); // moving objects too
	}
	float spin = 6.2831853 * fract(ign(vec2(px) + vec2(5.0, 61.0)) + float(int(f.misc.x) & 3) * 0.6180339887);
	float all_lit = 1.0;
	for (int s = 0; s < soft; s++) {
		vec4 lp = f.shadow_light_pos[s];
		float size = f.shadow_light_size[s >> 2][s & 3];
		vec2 own = texelFetch(raw_tex, ivec3(px, s), 0).rg;
		bool kept = (pc.history.x & (1 << s)) != 0;
		bool pooled = float(s) == f.nee.x; // its blockers are stored as their penumbra's width (and its light is several)
		bool sun = lp.w <= 0.0;
		vec3 lc = lp.xyz;
		float to_light = 0.0;
		if (!sun) {
			to_light = length(lp.xyz - xw);
			lc = (lp.xyz - xw) / max(to_light, 1e-4);
		}
		float nl = dot(nw, lc);
		// How far past the surface's horizon the light's centre can be with some of it still above.
		float below = min(size / (sun ? 1.0 : max(to_light, 1e-4)), 1.0);
		float result = pooled || nl > -below ? 1.0 : 0.0;
		vec4 stored = vec4(vec3(result), -p.z);
		// Facing away from all of it, or out of its reach, a surface gets none of its light whatever the shadow.
		bool reaches = pooled || (nl > -below && (sun || to_light < lp.w));
		if (reaches && pc.history.z >= 0) {
			// The reference: this pixel's own samples summed over the frames, nothing borrowed from around.
			vec2 sum = kept && pc.history.z > 0 ? texelFetch(prev_history, ivec3(px, s), 0).rg : vec2(0.0);
			if (pc.out_size.z != 0 || pc.history.z == 0 || !kept) {
				sum += vec2(own.x == 0.0 ? 1.0 : 0.0, 1.0) * own.y;
			}
			result = sum.y > 0.0 ? sum.x / sum.y : 1.0;
			stored = vec4(sum, 0.0, 0.0);
		} else if (reaches) {
			// The last 3 frames' at the same surface: from the four texels around pp, each only if it held this surface.
			vec3 hist = vec3(-1.0);
			float past = 0.0; // how many there are
			float was = -1.0; // and their mean
			// Not where a shape that moved lately stands between here and the light: the shadow may have moved with it,
			// and the last frames' would trail behind it.
			if (kept && on_screen(pp) && !mover_between(xw, lc, sun ? 1e4 : to_light, sun ? 0.0 : size)) {
				vec2 tc = pp - 0.5;
				ivec2 base = ivec2(floor(tc));
				vec2 fr = tc - vec2(base);
				// All four read before any is tested: one wait rather than four (likewise below).
				vec4 h[4];
				uint hg[4];
				for (int k = 0; k < 4; k++) {
					ivec2 t = clamp(base + ivec2(k & 1, k >> 1), ivec2(0), f.sizes.xy - 1);
					h[k] = texelFetch(prev_history, ivec3(t, s), 0);
					hg[k] = texelFetch(prev_guide_tex, t, 0).r;
				}
				// Facing the same way too: at a contact the other surface is as far away, and its shadow would bleed onto
				// this one whenever the view moves.
				vec3 n_before = mat3(f.world_to_prev_view) * nw;
				vec3 at_before = view_from_linear(tc - f.shift.xy, expected, f.prev_proj_info);
				vec3 held = vec3(0.0);
				vec3 taken = vec3(0.0);
				for (int k = 0; k < 4; k++) {
					ivec2 o = ivec2(k & 1, k >> 1);
					ivec2 t = base + o;
					vec3 d = view_from_linear(vec2(t), h[k].a, f.prev_proj_info) - at_before;
					if (any(lessThan(t, ivec2(0))) || any(greaterThanEqual(t, f.sizes.xy)) || abs(dot(n_before, d)) > 0.001 * expected + 0.25 * length(d) || dot(guide_normal(hg[k]), n_before) < 0.8) {
						continue;
					}
					vec3 w = (o.x == 1 ? fr.x : 1.0 - fr.x) * (o.y == 1 ? fr.y : 1.0 - fr.y) * step(vec3(0.0), h[k].rgb);
					held += h[k].rgb * w;
					taken += w;
				}
				hist = mix(vec3(-1.0), held / max(taken, vec3(1e-6)), greaterThan(taken, vec3(0.05)));
				vec3 valid = step(vec3(0.0), hist);
				past = valid.x + valid.y + valid.z;
				was = past > 0.0 ? dot(hist, valid) / past : -1.0;
			}
			// Around p on its surface: across the light's direction, and along it as much further as a penumbra
			// stretches over a surface the light grazes.
			vec3 along = lc - nw * nl;
			along = dot(along, along) > 1e-6 ? normalize(along) : across(nw)[0];
			float stretch = 1.0 / max(nl, 0.25);
			vec3 along_v = mat3(f.world_to_view) * along;
			vec3 side_v = mat3(f.world_to_view) * cross(nw, along);
			// The blockers around: their mean distance makes the penumbra's width. Searched as far as one halfway to
			// the light (a sun's: 10 m away) casts it, closer in denser. Each tap takes the 7x7 pixels around it.
			float radius = clamp(0.5 * penumbra_width(sun ? 10.0 : 0.5 * to_light, size, sun, to_light), 2.0 * pixel, 24.0 * pixel);
			vec4 here = texelFetch(sums_tex, ivec3(px, s), 0);
			vec4 seen[SEARCH];
			bool seen_on[SEARCH];
			for (int k = 0; k < SEARCH; k++) {
				float a = spin + float(k) * 2.3999632;
				vec2 qp = pixel_from_view(p + (along_v * (stretch * cos(a)) + side_v * sin(a)) * radius * (float(k) + 0.5) / float(SEARCH), f.proj_info);
				seen_on[k] = on_screen(qp);
				seen[k] = texelFetch(sums_tex, ivec3(clamp(ivec2(qp), ivec2(0), f.sizes.xy - 1), s), 0);
			}
			float t_sum = here.z;
			float found = here.y - here.x; // blocked
			float lit = here.x;
			for (int k = 0; k < SEARCH; k++) {
				if (seen_on[k]) {
					t_sum += seen[k].z;
					found += seen[k].y - seen[k].x;
					lit += seen[k].x;
				}
			}
			float sum = here.x;
			float weight = here.y;
			float weight2 = here.w;
			float taps = 1.0;
			float area = 49.0; // the pixels the taps cover between them
			float width = 0.0; // the penumbra's, in pixels
			// Lit all around, or blocked all around, as it was last frame: no penumbra here to average.
			bool settled = (found <= 0.0 && lit > 0.0 && (was < 0.0 || was > 0.999)) || (lit <= 0.0 && found > 0.0 && was < 0.001);
			if (settled) {
				sum = found == 0.0 ? 1.0 : 0.0;
				weight = 1.0;
			} else {
				// Averaged over an eighth of the penumbra's width: wider rounds off its sharp inner edge. At least two
				// pixels each way, stretched or not: closer, the taps share them.
				radius = found > 0.0 ? 0.125 * (pooled ? t_sum / found : penumbra_width(t_sum / found, size, sun, to_light)) : 0.0;
				width = 8.0 * radius / pixel;
				radius = min(radius, 32.0 * pixel);
				vec3 reach_along = along_v * max(radius * stretch, 2.0 * pixel);
				vec3 reach_side = side_v * max(radius, 2.0 * pixel);
				area = 3.14159265 * (max(radius * stretch, 2.0 * pixel) / pixel + 3.5) * (max(radius, 2.0 * pixel) / pixel + 3.5);
				// About as many taps as their 7x7 pixels fit side by side in the area, this pixel's among them: more would
				// share them. In pairs on opposite sides, a pair taken only if both lie on this surface: a shadow that
				// changes evenly across the taps keeps its value here, also beside a contact (only those along it count).
				int tap_count = clamp(int(area / 49.0) - 1, 0, TAPS);
				int pairs = (tap_count + 1) / 2;
				for (int k0 = 0; k0 < pairs; k0 += 2) {
					ivec2 qi[4];
					bool tap_on[4];
					uint g[4];
					vec4 q[4];
					for (int j = 0; j < 4; j++) {
						int k = k0 + (j >> 1);
						float a = spin + float(k) * 2.3999632;
						float u = sqrt((float(k) + 0.5) / float(pairs)) * ((j & 1) == 0 ? 1.0 : -1.0);
						vec2 qp = pixel_from_view(p + (reach_along * cos(a) + reach_side * sin(a)) * u, f.proj_info);
						tap_on[j] = k < pairs && on_screen(qp);
						qi[j] = clamp(ivec2(qp), ivec2(0), f.sizes.xy - 1);
						g[j] = texelFetch(guide_tex, qi[j], 0).r;
						q[j] = texelFetch(sums_tex, ivec3(qi[j], s), 0);
					}
					for (int j = 0; j < 4; j++) {
						float qz = unpackHalf2x16(g[j]).x;
						vec3 qs = view_from_linear(vec2(qi[j]), qz, f.proj_info);
						// On this surface: near its plane (a curved one leaves it a little further out), facing the same way.
						tap_on[j] = tap_on[j] && qz > 0.0 && abs(dot(n, qs - p)) <= 0.003 * -p.z + 0.05 * length(qs - p) && dot(guide_normal(g[j]), n) >= 0.8;
					}
					for (int j = 0; j < 4; j += 2) {
						if (tap_on[j] && tap_on[j + 1]) {
							sum += q[j].x + q[j + 1].x;
							weight += q[j].y + q[j + 1].y;
							weight2 += q[j].w + q[j + 1].w;
							taps += 2.0;
						}
					}
				}
			}
			// The older frames count for more in a wide penumbra only: resampled every frame, they'd blur a sharp edge.
			float older = mix(1.0, float(pc.out_size.w) / 1000.0, smoothstep(8.0, 32.0, width));
			if (past > 0.0) {
				vec3 each = step(vec3(0.0), hist) * vec3(1.0, 1.0, older);
				past = each.x + each.y + each.z;
				was = dot(hist, each) / past;
			}
			float now;
			if (weight <= 0.0) {
				// No sample here this frame (the light at a grazing angle): the last frames' stands.
				now = was >= 0.0 ? was : 1.0;
				result = now;
			} else {
				now = sum / weight;
				result = now;
				if (was >= 0.0) {
					// The history's mean, within what this frame's samples allow of it (three deviations of the two's
					// difference: tighter trips on the samples' own noise, so a still view flickers; looser lags a moving
					// shadow; all lit by chance still allows a little shadow). The taps' 7x7 pixels overlap where they're
					// close together.
					float samples = settled ? max(found + lit, 1.0) : weight * weight / max(weight2, 1e-6) * min(1.0, area / (49.0 * taps));
					float window = 3.0 * sqrt((now * (1.0 - now) + 1.0 / samples) / samples * (1.0 + 1.0 / past));
					result = (now + clamp(was, now - window, now + window) * past) / (1.0 + past);
				}
			}
			stored = vec4(now, hist.x, hist.y >= 0.0 && hist.z >= 0.0 ? mix(hist.z, hist.y, 1.0 / older) : hist.y, -p.z);
		}
		imageStore(mask_img, ivec3(px, s), vec4(result));
		imageStore(history_img, ivec3(px, s), stored);
		all_lit *= result;
	}
	if (show) {
		for (int i = soft; i < count; i++) {
			all_lit *= imageLoad(mask_img, ivec3(px, i)).r;
		}
		imageStore(ambient_buffer, shown, vec4(vec3(all_lit), 1.0));
	}
}
)",
	// PASS_SHADOW_PREFILTER: the soft lights' samples summed over the 7x7 pixels around each that lie on its surface, so
	// a tap of PASS_SHADOW_FILTER takes 49 samples rather than one: along each row, as far as its pixels join on from
	// the row's centre, then down the rows that join on from this pixel's. Also packs the pixels' depth and normal for
	// those taps: one read rather than two.
	R"(
#[compute]
#version 450
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2DArray raw_tex; // PASS_SHADOW's samples
// The samples' weights summed: x the lit ones', y all, z times the blocker's distance, w squared
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2DArray sums_img;
layout(r32ui, set = 0, binding = 4) uniform restrict writeonly uimage2D guide_img; // for the filter's taps
layout(r32ui, set = 0, binding = 5) uniform restrict writeonly uimage2D kinds_img; // a texel a group: s_kinds, 3 bits a light

const int G = 16; // the group's side (wider shares more of the 3 pixels around)
const int SIDE = G + 6; // its pixels and 3 around
const int LOADS = (SIDE * SIDE + G * G - 1) / (G * G); // the pixels each thread reads

shared float s_z[SIDE][SIDE]; // linear depth (0: no lit surface: the sky, unlit)
shared uint s_n[SIDE][SIDE]; // view-space normal, 10 bits an axis
shared uint s_raw[SIDE][SIDE]; // this light's sample (half floats)
shared vec4 s_row[SIDE][G]; // and summed along the row
// Bit k: pixels k and k + 1 lie on one surface; along the rows, then down the G middle columns.
shared uint s_joined[SIDE + G];
shared uint s_kinds[8]; // a light's samples in the window: 1 lit, 2 facing away from it, 4 blocked

uint pack_unit(vec3 n) {
	uvec3 q = uvec3(round(clamp(n * 0.5 + 0.5, 0.0, 1.0) * 1023.0));
	return q.x | (q.y << 10u) | (q.z << 20u);
}

vec3 unpack_unit(uint v) {
	return vec3(uvec3(v, v >> 10u, v >> 20u) & 1023u) / 511.5 - 1.0;
}

// Whether the pixel at l + step lies on the surface at l: near its plane, facing the same way, and no further off than the
// depths on either side go on to (a window's frame lies close behind the wall around it).
bool joined(ivec2 l, ivec2 step) {
	ivec2 o = l + step;
	float z = s_z[l.y][l.x];
	float zo = s_z[o.y][o.x];
	if (z <= 0.0 || zo <= 0.0) {
		return false;
	}
	vec3 n = unpack_unit(s_n[l.y][l.x]);
	vec3 no = unpack_unit(s_n[o.y][o.x]);
	vec2 at = vec2(ivec2(gl_WorkGroupID.xy) * G - 3 + l);
	vec3 d = view_from_linear(at + vec2(step), zo, f.proj_info) - view_from_linear(at, z, f.proj_info);
	float pixel = abs(f.proj_info.x) * z;
	float away = abs(dot(n, d));
	if (away > 0.003 * z + 0.05 * (pixel + abs(zo - z)) || dot(no, n) < 0.8) {
		return false;
	}
	if (away <= 0.2 * pixel) {
		return true;
	}
	// 1 / depth is linear over a flat surface.
	ivec2 a = max(l - step, ivec2(0));
	ivec2 b = min(o + step, ivec2(SIDE - 1));
	float off = 1e9;
	if (a != l && s_z[a.y][a.x] > 0.0 && dot(unpack_unit(s_n[a.y][a.x]), n) >= 0.8) {
		off = abs(1.0 / zo + 1.0 / s_z[a.y][a.x] - 2.0 / z);
	}
	if (b != o && s_z[b.y][b.x] > 0.0 && dot(unpack_unit(s_n[b.y][b.x]), no) >= 0.8) {
		off = min(off, abs(1.0 / z + 1.0 / s_z[b.y][b.x] - 2.0 / zo));
	}
	return off >= 1e9 || off * z * zo <= 0.5 * pixel + 0.25 * abs(zo - z);
}

// The 7 pixels around c that the joined ones through it reach (no further than 3 each way): a bit each.
uint run(uint joins, int c) {
	int up = min(findLSB(~(joins >> uint(c))), 3);
	int down = min(c - 1 - findMSB(~joins & ((1u << uint(c)) - 1u)), 3);
	return ((1u << uint(up + down + 1)) - 1u) << uint(3 - down);
}

void main() {
	ivec2 base = ivec2(gl_WorkGroupID.xy) * G - 3;
	int li = int(gl_LocalInvocationIndex);
	if (li < SIDE + G) {
		s_joined[li] = 0u;
	}
	if (li < 8) {
		s_kinds[li] = 0u;
	}
	// The pixels, LOADS a thread: all read at once (the first light's samples too), then stored.
	int soft = f.shadow_lights.y;
	ivec2 at[LOADS];
	float d[LOADS];
	vec4 nr[LOADS];
	vec2 r[LOADS];
	for (int e = 0; e < LOADS; e++) {
		int k = min(li + G * G * e, SIDE * SIDE - 1);
		at[e] = clamp(base + ivec2(k % SIDE, k / SIDE), ivec2(0), f.sizes.xy - 1);
		d[e] = texelFetch(depth_tex, at[e], 0).r;
		nr[e] = texelFetch(normal_tex, at[e], 0);
		r[e] = soft > 0 ? texelFetch(raw_tex, ivec3(at[e], 0), 0).rg : vec2(0.0);
	}
	for (int e = 0; e < LOADS; e++) {
		int k = li + G * G * e;
		if (k >= SIDE * SIDE) {
			break;
		}
		ivec2 l = ivec2(k % SIDE, k / SIDE);
		float z = 0.0;
		vec3 nrm = vec3(0.0, 0.0, 1.0);
		if (base + l == at[e] && d[e] > 0.0 && !unlit_pixel(nr[e].w)) {
			z = linear_depth(d[e], f.clip.x, f.clip.y);
			nrm = normalize(nr[e].xyz * 2.0 - 1.0);
		}
		s_z[l.y][l.x] = z;
		s_n[l.y][l.x] = pack_unit(nrm);
	}
	bool joins = false; // s_joined is there: once a light needs it
	uint row_same[2];
	uint col_same = 0u;
	ivec2 lp = ivec2(gl_LocalInvocationID.xy) + 3;
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	barrier();
	if (all(lessThan(px, f.sizes.xy))) {
		imageStore(guide_img, px, uvec4(pack_guide(s_z[lp.y][lp.x], unpack_unit(s_n[lp.y][lp.x]))));
	}
	for (int s = 0; s < soft; s++) {
		barrier();
		uint kinds = 0u;
		for (int e = 0; e < LOADS; e++) {
			int k = li + G * G * e;
			if (k < SIDE * SIDE) {
				s_raw[k / SIDE][k % SIDE] = packHalf2x16(r[e]);
				kinds |= s_z[k / SIDE][k % SIDE] <= 0.0 ? 0u : (r[e].y <= 0.0 ? 2u : (r[e].x > 0.0 ? 4u : 1u));
			}
		}
		atomicOr(s_kinds[s], kinds);
		barrier();
		// The next light's, read while this one's are summed.
		if (s + 1 < soft) {
			for (int e = 0; e < LOADS; e++) {
				r[e] = texelFetch(raw_tex, ivec3(at[e], s + 1), 0).rg;
			}
		}
		if (s_kinds[s] < 3u) {
			// Lit all over or facing away all over, as most are: the 49 pixels' as this one's.
			float w = unpackHalf2x16(s_raw[lp.y][lp.x]).y;
			if (all(lessThan(px, f.sizes.xy))) {
				imageStore(sums_img, ivec3(px, s), 49.0 * vec4(w, w, 0.0, w * w));
			}
			continue;
		}
		if (s_kinds[s] == 4u) {
			// Blocked all over: only how far away matters, by the 9 pixels around.
			vec4 sum = vec4(0.0);
			for (int j = 0; j < 9; j++) {
				ivec2 l = lp + ivec2(j % 3 - 1, j / 3 - 1);
				vec2 q = unpackHalf2x16(s_raw[l.y][l.x]);
				sum += abs(s_z[l.y][l.x] - s_z[lp.y][lp.x]) < 0.05 * s_z[lp.y][lp.x] ? q.y * vec4(0.0, 1.0, q.x, q.y) : vec4(0.0);
			}
			if (all(lessThan(px, f.sizes.xy))) {
				imageStore(sums_img, ivec3(px, s), 49.0 / 9.0 * sum);
			}
			continue;
		}
		if (!joins) {
			joins = true;
			for (int k = li; k < (SIDE - 1) * (SIDE + G); k += G * G) {
				bool row = k < (SIDE - 1) * SIDE;
				int m = row ? k : k - (SIDE - 1) * SIDE;
				int along = row ? m % (SIDE - 1) : m / G;
				int line = row ? m / (SIDE - 1) : m % G;
				if (joined(row ? ivec2(along, line) : ivec2(line + 3, along), row ? ivec2(1, 0) : ivec2(0, 1))) {
					atomicOr(s_joined[row ? line : SIDE + line], 1u << uint(along));
				}
			}
			barrier();
			// The rows: two entries a thread (G across, SIDE down).
			for (int e = 0; e < 2; e++) {
				int k = li + G * G * e;
				row_same[e] = k < SIDE * G ? run(s_joined[k / G], k % G + 3) : 0u;
			}
			col_same = run(s_joined[SIDE + lp.x - 3], lp.y);
		}
		for (int e = 0; e < 2; e++) {
			int k = li + G * G * e;
			if (k >= SIDE * G) {
				continue;
			}
			ivec2 l = ivec2(k % G + 3, k / G);
			vec4 sum = vec4(0.0);
			for (int j = 0; j < 7; j++) {
				if ((row_same[e] & (1u << uint(j))) != 0u) {
					vec2 q = unpackHalf2x16(s_raw[l.y][l.x + j - 3]);
					sum += q.y * vec4(q.x == 0.0 ? 1.0 : 0.0, 1.0, q.x, q.y);
				}
			}
			s_row[l.y][k % G] = sum;
		}
		barrier();
		vec4 sum = vec4(0.0);
		for (int j = 0; j < 7; j++) {
			if ((col_same & (1u << uint(j))) != 0u) {
				sum += s_row[lp.y + j - 3][lp.x - 3];
			}
		}
		if (all(lessThan(px, f.sizes.xy))) {
			imageStore(sums_img, ivec3(px, s), sum);
		}
	}
	if (li == 0) {
		uint kinds = 0u;
		for (int s = 0; s < soft; s++) {
			kinds |= s_kinds[s] << uint(3 * s);
		}
		imageStore(kinds_img, ivec2(gl_WorkGroupID.xy), uvec4(kinds));
	}
}
)",
	// PASS_BRIGHT: the bright list's running sums, count and total; and the power under which the next cache pass lists
	// a cell only by chance, so that the list keeps to about half its size.
	R"(
#[compute]
#version 450
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
@COMMON@
@BRIGHT@
shared float partial[1024];

void main() {
	uint i = gl_LocalInvocationIndex;
	uint n = min(bright.appended, BRIGHT_MAX);
	float run[4];
	float s = 0.0;
	for (uint k = 0u; k < 4u; k++) {
		uint e = i * 4u + k;
		s += e < n ? bright.e[e].facing.w : 0.0;
		run[k] = s;
	}
	partial[i] = s;
	barrier();
	for (uint step = 1u; step < 1024u; step <<= 1u) {
		float add = i >= step ? partial[i - step] : 0.0;
		barrier();
		partial[i] += add;
		barrier();
	}
	float before = i > 0u ? partial[i - 1u] : 0.0;
	for (uint k = 0u; k < 4u; k++) {
		uint e = i * 4u + k;
		if (e < n) {
			bright.e[e].sum.x = before + run[k];
		}
	}
	if (i == 0u) {
		// The powers listed add up to about all the sources' (one listed by chance stands for those that weren't).
		bright.count = n;
		bright.total = partial[1023];
		bright.threshold = partial[1023] / float(BRIGHT_MAX / 2u);
		bright.appended = 0u;
	}
}
)",
	// PASS_PT_TRACE: a pixel of each tile of update_fraction pixels, path traced from its surface with rays_per_texel
	// rays against the collision shapes (the tile's pixels take turns, one a frame). A hit's light is read as
	// world_light reads it (last frame's image where it shows, else the radiance cache). A ray in four, by chance, goes
	// to a cell of the bright list. The rays leave the emissives' glow out: their direct light is the traced shadows'
	// (PASS_SHADOW's shared layer). A hit off screen closer than its cell is across traces its own direct light, taking
	// only the bounce from the cells. nee_out: how near what the rays hit is (alpha) and on which side (rgb), for the filter.
	// slope_out: the light's direction (slope_axes).
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2D color_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D light_out; // premultiplied, the share that hit
layout(r8, set = 0, binding = 18) uniform restrict writeonly image2D age_out; // as PASS_PT_HOLD's
layout(rgba16f, set = 0, binding = 19) uniform restrict writeonly image2D nee_out; // as PASS_PT_HOLD's
layout(rgba16f, set = 0, binding = 23) uniform restrict writeonly image2D slope_out;
layout(rg16f, set = 0, binding = 27) uniform restrict writeonly image2D spread_out; // as PASS_PT_HOLD's
layout(set = 0, binding = 21) uniform sampler2D velocity_tex;
layout(push_constant, std430) uniform Params {
	ivec4 pt; // x: the view's frame count, y: update_fraction, z: velocity_tex is valid, w: how much of a pixel's light its
	          // newest trace is, the mean of those before it the rest, in thousandths (0: there is no history)
	ivec4 tile; // xy: the tile's size (0: the pixels of the fresh list instead), zw: the pixel in each tile traced this frame
}
pc;
@FRESH@
#define SCREEN_VELOCITY (pc.pt.z != 0)
#define SHORT_HITS
#define CELLS_FOLLOW_HITS
#define INSIDE_SHAPE
@SCREEN@
@WORLD@
@BRIGHT@

uint rng_state;
float rng() {
	rng_state = hash_u(rng_state);
	return float(rng_state >> 8) / 16777216.0;
}

@BRIGHT_SAMPLE@

// A pixel's rays are shared out over a block of threads (as dispatched: PT_SPLIT): the pass takes as long as its
// slowest thread, and one thread's rays are traced one after the other.
const ivec2 SPLIT = ivec2(4, 2);
const int THREADS = SPLIT.x * SPLIT.y;
const uint LANES = gl_WorkGroupSize.x * gl_WorkGroupSize.y;
shared vec4 part_light[LANES];
shared vec4 part_near[LANES];
shared vec4 part_pos[LANES]; // w: the short hits
shared vec4 part_n[LANES]; // w: glow
shared vec3 part_weight[LANES];
shared vec3 part_bounced[LANES];
// The light's slope and the missed rays' (slope_axes, but along the rays' own two axes), and the cosine rays' directions'
// alone. Summed here, not in registers: those would be kept through every tree walk.
shared vec4 part_slope[LANES];
shared vec2 part_lean[LANES];
shared vec2 part_spread[LANES]; // the rays' brightness summed, and squared (the sky's for the misses)

const vec3 LUM = vec3(0.2126, 0.7152, 0.0722);

// How the light from l (cosine weighted) changes as the surface turns toward each of tb; held back for light along the
// surface, where it grows without limit.
vec2 slope_of(vec3 l, vec3 n, mat2x3 tb) {
	return l * tb / max(dot(l, n), 0.25);
}

uint share_of(int k) { // the lane of this pixel's thread k
	uvec2 at = gl_LocalInvocationID.xy / uvec2(SPLIT) * uvec2(SPLIT) + uvec2(k % SPLIT.x, k / SPLIT.x);
	return at.y * 8u + at.x;
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy) / SPLIT * pc.tile.xy + pc.tile.zw;
	int thread = int(gl_LocalInvocationID.x) % SPLIT.x + int(gl_LocalInvocationID.y) % SPLIT.y * SPLIT.x;
	uint lane = gl_LocalInvocationIndex;
	bool inside = all(lessThan(px, f.sizes.zw));
	if (pc.tile.x == 0) {
		uvec2 at = gl_LocalInvocationID.xy / uvec2(SPLIT);
		uint i = gl_WorkGroupID.x * FRESH_PER_GROUP + at.y * (gl_WorkGroupSize.x / uint(SPLIT.x)) + at.x;
		inside = i < min(fresh.counts.x, uint(fresh.texels.length()));
		uint texel = inside ? fresh.texels[i] : 0u;
		px = ivec2(texel & 0xffffu, texel >> 16u);
	}
	ivec2 fp = frame_pixel(px, f.sizes.zw);
	float depth = inside ? texelFetch(depth_tex, fp, 0).r : 0.0;
	const int RAYS = clamp(int(f.cache.w) / (light_restart() ? max(pc.pt.y, 1) : 1), 1, 128);
	vec3 short_pos = vec3(0.0);
	vec3 short_n = vec3(0.0);
	vec3 short_weight = vec3(0.0);
	float shorts = 0.0;
	vec4 light = vec4(0.0); // a: the cosine rays that missed, until the threads' are added up
	bool traces = false;
	int cosine_rays = RAYS;
	bool glow = false;
	float inv_dist = 0.0; // the rays' mean 1 / hit distance (a miss: 0), for the filter's reach
	vec3 x = vec3(0.0);
	vec3 xn = vec3(0.0, 1.0, 0.0);
	mat2x3 tb = mat2x3(0.0);
	part_slope[lane] = vec4(0.0);
	part_lean[lane] = vec2(0.0);
	part_spread[lane] = vec2(0.0);
	vec3 nearby = vec3(0.0); // their mean direction / hit distance: the side the near hits lie on
	if (depth > 0.0) {
		vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
		vec3 n = surface_normal(depth_tex, fp, depth, p, normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0));
		xn = normalize(mat3(f.view_to_world) * n);
		x = (f.view_to_world * vec4(ray_start(p, n), 1.0)).xyz;
		if (f.counts.x > 0 && !probe_overrides((f.view_to_world * vec4(p, 1.0)).xyz, 1)) {
			// The frame the light sources change, every pixel traces (the held ones hold the old light), with the
			// tile's share of the rays, and reads nothing from last frame's image.
			traces = true;
			stale_image = light_restart();
			glow_sampled = true;
			int own = int(f.reflect.z) > 0 ? emissive_at(x) : -1; // the emissive this pixel lies on
			tb = across(xn);
			// The cosine rays' two angles step along an R2 sequence by ray and a lattice by pixel, searched for the least error
			// after the filter's passes (all pixels, or those a frame traces) and no slow wave passing them, which small
			// openings show as stripes: wherever the filter averages, the rays cover the hemisphere evenly. Chance offsets
			// leave blotches as wide as the filter. The same rays every trace: nothing averages traces over frames, so new
			// ones would only turn a still view's error into crawl.
			uint pixel_hash = hash_u(uint(px.x) | (uint(px.y) << 16u));
			uvec2 lattice = uint(px.x) * uvec2(1174563975u, 560208790u) + uint(px.y) * uvec2(312433451u, 779305283u);
			rng_state = pixel_hash ^ 0x632be5abu ^ hash_u(uint(thread));
			// Not a pixel's only ray: with no cosine ray it can't tell which share of its light the sky gives.
			float bright_share = RAYS > 1 && bright.count > 0u && bright.total > 0.0 && f.cache.z != 0u ? 0.25 : 0.0;
			uint bright_phase = (pixel_hash >> 8u) & 3u; // which of the pixel's rays go to the bright list: every fourth
			const int bright_before = (int(bright_phase) + 3) / 4;
			cosine_rays -= bright_share > 0.0 ? (int(bright_phase) + RAYS + 3) / 4 - bright_before : 0;
			for (int r = thread; r < RAYS; r += THREADS) {
				int nth = bright_share > 0.0 ? r - (int(bright_phase) + r + 3) / 4 + bright_before : r; // of the cosine rays
				vec2 xi = vec2((lattice + uint(nth) * STEP_R2) >> 8u) / 16777216.0;
				float phi = 6.2831853 * xi.y;
				vec3 dir = normalize(tb[0] * (sqrt(xi.x) * cos(phi)) + tb[1] * (sqrt(xi.x) * sin(phi)) + xn * sqrt(1.0 - xi.x));
				int bright_slot = -1;
				if (bright_share > 0.0 && (bright_phase + uint(r)) % 4u == 0u && (!bright_sample(x, dir, bright_slot) || dot(dir, xn) <= 0.0)) {
					continue; // found nothing
				}
				if (bright_slot < 0) {
					part_lean[lane] += slope_of(dir, xn, tb);
				}
				float t = f.ambient.w;
				vec3 hn;
				int hit = trace_from(x, dir, t, hn, own);
				if (hit < 0) {
					if (bright_slot < 0) {
						// Godot's ambient light takes the misses' share: what a planet's fog lets through of it.
						float through;
						vec3 fog = fog_over(x, dir, through) * (float(RAYS) / float(cosine_rays));
						light.rgb += fog;
						light.a += through;
						float sky = dot(background_light(dir) * through + fog, LUM);
						part_spread[lane] += vec2(sky, sky * sky);
						part_slope[lane] += slope_of(dir, xn, tb).xyxy * vec2(dot(fog, LUM), through).xxyy;
					}
					continue;
				}
				vec3 h = x + dir * t;
				inv_dist += 1.0 / max(t, 0.05);
				nearby += dir / max(t, 0.05);
				float w = ray_weight(x, dir, xn, bright_share, h, hn, bright_slot);
				if (w > 0.0 && dot(hn, dir) <= 0.0) { // else into the shape it starts in (the floor a capsule stands in): dark
					short_hit = t < 0.25 * float(1u << cache_level(h));
					short_lit = false;
					vec3 seen = world_light(h, hn, hit, depth_tex, color_tex, true, false, false);
					glow = glow || (hit_glow && seen != vec3(0.0));
					if (short_lit) {
						shorts += 1.0;
						if (rng() * shorts < 1.0) {
							short_pos = h;
							short_n = hn;
							short_weight = short_albedo * w;
						}
					}
					light.rgb += seen * w;
					float y = dot(seen, LUM) * w;
					part_spread[lane] += vec2(y, y * y);
					part_slope[lane].xy += slope_of(dir, xn, tb) * (dot(seen, LUM) * w);
				}
			}
		}
	}
	part_light[lane] = light;
	part_near[lane] = vec4(nearby, inv_dist);
	part_pos[lane] = vec4(short_pos, shorts);
	part_n[lane] = vec4(short_n, glow ? 1.0 : 0.0);
	part_weight[lane] = short_weight;
	barrier();
	light = vec4(0.0);
	vec4 near = vec4(0.0);
	vec4 slope = vec4(0.0);
	vec2 rays_lean = vec2(0.0);
	vec2 spread = vec2(0.0);
	shorts = 0.0;
	glow = false;
	rng_state = hash_u(uint(px.x) | (uint(px.y) << 16u)) ^ 0x3c6ef372u; // the same for all its threads
	for (int k = 0; k < THREADS; k++) {
		shorts += part_pos[share_of(k)].w;
	}
	// The short hits' sky light: a ray each for the threads but the first, at hits spread evenly over them all.
	const float SKY_RAYS = float(THREADS - 1);
	float nth_short = thread > 0 ? (float(thread - 1) + rng()) / SKY_RAYS * shorts : -1.0;
	shorts = 0.0;
	for (int k = 0; k < THREADS; k++) {
		uint at = share_of(k);
		light += part_light[at];
		near += part_near[at];
		slope += part_slope[at];
		rays_lean += part_lean[at];
		spread += part_spread[at];
		glow = glow || part_n[at].w > 0.0;
		// One of the short hits, by chance, takes the emissives' light for all.
		float before = shorts;
		shorts += part_pos[at].w;
		if (part_pos[at].w > 0.0 && (thread == 0 ? rng() * shorts < part_pos[at].w : nth_short >= before)) {
			short_pos = part_pos[at].xyz;
			short_n = part_n[at].xyz;
			short_weight = part_weight[at];
		}
	}
	light.rgb /= float(RAYS);
	// The share that hit: by the misses, not the hits' weights, whose sum strays from 1 even in a closed room.
	light.a = traces ? 1.0 - light.a / float(max(cosine_rays, 1)) : 0.0;
	near /= float(RAYS);
	// Even light has no slope, but the few rays lean to a side: that much of their mean light is taken out. The hit
	// share's is the misses' turned round: none in a closed room, whatever the rays.
	rays_lean /= float(max(cosine_rays, 1));
	slope.xy = slope.xy / float(RAYS) - rays_lean * dot(light.rgb, LUM);
	slope.zw = -slope.zw / float(max(cosine_rays, 1));
	// For a short hit, as a bounce: the emissives' light (all of them, lit as lights too: no shading of Godot's there) and
	// the sky's, a thread for the first, the others for the second.
	vec3 bounced = vec3(0.0);
	if (shorts > 0.0) {
		rng_state ^= hash_u(uint(thread) + 1u);
		int emissives = int(f.reflect.z);
		vec3 d; // to the light
		float reach = 0.0;
		vec3 carried;
		if (thread == 0 && emissives > 0) {
			int i;
			float dist;
			carried = emissive_candidate(short_pos, short_n, vec2(rng(), rng()), rng(), 0, emissives, i, d, dist);
			if (dist > 0.0) {
				reach = emissive_reach(short_pos, d, dist, i);
				carried = emissive_clamped(carried);
			}
		} else if (thread > 0) {
			mat2x3 sb = across(short_n);
			float u = (float(thread - 1) + rng()) / SKY_RAYS;
			float phi = 6.2831853 * rng();
			d = normalize(sb[0] * (sqrt(u) * cos(phi)) + sb[1] * (sqrt(u) * sin(phi)) + short_n * sqrt(max(0.0, 1.0 - u)));
			reach = scene_exit(short_pos, d);
			carried = background_from(short_pos, d) / SKY_RAYS;
		}
		if (reach > 0.0 && arrives(short_pos, short_n, d, reach)) {
			bounced = carried * short_weight * (shorts / float(RAYS));
		}
	}
	part_bounced[lane] = bounced;
	barrier();
	if (thread != 0 || !inside) {
		return;
	}
	bounced = vec3(0.0);
	for (int k = 0; k < THREADS; k++) {
		bounced += part_bounced[share_of(k)];
	}
	light.rgb += bounced;
	if (shorts > 0.0) {
		slope.xy += slope_of(normalize(short_pos - x), xn, tb) * dot(bounced, LUM);
	}
	mat2x3 axes = slope_axes(xn);
	slope = vec4((tb * slope.xy) * axes, (tb * slope.zw) * axes);
	if (any(isnan(light)) || any(isinf(light)) || any(isnan(slope)) || any(isinf(slope))) {
		light = vec4(0.0);
		slope = vec4(0.0);
	}
	imageStore(slope_out, px, slope);
	imageStore(light_out, px, round_hits(light));
	imageStore(nee_out, px, near);
	imageStore(spread_out, px, vec4(min(vec2(spread.x, sqrt(spread.y * float(RAYS))) / float(RAYS), vec2(65000.0)), 0.0, 0.0));
	imageStore(age_out, px, vec4(glow ? 128.0 / 255.0 : 0.0));
}
)",
	// PASS_CAP: each pixel's light per hit at most CAP_TIMES the mean of its 8 neighbors' on its surface: a pixel whose
	// rays found a small bright spot can't flash out of what's around it. A window that only one pixel in a few finds is no
	// such spot: capped, a room it lights gets darker the fewer the rays. Not one whose rays saw an emitter's glow. Also
	// writes the guide for the spatial filter (PASS_ATROUS), and turns the slopes' axes to view space, as the guide's
	// normals.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2D light_tex;
layout(rgba32f, set = 0, binding = 3) uniform restrict writeonly image2D light_out;
layout(set = 0, binding = 4) uniform sampler2D age_tex; // 128 and up: the light took an emitter's glow
layout(set = 0, binding = 5) uniform sampler2D nee_tex; // as PASS_PT_HOLD's
layout(set = 0, binding = 27) uniform sampler2D spread_tex; // as PASS_PT_HOLD's
layout(set = 0, binding = 28) uniform sampler2D surface_tex; // PASS_PT_HOLD's surface_out
layout(rgba16f, set = 0, binding = 6) uniform restrict writeonly image2D guide_out; // depth, normal, reach
layout(set = 0, binding = 7) uniform sampler2D older_tex; // the trace before (a < 0: none)
layout(set = 0, binding = 8) uniform sampler2D slope_tex;
layout(set = 0, binding = 10) uniform sampler2D older_slope_tex;
layout(rgba16f, set = 0, binding = 11) uniform restrict writeonly image2D slope_out;
layout(push_constant, std430) uniform Params {
	ivec4 cap; // x: the filter's reach per meter of hit distance, in thousandths; y: update_fraction; z: PASS_PT_TRACE's pt.w
}
pc;

const vec3 LUM = vec3(0.2126, 0.7152, 0.0722);
const float NOISE = 0.1; // of the light
const float WIDEST = 8.0; // texels: the filter's passes go no further

// A pixel's light, faded from its trace before to its latest over the frames the latest is held: each trace swaps in
// gradually instead of at once (a still view averages the last update_fraction frames' light).
vec4 light_at(ivec2 q, out float r_latest) {
	vec4 c = texelFetch(light_tex, q, 0);
	float a = round(texelFetch(age_tex, q, 0).r * 255.0);
	vec4 o = texelFetch(older_tex, q, 0);
	r_latest = 1.0;
	if (a >= 255.0 || o.a < 0.0) {
		return c;
	}
	r_latest = float(pc.cap.z) / 1000.0 * min((mod(a, 128.0) + 1.0) / float(max(pc.cap.y, 1)), 1.0);
	return mix(o, c, r_latest);
}

vec4 light_at(ivec2 q) {
	float latest;
	return light_at(q, latest);
}

// What a pixel's light is compared by: what its rays brought back per hit (-1: none hit), so a pixel whose few hits
// are all its light (most of its rays left the scene) isn't taken for a bright spot.
float brightness(vec4 c) {
	return c.a > 1e-3 ? dot(c.rgb, LUM) / c.a : -1.0;
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.zw))) {
		return;
	}
	float latest;
	vec4 light = light_at(px, latest);
	vec4 slope = mix(texelFetch(older_slope_tex, px, 0), texelFetch(slope_tex, px, 0), latest);
	ivec2 fp = frame_pixel(px, f.sizes.zw);
	float depth = texelFetch(depth_tex, fp, 0).r;
	// An emitter seen straight is light, however few of the pixels around saw it (a penumbra); only a bounce is capped.
	float age = round(texelFetch(age_tex, px, 0).r * 255.0);
	bool test = depth > 0.0 && (age < 128.0 || age >= 255.0);
	if (test) {
		// Most aren't above three times the mean around, and skip the surface tests.
		float around = 0.0;
		float lit = 0.0;
		for (int k = 0; k < 9; k++) {
			float y = k == 4 ? -1.0 : brightness(light_at(clamp(px + ivec2(k % 3 - 1, k / 3 - 1), ivec2(0), f.sizes.zw - 1)));
			around += max(y, 0.0);
			lit += y >= 0.0 ? 1.0 : 0.0;
		}
		test = brightness(light) > 3.0 * around / max(lit, 1.0);
	}
	if (test) {
		// The fewer the rays, the more a lone hit stands out: 32 times at 16 rays.
		float CAP_TIMES = 32.0 * max(sqrt(16.0 / f.cache.w), 1.0);
		vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
		vec3 n = surface_normal(depth_tex, fp, depth, p, normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0));
		float tolerance = 0.02 + 0.01 * -p.z;
		int count = 0;
		float sum = 0.0;
		for (int k = 0; k < 9; k++) {
			ivec2 q = px + ivec2(k % 3 - 1, k / 3 - 1);
			if (k == 4 || any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, f.sizes.zw))) {
				continue;
			}
			ivec2 qp = frame_pixel(q, f.sizes.zw);
			float qd = texelFetch(depth_tex, qp, 0).r;
			if (qd <= 0.0) {
				continue;
			}
			vec3 qv = view_from_pixel(vec2(qp), qd, f.proj_info, f.clip.x, f.clip.y);
			vec3 qn = surface_normal(depth_tex, qp, qd, qv, normalize(texelFetch(normal_tex, qp, 0).xyz * 2.0 - 1.0));
			float y = brightness(light_at(q));
			if (abs(dot(n, qv - p)) < tolerance && dot(n, qn) > 0.9 && y >= 0.0) {
				count++;
				sum += y;
			}
		}
		if (count >= 3) {
			float cap = CAP_TIMES * sum / float(count);
			float own = brightness(light);
			if (own > cap) {
				light.rgb *= cap / own;
				slope.xy *= cap / own;
			}
		}
	}
	// The filter's guide; a pixel without light yet has reach -1 (-0 when the reach is 0 wouldn't read as negative).
	vec4 nee = texelFetch(nee_tex, px, 0);
	vec3 gp = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	vec3 gn = surface_normal(depth_tex, fp, depth, gp, normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0));
	float reach = float(pc.cap.x) / 1000.0 * min(1.0 / max(nee.a, 0.02), 50.0);
	// Light few rays carry (a window far off in a dark room) needs more of them averaged than its near hits' reach takes
	// in: as far as brings the noise down to NOISE, by how unevenly the rays around share the light.
	float texel = abs(f.proj_info.x) * -gp.z * float(f.sizes.x / f.sizes.z);
	if (depth > 0.0 && reach < WIDEST * texel) {
		vec3 xn = mat3(f.view_to_world) * gn;
		vec2 pool = vec2(0.0); // the means, the mean squares
		float count = 0.0;
		for (int k = 0; k < 25; k++) {
			ivec2 q = px + ivec2(k % 5 - 2, k / 5 - 2) * 2;
			if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, f.sizes.zw))) {
				continue;
			}
			vec2 dn = texelFetch(surface_tex, q, 0).rg;
			if (dn.y < 1.0 || dot(unpack_normal(dn.y), xn) < 0.9 || abs(dot(gn, view_from_linear(vec2(frame_pixel(q, f.sizes.zw)), dn.x, f.proj_info) - gp)) > 0.02 + 0.01 * dn.x) {
				continue;
			}
			vec2 m = texelFetch(spread_tex, q, 0).rg;
			pool += vec2(m.x, m.y * m.y);
			count += m.y > 0.0 ? 1.0 : 0.0;
		}
		if (pool.x > 0.0) {
			float noise = sqrt(max(pool.y * count / (pool.x * pool.x) - 1.0, 0.0) / f.cache.w); // a texel's
			// A Gaussian of width w averages 4 pi w^2 texels.
			reach = max(reach, min(noise / NOISE * 0.282, WIDEST) * texel);
		}
	}
	imageStore(guide_out, px, depth > 0.0 ? vec4(-gp.z, oct_encode(gn), age >= 255.0 ? -1.0 : reach) : vec4(0.0));
	imageStore(light_out, px, age >= 255.0 ? vec4(0.0, 0.0, 0.0, -1.0) : light); // a < 0: none yet
	mat2x3 was = slope_axes(normalize(mat3(f.view_to_world) * gn));
	mat2x3 axes = mat3(f.view_to_world) * slope_axes(gn);
	imageStore(slope_out, px, depth > 0.0 ? vec4((was * slope.xy) * axes, (was * slope.zw) * axes) : vec4(0.0));
}
)",
	// PASS_PT_HOLD: each pixel not traced this frame keeps the light of a recent trace, from where its surface
	// was last frame (a moving body's by the motion vectors), under update_fraction frames old; with none (a surface just
	// uncovered), it has none and the spatial filter fills it from around. Every pixel also carries the trace before
	// (older_out), which PASS_CAP fades from.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D light_out;
layout(rg32f, set = 0, binding = 4) uniform restrict writeonly image2D surface_out; // linear depth (0: none), normal (packed)
layout(r8, set = 0, binding = 5) uniform restrict writeonly image2D age_out; // frames since traced / 255 (1: no light), +128 with an emitter's glow
layout(rgba16f, set = 0, binding = 6) uniform restrict writeonly image2D nee_out; // rgb: the rays' mean direction / hit distance (world), a: their mean 1 / hit distance
layout(set = 0, binding = 7) uniform sampler2D prev_light;
layout(set = 0, binding = 11) uniform sampler2D prev_nee;
// The rays' mean brightness and the root of their mean squared: the further apart, the fewer of them carry the light.
layout(set = 0, binding = 27) uniform sampler2D prev_spread;
layout(rg16f, set = 0, binding = 28) uniform restrict writeonly image2D spread_out;
layout(set = 0, binding = 8) uniform sampler2D prev_surface;
layout(set = 0, binding = 10) uniform sampler2D prev_age;
layout(set = 0, binding = 12) uniform sampler2D velocity_tex;
layout(set = 0, binding = 13) uniform sampler2D prev_older;
layout(rgba16f, set = 0, binding = 14) uniform restrict writeonly image2D older_out; // a < 0: none
// The light's direction (slope_axes) and the older light's.
layout(set = 0, binding = 15) uniform sampler2D prev_slope;
layout(set = 0, binding = 16) uniform sampler2D prev_older_slope;
layout(rgba16f, set = 0, binding = 17) uniform restrict writeonly image2D slope_out;
layout(rgba16f, set = 0, binding = 18) uniform restrict writeonly image2D older_slope_out;
@FRESH@
layout(set = 0, binding = 25, std430) restrict readonly buffer FreshBefore { // last frame's, its head
	uvec4 groups;
	uvec4 counts;
}
fresh_before;
layout(push_constant, std430) uniform Params {
	ivec4 pt; // as PASS_PT_TRACE's
	ivec4 tile;
}
pc;

// A texel without light whose turn it isn't: PASS_PT_TRACE's second dispatch traces it, or as many as the list holds,
// spread evenly over them (by how many there were last frame).
void list_fresh(ivec2 px) {
	atomicAdd(fresh.counts.y, 1u);
	float spread = fract(dot(vec2(px), vec2(0.7548776662, 0.5698402910)) + float(pc.pt.x & 1023) * 0.6180339887);
	if (spread * float(fresh_before.counts.y) < 1.2 * float(fresh.texels.length())) {
		uint i = atomicAdd(fresh.counts.x, 1u);
		if (i < uint(fresh.texels.length())) {
			fresh.texels[i] = uint(px.x) | (uint(px.y) << 16u);
			atomicMax(fresh.groups.x, i / FRESH_PER_GROUP + 1u);
		}
	}
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.zw))) {
		return;
	}
	bool traced = all(equal(px % pc.tile.xy, pc.tile.zw)); // PASS_PT_TRACE writes its light
	ivec2 fp = frame_pixel(px, f.sizes.zw);
	float depth = texelFetch(depth_tex, fp, 0).r;
	if (depth <= 0.0) {
		imageStore(surface_out, px, vec4(0.0));
		imageStore(older_out, px, vec4(0.0, 0.0, 0.0, -1.0));
		imageStore(older_slope_out, px, vec4(0.0));
		if (!traced) {
			imageStore(light_out, px, vec4(0.0));
			imageStore(slope_out, px, vec4(0.0));
			imageStore(nee_out, px, vec4(0.0));
			imageStore(spread_out, px, vec4(0.0));
			imageStore(age_out, px, vec4(1.0));
		}
		return;
	}
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	vec3 n = surface_normal(depth_tex, fp, depth, p, normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0));
	vec3 surface = (f.view_to_world * vec4(p, 1.0)).xyz;
	vec3 xn = normalize(mat3(f.view_to_world) * n);
	imageStore(surface_out, px, vec4(-p.z, pack_normal(xn), 0.0, 0.0));
	vec4 light = vec4(0.0);
	vec4 nee = vec4(0.0);
	vec2 spread = vec2(0.0);
	vec4 slope = vec4(0.0);
	vec4 older_slope = vec4(0.0);
	vec4 older = vec4(0.0, 0.0, 0.0, -1.0);
	float age = 255.0;
	float glow = 0.0;
	// A traced pixel keeps the light it held as its trace before: up to update_fraction frames old.
	float oldest = float(max(pc.pt.y, 1)) - (traced ? 0.0 : 1.0);
	float share = float(pc.pt.w) / 1000.0;
	if (pc.pt.w != 0 && !(traced && light_restart())) {
		float expected;
		vec2 pp = prev_pixel(p, expected);
		float slack = 0.0;
		if (pc.pt.z != 0) {
			pp = vec2(fp) + 0.5 + texelFetch(velocity_tex, fp, 0).xy * vec2(f.sizes.xy); // moving bodies too
			slack = mover_step(surface);
		}
		if (on_screen(pp)) {
			// The four pixels around where it was that held this surface and a light young enough to keep, weighted
			// bilinearly (the age is the nearest's). The nearest alone re-picks the held samples every frame the view moves,
			// which crawls, and can miss its tile's turn every frame and age out.
			vec2 tc = texel_at(pp - 0.5, f.sizes.zw);
			ivec2 base = ivec2(floor(tc));
			vec2 fr = tc - vec2(base);
			float nearest = -1.0;
			vec4 light_sum = vec4(0.0);
			vec4 nee_sum = vec4(0.0);
			vec2 spread_sum = vec2(0.0);
			vec4 older_sum = vec4(0.0);
			vec4 slope_sum = vec4(0.0);
			vec4 older_slope_sum = vec4(0.0);
			float weights = 0.0;
			float older_weights = 0.0;
			for (int k = 0; k < 4; k++) {
				ivec2 o = ivec2(k & 1, k >> 1);
				ivec2 t = base + o;
				float w = (o.x == 1 ? fr.x : 1.0 - fr.x) * (o.y == 1 ? fr.y : 1.0 - fr.y);
				if (w <= 0.0 || any(lessThan(t, ivec2(0))) || any(greaterThanEqual(t, f.sizes.zw))) {
					continue;
				}
				float was = round(texelFetch(prev_age, t, 0).r * 255.0);
				vec2 dn = texelFetch(prev_surface, t, 0).rg;
				if (was >= 255.0 || mod(was, 128.0) + 1.0 > oldest || dn.y < 1.0 || dot(unpack_normal(dn.y), xn) < 0.9 || !on_history_plane(t, dn.x, surface, xn, slack)) {
					continue;
				}
				vec4 lt = texelFetch(prev_light, t, 0);
				vec4 ot = texelFetch(prev_older, t, 0);
				vec4 ls = texelFetch(prev_slope, t, 0);
				vec4 os = traced ? mix(texelFetch(prev_older_slope, t, 0), ls, ot.a >= 0.0 ? share : 1.0) : texelFetch(prev_older_slope, t, 0);
				slope_sum += ls * w;
				if (traced && ot.a >= 0.0) {
					// All the way once close: half floats would hold a closed room's hit share just short of 1.
					ot = vec4(mix(ot.rgb, lt.rgb, share), abs(lt.a - ot.a) < 0.004 ? lt.a : mix(ot.a, lt.a, share));
				} else if (traced) {
					ot = lt;
				}
				light_sum += lt * w;
				nee_sum += texelFetch(prev_nee, t, 0) * w;
				spread_sum += texelFetch(prev_spread, t, 0).rg * w;
				weights += w;
				if (ot.a >= 0.0) {
					older_sum += ot * w;
					older_slope_sum += os * w;
					older_weights += w;
				}
				if (w > nearest) {
					nearest = w;
					glow = was >= 128.0 ? 128.0 : 0.0;
					age = was - glow + 1.0;
				}
			}
			if (weights > 0.0) {
				slope = slope_sum / weights;
				slope.xy *= f.exposed.x;
				light = light_sum / weights;
				light.rgb *= f.exposed.x;
				nee = nee_sum / weights;
				spread = spread_sum / weights * f.exposed.x;
			}
			// Near a body that moved lately the light changes: no fading from the trace before there (it would trail).
			if (older_weights > 0.0 && mover_step(surface) <= 0.0) {
				older_slope = older_slope_sum / older_weights;
				older_slope.xy *= f.exposed.x;
				older = older_sum / older_weights;
				older.rgb *= f.exposed.x;
			}
		}
	}
	imageStore(older_out, px, round_hits(older));
	imageStore(older_slope_out, px, older_slope);
	if (traced) {
		return;
	}
	imageStore(light_out, px, round_hits(light));
	imageStore(slope_out, px, slope);
	imageStore(nee_out, px, nee);
	imageStore(spread_out, px, vec4(spread, 0.0, 0.0));
	imageStore(age_out, px, vec4((age + glow) / 255.0));
	if (age >= 255.0) {
		list_fresh(px);
	}
}
)",
	// PASS_VOLUME: the GI volume the transparent surfaces and the volumetric fog take (RenderSceneBuffersRD::gi_volume):
	// probes on nested grids around the camera, each level's spacing four times the last's, lattice point c at
	// (c + 0.5) x spacing (off the planes the floors are often on). Each probe's rays a frame, over the sphere, take what
	// world_light gives (the sky past the scene), plus the emissives' light from a point picked on one of them, into its
	// running means: the light arriving, and its luminance's direction. One inside a shape (a ray back toward it from along one of its rays meets a surface) is left out. A
	// level's probes take their rays every few frames (the coarser, the fewer), a workgroup at a time, and a shadow ray
	// to each of the first four lights with traced shadows (their running share of the light reaching the probe). Its reach
	// along each axis, up to a spacing (a ray an update, all six while it's new), lets those taking the volume leave out
	// probes behind a wall; how far its light comes from (no farther than it sees along the light's mean direction).
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2D color_tex;
layout(set = 0, binding = 21) uniform sampler2D velocity_tex;
// The probes' light, here and in the images, is at an exposure of 1: they take turns, and it may change between.
struct Probe {
	vec4 light; // rgb: the mean light arriving over its last whole cycle of rays, a: 1 once it has one
	vec4 direction; // xyz: 3 x the mean of the light's luminance times its direction (that cycle), w: the share of tests finding it inside
	ivec4 at; // xyz: the lattice point it's for, w: 0 until it is, then bit 30 set and its reach (bits 5a: axis a's)
	vec4 shadow; // the share of each traced light's light reaching it (pc.lights)
};
layout(std430, set = 0, binding = 30) restrict buffer Probes {
	Probe p[];
}
probes;
// Read on a probe's turn only (apart: the probes read every frame stay compact).
struct ProbePast {
	vec4 light_before; // rgb: light, over the cycle before (before its first: what it gave before, a: the rays that counts for)
	vec4 direction_before; // xyz: direction, over the cycle before (likewise); w: its rays' mean luminance (recent ones)
	vec4 light_older; // rgb: light, over the cycle before that
	vec4 direction_older; // xyz: likewise; w: their mean luminance times the distance it came from
	vec4 sum; // rgb: this cycle's rays' light summed, a: how many
	vec4 toward; // xyz: their luminance times their direction summed
};
layout(std430, set = 0, binding = 29) restrict buffer ProbesPast {
	ProbePast p[];
}
pasts;
layout(rgba16f, set = 0, binding = 31) uniform restrict writeonly image3D light0;
layout(rgba16f, set = 0, binding = 32) uniform restrict writeonly image3D light1;
layout(rgba16f, set = 0, binding = 33) uniform restrict writeonly image3D light2;
layout(rgba16f, set = 0, binding = 34) uniform restrict writeonly image3D direction0;
layout(rgba16f, set = 0, binding = 35) uniform restrict writeonly image3D direction1;
layout(rgba16f, set = 0, binding = 36) uniform restrict writeonly image3D direction2;
layout(rgba8, set = 0, binding = 37) uniform restrict writeonly image3D shadow0;
layout(rgba8, set = 0, binding = 38) uniform restrict writeonly image3D shadow1;
layout(rgba8, set = 0, binding = 39) uniform restrict writeonly image3D shadow2;
// Per probe, how far it sees along each axis, in 31sts of a spacing (a spacing: no wall): rgb: x, y, z, each + as the
// low 5 bits and - as the next 5.
layout(rgba16f, set = 0, binding = 40) uniform restrict writeonly image3D reach0;
layout(rgba16f, set = 0, binding = 41) uniform restrict writeonly image3D reach1;
layout(rgba16f, set = 0, binding = 42) uniform restrict writeonly image3D reach2;
layout(push_constant, std430) uniform Params {
	ivec4 base[3]; // each level's first lattice point; w: the frames between its probes' rays
	vec4 spacing; // xyz: each level's
	ivec4 screen; // x: velocity_tex is valid, y: rays a probe takes at a time
	ivec4 lights; // the traced shadow layers of the scene's lights: x the first, y past the last (a channel each, to 4)
}
pc;
#define SCREEN_VELOCITY (pc.screen.x != 0)
@SCREEN@
@WORLD@
@BRIGHT@

const ivec3 VOLUME_SIZE = ivec3(32, 16, 32); // PhysXGIView::VOLUME_SIZE
const uint VOLUME_CYCLE = 32u; // the turns of a probe's cycle

// What a probe gives and the rays that's from. Until its first whole cycle, the rays since over what it gave before;
// then the mean of its last two cycles, blended to from the two before over this cycle: no ray jolts it.
float probe_light(Probe p, ProbePast q, uint cycle, out vec3 r_light, out vec3 r_direction) {
	if (p.light.a > 0.0) {
		float phase = float((cycle + 1u) % VOLUME_CYCLE) / float(VOLUME_CYCLE);
		r_light = 0.5 * (q.light_before.rgb + mix(q.light_older.rgb, p.light.rgb, phase));
		r_direction = 0.5 * (q.direction_before.xyz + mix(q.direction_older.xyz, p.direction.xyz, phase));
		return 2.0 * float(VOLUME_CYCLE) * float(pc.screen.y);
	}
	float seen = q.light_before.a + q.sum.a;
	r_light = (q.light_before.rgb * q.light_before.a + q.sum.rgb) / max(seen, 1e-6);
	r_direction = (q.direction_before.xyz * q.light_before.a + 3.0 * q.toward.xyz) / max(seen, 1e-6);
	return seen;
}

void main() {
	uint index = gl_GlobalInvocationID.y * 512u + gl_GlobalInvocationID.x;
	uint per_level = uint(VOLUME_SIZE.x * VOLUME_SIZE.y * VOLUME_SIZE.z);
	int level = int(index / per_level);
	if (level >= 3) {
		return;
	}
	uint i = index % per_level;
	ivec3 t = ivec3(int(i % uint(VOLUME_SIZE.x)), int((i / uint(VOLUME_SIZE.x)) % uint(VOLUME_SIZE.y)), int(i / uint(VOLUME_SIZE.x * VOLUME_SIZE.y)));
	// The lattice point texel t holds: the one in the grid that is t mod the size.
	ivec3 base = pc.base[level].xyz;
	ivec3 r = t - base;
	ivec3 c = base + r - VOLUME_SIZE * ivec3(floor(vec3(r) / vec3(VOLUME_SIZE)));
	float s = pc.spacing[level];
	vec3 x = (vec3(c) + 0.5) * s;

	ivec4 at = probes.p[index].at;
	bool fresh = at.w == 0 || at.xyz != c;
	uint period = uint(max(pc.base[level].w, 1));
	if ((gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x + f.cache.x) % period != 0u) {
		// Not its turn: only a probe the grid just moved onto starts over (no light until its rays come).
		if (fresh) {
			probes.p[index] = Probe(vec4(0.0), vec4(0.0), ivec4(c, 1 << 30), vec4(1.0));
			pasts.p[index] = ProbePast(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
			if (level == 0) {
				imageStore(light0, t, vec4(0.0));
				imageStore(direction0, t, vec4(0.0));
				imageStore(shadow0, t, vec4(0.0));
				imageStore(reach0, t, vec4(0.0));
			} else if (level == 1) {
				imageStore(light1, t, vec4(0.0));
				imageStore(direction1, t, vec4(0.0));
				imageStore(shadow1, t, vec4(0.0));
				imageStore(reach1, t, vec4(0.0));
			} else {
				imageStore(light2, t, vec4(0.0));
				imageStore(direction2, t, vec4(0.0));
				imageStore(shadow2, t, vec4(0.0));
				imageStore(reach2, t, vec4(0.0));
			}
		}
		return;
	}
	stale_image = stale_cells = light_restart();
	int rays = pc.screen.y;
	uint cycle = (f.cache.x / period) % VOLUME_CYCLE;
	// For a while after the light sources change, it starts over each turn from what it gave, counting for a few rays: a
	// mean over its last few turns (as the cache's cells).
	bool restart = f.reflect.w < 60.0 && !fresh;
	// The rays its light is from (as probe_light), read alone: the probe is read after its rays (fewer registers for them).
	float had_rays = 0.0;
	if (!fresh) {
		had_rays = probes.p[index].light.a > 0.0 ? 2.0 * float(VOLUME_CYCLE) * float(rays) : pasts.p[index].light_before.a + pasts.p[index].sum.a;
		had_rays = restart ? min(had_rays, 3.0 * float(rays)) : had_rays;
	}
	// The inside test while it's new, then now and then (what's around may move).
	bool test_inside = fresh || had_rays < 8.0 || (f.cache.x / period + i) % 16u == 0u;
	vec3 sum = vec3(0.0);
	vec3 toward = vec3(0.0);
	float far_sum = 0.0;
	float inside = 0.0;
	uint h = hash_u(index ^ 0x9e3779b9u);
	// With emissives in the scene, each ray also takes their light from a point picked on one of them.
	bool sample_emissives = f.reflect.z > 0.0;
	glow_sampled = sample_emissives;
	for (int k = 0; k < rays; k++) {
		// Over the sphere, low-discrepancy over frames.
		uint n = (f.cache.x / period) * uint(rays) + uint(k);
		vec2 turn = sequence(n, STEP_R2);
		float u = fract(float(h & 0xffffu) / 65536.0 + turn.x);
		float phi = 6.2831853 * fract(float(h >> 16u) / 65536.0 + turn.y);
		float z = 1.0 - 2.0 * u;
		float across = sqrt(max(0.0, 1.0 - z * z));
		vec3 d = vec3(across * cos(phi), across * sin(phi), z);
		float far = f.ambient.w;
		vec3 wn;
		int hit = trace_world(x, d, far, wn);
		vec3 light = vec3(0.0);
		if (hit >= 0 && dot(wn, d) < 0.0) {
			light = world_light(x + d * far, wn, hit, depth_tex, color_tex, false, !sample_emissives, false);
		} else if (hit < 0) {
			if (sees_sky(x, d, f.ambient.w)) {
				light = background_from(x, d);
			}
		}
		if (k == 0 && test_inside) {
			// Inside a shape a ray starts in finds nothing of that shape; coming back from past it, it does.
			float back = 0.5 * (hit >= 0 ? far : f.ambient.w);
			inside = hit >= 0 && dot(wn, d) >= 0.0 ? 1.0 : (blocked(x + d * back, -d, back * 0.999) ? 1.0 : 0.0);
		}
		float luminance = dot(light, vec3(0.2126, 0.7152, 0.0722));
		vec3 toward_k = luminance * d;
		float from_far = luminance * (hit >= 0 ? far : f.ambient.w);
		if (sample_emissives) {
			// As a surface takes it (their glow isn't counted where the rays hit them): a quarter of what a surface facing
			// the point gets, as the mean over the sphere.
			uint he = hash_u(h ^ 0x68bc21ebu);
			vec2 xi = fract(vec2(float(he & 0xffffu), float(he >> 16u)) / 65536.0 + turn);
			float pick = fract(float(hash_u(he ^ 0x2c1b3c6du) & 0xffffu) / 65536.0 + sequence(n, STEP_G));
			int ei;
			vec3 el;
			float ed;
			vec3 e = 0.25 * emissive_candidate(x, vec3(0.0), xi, pick, 0, int(f.reflect.z), ei, el, ed);
			if (ed > 0.0 && !emissive_blocked(x, vec3(0.0), el, ed, ei)) {
				float le = dot(e, vec3(0.2126, 0.7152, 0.0722));
				light += e;
				toward_k += le * el;
				from_far += le * ed;
			}
		}
		sum += light;
		toward += toward_k;
		far_sum += from_far;
	}
	sum /= f.sun_color.w;
	toward /= f.sun_color.w;
	far_sum /= f.sun_color.w;
	// Its traced lights' shares and its reach, also traced before the probe is read.
	vec4 shadow = fresh ? vec4(1.0) : probes.p[index].shadow;
	uint reach = fresh ? 0u : uint(at.w) & 0x3fffffffu;
	float along = f.ambient.w;
	if (rays > 0) {
		float blend = float(rays) / min(had_rays + float(rays), float(VOLUME_CYCLE * uint(rays)));
		for (int k = 0; k < 4 && pc.lights.x + k < pc.lights.y; k++) {
			// A point on the light, a different one each time.
			vec2 xi = fract(vec2(float(h & 0xffffu), float(h >> 16u)) / 65536.0 + sequence(f.cache.x / period, STEP_R2) + float(k) * vec2(0.27930474, 0.21084091));
			shadow[k] = mix(shadow[k], light_reaches(x, pc.lights.x + k, xi), max(blend, 0.125));
		}
		bool all_axes = fresh || had_rays == 0.0;
		// Then (a 6) along its light's mean direction.
		vec3 mean_direction = fresh ? vec3(0.0) : probes.p[index].direction.xyz;
		for (uint a = 0u; a < 7u; a++) {
			if (a < 6u ? !all_axes && a != (f.cache.x / period + i) % 6u : dot(mean_direction, mean_direction) < 1e-12) {
				continue;
			}
			vec3 d = vec3(0.0);
			d[min(a >> 1u, 2u)] = (a & 1u) == 0u ? 1.0 : -1.0;
			d = a < 6u ? d : normalize(mean_direction);
			float far = a < 6u ? s : f.ambient.w;
			vec3 wn;
			bool hit = trace_world(x, d, far, wn) >= 0;
			if (a == 6u) {
				along = hit ? far : f.ambient.w;
				continue;
			}
			uint q = hit ? uint(clamp(far / s, 0.0, 1.0) * 31.0) : 31u;
			reach = (reach & ~(31u << (5u * a))) | (q << (5u * a));
		}
	}
	Probe probe = fresh ? Probe(vec4(0.0), vec4(0.0), at, vec4(1.0)) : probes.p[index];
	ProbePast past = fresh ? ProbePast(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0)) : pasts.p[index];
	vec3 gave;
	vec3 gave_direction;
	if (restart) {
		float had = probe_light(probe, past, (cycle + VOLUME_CYCLE - 1u) % VOLUME_CYCLE, gave, gave_direction);
		probe.light = vec4(0.0);
		past.light_before = vec4(gave, min(had, 3.0 * float(rays)));
		past.direction_before.xyz = gave_direction;
		past.sum = vec4(0.0);
		past.toward = vec4(0.0);
	}
	if (rays > 0) {
		past.sum += vec4(sum, float(rays));
		past.toward.xyz += toward;
		if (cycle == VOLUME_CYCLE - 1u) {
			vec3 mean = past.sum.rgb / past.sum.a;
			vec3 direction = 3.0 * past.toward.xyz / past.sum.a;
			bool bad = any(isnan(mean)) || any(isinf(mean)) || any(isnan(direction)) || any(isinf(direction));
			if (probe.light.a > 0.0) {
				past.light_older.rgb = past.light_before.rgb;
				past.direction_older.xyz = past.direction_before.xyz;
				past.light_before.rgb = probe.light.rgb;
				past.direction_before.xyz = probe.direction.xyz;
				probe.light.rgb = bad ? vec3(0.0) : mean;
				probe.direction.xyz = bad ? vec3(0.0) : direction;
			} else {
				// Its first if it has most of one (as the cycles before too: what it had before may be light that's gone). Else
				// what it gives now goes before the next.
				float had = probe_light(probe, past, cycle, gave, gave_direction);
				if (past.sum.a >= 0.5 * float(VOLUME_CYCLE * uint(rays)) && !bad) {
					probe.light = vec4(mean, 1.0);
					probe.direction.xyz = direction;
					past.light_before.rgb = mean;
					past.direction_before.xyz = direction;
					past.light_older.rgb = mean;
					past.direction_older.xyz = direction;
				} else {
					past.light_before = vec4(gave, min(had, float(VOLUME_CYCLE * uint(rays))));
					past.direction_before.xyz = gave_direction;
				}
			}
			past.sum = vec4(0.0);
			past.toward = vec4(0.0);
		}
		if (test_inside) {
			probe.direction.w = had_rays == 0.0 ? inside : mix(probe.direction.w, inside, 0.25);
		}
		// How far its light comes from (luminance weighted), over its last few dozen rays.
		float keep = had_rays == 0.0 ? 0.0 : 15.0 / 16.0;
		past.direction_before.w = mix(dot(sum, vec3(0.2126, 0.7152, 0.0722)), past.direction_before.w, keep);
		past.direction_older.w = mix(far_sum, past.direction_older.w, keep);
		probe.shadow = shadow;
		probe.at = ivec4(c, int(reach | (1u << 30u)));
		probes.p[index] = probe;
		pasts.p[index] = past;
	}
	vec3 light;
	vec3 direction;
	had_rays = probe_light(probe, past, cycle, light, direction);
	light *= f.misc.z;
	direction *= f.misc.z;
	// Left out inside a shape; weighed in over its first rays.
	float valid = (probe.direction.w < 0.5 ? 1.0 : 0.0) * min(had_rays / 16.0, 1.0);
	// No more than keeps the light it gives every facing positive (see gi_volume_ambient).
	float most = 1.5 * dot(light, vec3(0.2126, 0.7152, 0.0722));
	if (length(direction) > most) {
		direction *= most / max(length(direction), 1e-6);
	}
	vec4 l = vec4(light * valid, valid);
	// How far its light comes from, no farther than it sees that way.
	float from = past.direction_before.w > 0.0 ? past.direction_older.w / past.direction_before.w : 0.0;
	vec4 o = vec4(direction, min(from, along)) * valid;
	vec4 seen = probe.shadow * valid;
	uint bits = uint(probe.at.w);
	vec4 axes = vec4(float(bits & 1023u), float((bits >> 10u) & 1023u), float((bits >> 20u) & 1023u), 0.0);
	if (level == 0) {
		imageStore(light0, t, l);
		imageStore(direction0, t, o);
		imageStore(shadow0, t, seen);
		imageStore(reach0, t, axes);
	} else if (level == 1) {
		imageStore(light1, t, l);
		imageStore(direction1, t, o);
		imageStore(shadow1, t, seen);
		imageStore(reach1, t, axes);
	} else {
		imageStore(light2, t, l);
		imageStore(direction2, t, o);
		imageStore(shadow2, t, seen);
		imageStore(reach2, t, axes);
	}
}
)",
	// PASS_FOG: the volumetric fog PXTGI provides (RenderSceneBuffersRD::provided_fog), marched along each texel's own
	// ray: the screen's texels (a pc.size.w pixel square each) up to the surface their middle pixel shows, the map's
	// columns through its depth slices (as Godot's fog map), or the reflections' rays (a texel per 2 x 2 of them; for
	// PASS_REFLECT_FOG). At each step, the light the fog scatters toward the camera:
	// the sun, the omni and the spot lights (traced, from a point of the light), the GI volume's and the ambient light,
	// plus its glow. The steps' offsets and the lights' points are fixed per texel, a 4 x 4 pattern PASS_FOG_BLUR evens
	// out: nothing changes from frame to frame but the scene.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2D color_tex;
layout(set = 0, binding = 21) uniform sampler2D velocity_tex;
layout(rgba16f, set = 0, binding = 30) uniform restrict writeonly image2D fog_out;
layout(r32f, set = 0, binding = 31) uniform restrict writeonly image2D fog_depth_out;
layout(rgba16f, set = 0, binding = 32) uniform restrict writeonly image3D fog_map;
// The sun map (as the sun map pass writes it, and as the marches read it)
layout(r32f, set = 0, binding = 33) uniform restrict writeonly image2D sun_map_out;
layout(set = 0, binding = 34) uniform sampler2D sun_map;
layout(set = 0, binding = 35) uniform sampler2D reach_tex; // PASS_REFLECT's reach_out
// PASS_VOLUME_FILTER's light, and PASS_VOLUME's reach
layout(set = 0, binding = 40) uniform sampler3D volume_light0;
layout(set = 0, binding = 41) uniform sampler3D volume_light1;
layout(set = 0, binding = 42) uniform sampler3D volume_light2;
layout(set = 0, binding = 46) uniform sampler3D volume_reach0;
layout(set = 0, binding = 47) uniform sampler3D volume_reach1;
layout(set = 0, binding = 48) uniform sampler3D volume_reach2;
layout(push_constant, std430) uniform Params {
	ivec4 size; // xy: the texels (the screen's, or the map's columns), z: the map's slices (0: the screen, -1: the sun map, -2: the reflections), w: a texel's pixels across (the reflections: the first texel, 16 bits each way)
	vec4 fog; // y: anisotropy, z: length, w: detail spread
	vec4 scattering; // rgb: the share of the light arriving it scatters, w: how much of the GI volume's it takes
	vec4 emission; // rgb: its glow, w: how much ambient light it takes
	vec4 ambient; // rgb: the ambient light's colour, w: the sky's share of it
	ivec4 base[3]; // each GI volume level's first lattice point; w: its spacing (float bits)
}
pc;
#define SCREEN_VELOCITY false
#define WALK_SHARED 16
@SCREEN@
@WORLD@

const ivec3 VOLUME_SIZE = ivec3(32, 16, 32); // PhysXGIView::VOLUME_SIZE

vec4 volume_light(int i, ivec3 t) {
	return i == 0 ? texelFetch(volume_light0, t, 0) : (i == 1 ? texelFetch(volume_light1, t, 0) : texelFetch(volume_light2, t, 0));
}

uvec3 volume_reach(int i, ivec3 t) {
	return uvec3((i == 0 ? texelFetch(volume_reach0, t, 0) : (i == 1 ? texelFetch(volume_reach1, t, 0) : texelFetch(volume_reach2, t, 0))).rgb + 0.5);
}

// Level i at world point x: its eight probes around x blended (trilinear), the light's mean (rgb) and how much of it
// valid probes give (a). A probe stops counting at a wall between it and x along an axis, and with it the others on its
// side: one past a corner sees none.
vec4 volume_probes(int i, vec3 x, float spacing) {
	vec3 q = x / spacing - 0.5;
	vec3 c = floor(q);
	vec3 t = q - c;
	vec3 past[8]; // how far each sees beyond x along each axis, in spacings
	vec3 low = vec3(1.0); // how much the probes on x's lower and upper side count, along each axis
	vec3 high = vec3(1.0);
	for (int k = 0; k < 8; k++) {
		vec3 o = vec3(k & 1, (k >> 1) & 1, k >> 2);
		uvec3 r = volume_reach(i, ivec3(c + o) & (VOLUME_SIZE - 1));
		vec3 sees = mix(vec3(r & 31u), vec3(r >> 5u), o);
		past[k] = (sees + 1.0) / 31.0 - abs(t - o);
		vec3 counts = mix(clamp(past[k] * 8.0, 0.0, 1.0), vec3(1.0), greaterThan(sees, vec3(30.5))); // 31: no wall
		low = min(low, max(counts, o));
		high = min(high, max(counts, 1.0 - o));
	}
	vec4 sum = vec4(0.0);
	float valid = 0.0;
	for (int k = 0; k < 8; k++) {
		vec3 o = vec3(k & 1, (k >> 1) & 1, k >> 2);
		vec3 near = mix(1.0 - t, t, o) * (clamp(past[k], -0.25, 0.0) * 4.0 + 1.0);
		vec3 counts = mix(low, high, o);
		float w = near.x * near.y * near.z;
		vec4 l = volume_light(i, ivec3(c + o) & (VOLUME_SIZE - 1)) * w;
		valid += l.a;
		l *= counts.x * counts.y * counts.z + 1e-4; // where none count, all do
		sum += l;
	}
	if (valid < 1e-6) {
		return vec4(0.0);
	}
	return vec4(sum.rgb / sum.a, valid);
}

// The GI volume's light at x: the finest level holding it, blended into the next over its last probes.
vec3 volume_at(vec3 x) {
	float left = 1.0;
	vec3 sum = vec3(0.0);
	for (int i = 0; i < 3 && left > 0.0; i++) {
		float spacing = intBitsToFloat(pc.base[i].w);
		vec3 from_lo = x / spacing - 0.5 - vec3(pc.base[i].xyz);
		vec3 to_hi = vec3(pc.base[i].xyz + VOLUME_SIZE) - 0.5 - x / spacing;
		float w = clamp(min(min(min(from_lo.x, from_lo.y), from_lo.z), min(min(to_hi.x, to_hi.y), to_hi.z)) - 1.0, 0.0, 1.0);
		if (w <= 0.0) {
			continue;
		}
		vec4 light = volume_probes(i, x, spacing);
		if (light.a < 1e-3) {
			continue;
		}
		w *= smoothstep(0.0, 0.25, light.a);
		sum += light.rgb * w * left;
		left *= 1.0 - w;
	}
	if (left > 0.0 && f.sun_planets.y != 0) {
		float above = exp(-max(fog_altitude(x), 0.0) / f.fog.layer.y);
		sum += left * (fog_field(above, 0.0) + fog_halo(above) * 0.0795774715459);
	}
	return sum;
}

// The sun map: over a square around the camera, seen from the sun, how far toward the sun (along f.sun_direction) the
// first thing its light meets lies. Its texels sit on a world grid, so they don't swim as the camera moves.
const int SUN_MAP_SIZE = @SUN_MAP_SIZE@;
const float SUN_MAP_TEXEL = 0.25; // finer or smaller maps take no less time and look the same
vec3 sun_u;
vec3 sun_v;
vec2 sun_corner; // the map's first texel's corner, along sun_u and sun_v

void sun_frame() {
	vec3 l = f.sun_direction.xyz;
	sun_u = normalize(cross(l, abs(l.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
	sun_v = cross(l, sun_u);
	vec3 eye = f.view_to_world[3].xyz;
	sun_corner = (floor(vec2(dot(eye, sun_u), dot(eye, sun_v)) / SUN_MAP_TEXEL) - float(SUN_MAP_SIZE / 2)) * SUN_MAP_TEXEL;
}

// How far along l from x the lowest point the fog reads on the line through x along l lies: the view frustum out to the
// fog's length, grown by two texels for the four sun_reaches gathers around a point. Above 1e29: it reads none of it.
float sun_column_lowest(vec3 x, vec3 l) {
	vec3 o = (f.world_to_view * vec4(x, 1.0)).xyz;
	vec3 d = mat3(f.world_to_view) * l;
	vec3 c0 = view_from_linear(vec2(-0.5), 1.0, f.proj_info);
	vec3 c1 = view_from_linear(vec2(f.sizes.xy) - 0.5, 1.0, f.proj_info);
	vec2 lo = min(c0.xy, c1.xy);
	vec2 hi = max(c0.xy, c1.xy);
	// The frustum's planes, n . p <= w in view space.
	vec4 planes[6] = vec4[](vec4(0.0, 0.0, 1.0, 0.0), vec4(0.0, 0.0, -1.0, pc.fog.z), vec4(1.0, 0.0, hi.x, 0.0), vec4(-1.0, 0.0, -lo.x, 0.0), vec4(0.0, 1.0, hi.y, 0.0), vec4(0.0, -1.0, -lo.y, 0.0));
	float s0 = -1e30;
	float s1 = 1e30;
	for (int i = 0; i < 6; i++) {
		float g = dot(planes[i].xyz, o) - planes[i].w - 2.0 * SUN_MAP_TEXEL * length(planes[i].xyz);
		float h = dot(planes[i].xyz, d);
		if (abs(h) < 1e-6) {
			if (g > 0.0) {
				return 1e30;
			}
		} else if (h > 0.0) {
			s1 = min(s1, -g / h);
		} else {
			s0 = max(s0, -g / h);
		}
	}
	return s0 <= s1 ? s0 : 1e30;
}

// How much of the sun's light reaches world point x by the sun map (its four texels around x, each in or out); -1
// where the map holds nothing.
float sun_reaches(vec3 x) {
	if (f.fog_quality.y == 0) {
		return -1.0;
	}
	if (pc.size.z == -2) {
		// The map holds only what the view reads (sun_column_lowest).
		vec3 v = (f.world_to_view * vec4(x, 1.0)).xyz;
		if (v.z > -1e-3 || -v.z > pc.fog.z || !on_screen(pixel_from_view(v, f.proj_info))) {
			return -1.0;
		}
	}
	vec2 p = (vec2(dot(x, sun_u), dot(x, sun_v)) - sun_corner) / SUN_MAP_TEXEL - 0.5;
	if (any(lessThan(p, vec2(0.0))) || any(greaterThanEqual(p, vec2(SUN_MAP_SIZE - 1)))) {
		return -1.0;
	}
	vec2 c = floor(p);
	vec2 w = p - c;
	// textureGather's order: (0, 1), (1, 1), (1, 0), (0, 0).
	vec4 lit = step(textureGather(sun_map, (c + 1.0) / float(SUN_MAP_SIZE), 0), vec4(dot(x, f.sun_direction.xyz) + 0.1));
	return mix(mix(lit.w, lit.z, w.x), mix(lit.x, lit.y, w.x), w.y);
}

// What the fog at world point x sends along d toward the camera, per unit of optical depth: the light it scatters
// (p_gi: the GI volume's there) and its glow. Godot's lights are pi times as bright as the trace's
// (light_strength).
vec3 fog_source(vec3 x, vec3 d, vec2 xi, vec3 p_gi) {
	vec3 light = vec3(0.0);
	float g = pc.fog.y;
	vec3 sun = f.sun_direction.w > 0.5 ? f.sun_color.rgb * f.fog_energy[4].x * sun_left(x) : vec3(0.0);
	if (sun != vec3(0.0)) {
		float lit = sun_reaches(x);
		if (lit < 0.0) {
			// Past the map: traced, over the sun's disk.
			float reach;
			vec3 l = toward_light(f.sun_direction.xyz, 1.0, f.light_size[4].x, xi, reach);
			lit = blocked(x, l, scene_exit(x, l)) ? 0.0 : 1.0;
		}
		light += sun * lit * henyey_greenstein(dot(d, f.sun_direction.xyz), g);
	}
	for (int i = 0; i < f.counts.z; i++) {
		float energy = f.fog_energy[i >> 2][i & 3];
		vec3 to = f.omni_position[i].xyz - x;
		float dist = length(to);
		if (energy <= 0.0 || dist * f.omni_position[i].w >= 1.0) {
			continue;
		}
		float nd = dist * f.omni_position[i].w;
		nd *= nd;
		nd *= nd;
		nd = max(1.0 - nd, 0.0);
		float falloff = nd * nd * pow(max(dist, 1e-4), -f.omni_color[i].w);
		float reach;
		vec3 l = toward_light(to, dist, f.light_size[i >> 2][i & 3], xi, reach);
		if (falloff > 0.0 && !blocked(x, l, reach - LIGHT_GAP)) {
			light += f.omni_color[i].rgb * energy * falloff * henyey_greenstein(dot(d, to / max(dist, 1e-4)), g);
		}
	}
	for (int i = 0; i < f.counts.w; i++) {
		float energy = f.fog_energy[2 + (i >> 2)][i & 3];
		vec3 to = f.spot_position[i].xyz - x;
		float dist = length(to);
		if (energy <= 0.0 || dist * f.spot_position[i].w >= 1.0) {
			continue;
		}
		vec3 l0 = to / max(dist, 1e-4);
		float cos_cone = f.spot_direction[i].w;
		float scos = max(dot(-l0, f.spot_direction[i].xyz), cos_cone);
		float rim = max(1e-4, (1.0 - scos) / (1.0 - cos_cone));
		float nd = dist * f.spot_position[i].w;
		nd *= nd;
		nd *= nd;
		nd = max(1.0 - nd, 0.0);
		float falloff = nd * nd * pow(max(dist, 1e-4), -f.spot_color[i].w) * (1.0 - pow(rim, f.spot_cone[i].x));
		float reach;
		vec3 l = toward_light(to, dist, f.light_size[2 + (i >> 2)][i & 3], xi, reach);
		if (falloff > 0.0 && !blocked(x, l, reach - LIGHT_GAP)) {
			light += f.spot_color[i].rgb * energy * falloff * henyey_greenstein(dot(d, l0), g);
		}
	}
	light *= 3.14159265;
	light += p_gi * pc.scattering.w;
	light += mix(pc.ambient.rgb, background_light(vec3(0.0, 1.0, 0.0)), pc.ambient.w) * pc.emission.w;
	return light * pc.scattering.rgb + pc.emission.rgb;
}

// Fog of an optical depth lit by p_source: rgb, the light it sends toward the camera; a, the share of what's behind
// that gets through.
vec4 fog_segment(vec3 p_source, float p_depth) {
	float through = exp(-p_depth);
	return vec4(p_source * (1.0 - through), through);
}

// Fog p_back seen through fog p_front.
vec4 fog_after(vec4 p_front, vec4 p_back) {
	return vec4(p_front.rgb + p_back.rgb * p_front.a, p_front.a * p_back.a);
}

// How far along a ray p_far long the fog has let through a p_share of what it lets through over all of it: steps an
// equal share apart each add as much. The ray starts at an altitude and rises by p_rise a meter.
float equal_share(float p_share, float p_far, float p_altitude, float p_rise) {
	float thick = fog_between(p_altitude, p_rise, p_far);
	if (thick < 1e-3 || p_share >= 1.0) {
		return p_share * p_far;
	}
	float depth = -log(1.0 - p_share * (1.0 - exp(-thick)));
	if (abs(p_rise) * p_far < 1e-2 * f.fog.layer.y) {
		return depth / thick * p_far;
	}
	float above = exp(-p_altitude / f.fog.layer.y) - depth * p_rise / (f.fog.layer.x * f.fog.layer.y);
	return clamp((-f.fog.layer.y * log(max(above, 1e-30)) - p_altitude) / p_rise, 0.0, p_far);
}

// The map's slice k's far end: its depth.
float slice_depth(int k) {
	return pc.fog.z * pow((float(k) + 0.5) / float(pc.size.z), pc.fog.w);
}

// The 4 x 4 pattern's offset at texel t, 0 to 15 (a Bayer matrix: each 4 x 4 square holds each once).
float pattern(ivec2 t) {
	const int bayer[16] = int[](0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
	return float(bayer[(t.y & 3) * 4 + (t.x & 3)]);
}

// A map column, through its slices up to the surface its middle pixel shows, the light so far at each slice's depth
// (none added past the surface, so none from behind a wall). A group holds four columns of 16 threads, each thread two
// slices sharing one GI lookup; the slices' fog is summed front to back across the column's threads.
const uint COLUMN_PAIRS = 16u; // PhysXGIView::FOG_MAP_SLICES / 2
shared vec4 column_sums[64];

void fog_column(vec3 eye) {
	uint lane = gl_LocalInvocationIndex;
	uint pair = lane % COLUMN_PAIRS;
	ivec2 t = ivec2(gl_WorkGroupID.x * (64u / COLUMN_PAIRS) + lane / COLUMN_PAIRS, gl_WorkGroupID.y);
	bool inside = all(lessThan(t, pc.size.xy));
	int k = int(pair) * 2;
	vec4 near = vec4(0.0, 0.0, 0.0, 1.0);
	vec4 far = vec4(0.0, 0.0, 0.0, 1.0);
	if (inside) {
		float offset = (pattern(t) + 0.5) / 16.0;
		float turn = pattern(t.yx + ivec2(1, 2)) / 16.0;
		vec2 px = (vec2(t) + 0.5) / vec2(pc.size.xy) * vec2(f.sizes.xy) - 0.5;
		float depth = texelFetch(depth_tex, clamp(ivec2(px + 0.5), ivec2(0), f.sizes.xy - 1), 0).r;
		float surface = depth > 0.0 ? linear_depth(depth, f.clip.x, f.clip.y) : pc.fog.z;
		vec3 per_z = mat3(f.view_to_world) * view_from_linear(px, 1.0, f.proj_info);
		float along = length(per_z);
		float z_from = k == 0 ? 0.0 : min(slice_depth(k - 1), surface);
		float z_mid = min(slice_depth(k), surface);
		float z_to = min(slice_depth(k + 1), surface);
		float rise = dot(per_z, f.fog.up.xyz);
		if (z_mid > z_from) {
			float z = mix(z_from, z_mid, offset);
			vec3 gi = volume_at(eye + per_z * (z_to > z_mid ? 0.5 * (z + mix(z_mid, z_to, offset)) : z));
			vec2 xi = fract(vec2(offset, turn) + float(k) * vec2(0.7548776662, 0.5698402910));
			near = fog_segment(fog_source(eye + per_z * z, per_z / along, xi, gi), fog_between(f.fog.layer.z + rise * z_from, rise / along, (z_mid - z_from) * along));
			if (z_to > z_mid) {
				xi = fract(vec2(offset, turn) + float(k + 1) * vec2(0.7548776662, 0.5698402910));
				far = fog_segment(fog_source(eye + per_z * mix(z_mid, z_to, offset), per_z / along, xi, gi), fog_between(f.fog.layer.z + rise * z_mid, rise / along, (z_to - z_mid) * along));
			}
		}
	}
	vec4 sum = fog_after(near, far);
	column_sums[lane] = sum;
	for (uint d = 1u; d < COLUMN_PAIRS; d <<= 1u) {
		barrier();
		vec4 front = pair >= d ? column_sums[lane - d] : vec4(0.0, 0.0, 0.0, 1.0);
		barrier();
		sum = fog_after(front, sum);
		column_sums[lane] = sum;
	}
	barrier();
	vec4 before = pair > 0u ? column_sums[lane - 1u] : vec4(0.0, 0.0, 0.0, 1.0);
	if (inside) {
		imageStore(fog_map, ivec3(t, k), clamp(fog_after(before, near), vec4(0.0), vec4(65504.0)));
		imageStore(fog_map, ivec3(t, k + 1), clamp(sum, vec4(0.0), vec4(65504.0)));
	}
}

void main() {
	vec3 eye = f.view_to_world[3].xyz;
	sun_frame();
	if (pc.size.z > 0) {
		fog_column(eye);
		return;
	}
	ivec2 t = ivec2(gl_GlobalInvocationID.xy);
	if (pc.size.z == -2) {
		t += ivec2(pc.size.w & 0xffff, pc.size.w >> 16);
	}
	if (any(greaterThanEqual(t, pc.size.xy))) {
		return;
	}
	if (pc.size.z == -1) {
		// A sun map texel: traced down from where its ray enters the box around every shape, as far as the fog reads
		// (the rest is never read: left as it is).
		vec3 l = f.sun_direction.xyz;
		vec2 at = sun_corner + (vec2(t) + 0.5) * SUN_MAP_TEXEL;
		vec3 x = sun_u * at.x + sun_v * at.y + l * dot(eye, l);
		float lowest = sun_column_lowest(x, l);
		if (lowest > 1e29) {
			return;
		}
		float up = scene_exit(x, l);
		float reach = min(up + scene_exit(x, -l), up - lowest);
		vec3 n;
		int hit = reach > 0.0 ? trace_world(x + l * up, -l, reach, n) : -1;
		imageStore(sun_map_out, t, vec4(hit >= 0 ? dot(x, l) + up - reach : -1e30));
		return;
	}
	float offset = (pattern(t) + 0.5) / 16.0;
	float turn = pattern(t.yx + ivec2(1, 2)) / 16.0;
	// A screen texel: its middle pixel's ray, up to the surface it shows (the sky: the fog's length), in steps that each
	// add an equal share. The GI volume's light changes slowly: two steps share one, taken between them (as two of the
	// map's slices do); an odd step out comes first, away from the surface.
	float far = 0.0;
	ivec2 px = min(t * pc.size.w + pc.size.w / 2, f.sizes.xy - 1);
	if (pc.size.z == -2) {
		// A reflection: from the surface along its mirrored ray, as far as the ray of the first of its 2 x 2 texels that
		// took one went, within the fog's length from the camera.
		ivec2 rays = textureSize(reach_tex, 0);
		float reach = 0.0;
		for (int k = 0; k < 4 && reach <= 0.0; k++) {
			ivec2 r = min(t * 2 + ivec2(k & 1, k >> 1), rays - 1);
			reach = texelFetch(reach_tex, r, 0).r;
			px = frame_pixel(r, rays);
		}
		if (reach <= 0.0) {
			imageStore(fog_depth_out, t, vec4(0.0));
			return;
		}
		far = reach;
	}
	float depth = texelFetch(depth_tex, px, 0).r;
	float surface = depth > 0.0 ? linear_depth(depth, f.clip.x, f.clip.y) : 0.0;
	bool escaped = depth <= 0.0;
	vec3 from_at = eye;
	vec3 dir = view_from_linear(vec2(px), 1.0, f.proj_info);
	if (pc.size.z == -2) {
		from_at = (f.view_to_world * vec4(dir * surface, 1.0)).xyz;
		dir = reflect(normalize(dir), normalize(texelFetch(normal_tex, px, 0).xyz * 2.0 - 1.0));
		escaped = far >= 60000.0;
		far = min(far, max(pc.fog.z - surface, 0.0));
	} else {
		far = (depth > 0.0 ? min(surface, pc.fog.z) : pc.fog.z) * length(dir);
		dir = normalize(dir);
	}
	dir = mat3(f.view_to_world) * dir;
	float altitude = fog_altitude(from_at);
	float rise = dot(dir, f.fog.up.xyz);
	if (f.sun_planets.y != 0 && rise < 0.0 && escaped) {
		far = min(far, max(altitude, 0.0) / -rise); // down to the planet's ground
	}
	// Four do for a reflection's: most of its sun rays are traced, off the sun map.
	int steps = clamp(int(ceil(far / 0.5)), 2, pc.size.z == -2 ? min(f.fog_quality.x, 4) : f.fog_quality.x);
	vec4 acc = vec4(0.0, 0.0, 0.0, 1.0);
	vec3 gi = vec3(0.0);
	float from = 0.0;
	for (int k = 0; k < steps; k++) {
		vec2 xi = fract(vec2(offset, turn) + float(k) * vec2(0.7548776662, 0.5698402910));
		bool pair = ((steps - k) & 1) == 0;
		if (pair || k == 0) {
			gi = volume_at(from_at + dir * equal_share((float(k) + (pair ? 0.5 : 0.0) + offset) / float(steps), far, altitude, rise));
		}
		float to = equal_share(float(k + 1) / float(steps), far, altitude, rise);
		acc = fog_after(acc, fog_segment(fog_source(from_at + dir * equal_share((float(k) + offset) / float(steps), far, altitude, rise), dir, xi, gi), fog_between(altitude + rise * from, rise, to - from)));
		from = to;
	}
	if (pc.size.z == -2) {
		// Per share of the light behind that it hides, for rays of other lengths beside this one.
		acc = vec4(acc.rgb / max(1.0 - acc.a, 1e-5), far);
	}
	imageStore(fog_out, t, clamp(acc, vec4(0.0), vec4(65504.0)));
	imageStore(fog_depth_out, t, vec4(surface));
}
)",
	// PASS_FOG_BLUR: PASS_FOG's screen texels evened out, each blended with those around whose surface is near its own:
	// 5 x 5, weights 1 2 2 2 1 each way (any 4 x 4 pattern averages out).
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D fog_in;
layout(set = 0, binding = 1) uniform sampler2D fog_depth;
layout(rgba16f, set = 0, binding = 2) uniform restrict writeonly image2D fog_out;
layout(push_constant, std430) uniform Params {
	ivec4 size; // xy: the texels
}
pc;

// How much 1 / depth grows per texel: on the side where it changes less, the one more likely on the same surface. 0 where
// it doesn't go on so to the next texel: a window's frame beside a far wall.
float slope_along(ivec2 t, ivec2 o, float z) {
	if (z <= 0.0) {
		return 0.0;
	}
	float before = texelFetch(fog_depth, max(t - o, ivec2(0)), 0).r;
	float after = texelFetch(fog_depth, min(t + o, pc.size.xy - 1), 0).r;
	before = before > 0.0 ? 1.0 / z - 1.0 / before : 1e9;
	after = after > 0.0 ? 1.0 / after - 1.0 / z : 1e9;
	bool back = abs(before) < abs(after);
	float least = back ? before : after;
	float beyond = texelFetch(fog_depth, clamp(back ? t - 2 * o : t + 2 * o, ivec2(0), pc.size.xy - 1), 0).r;
	float next = 1.0 / z + (back ? -2.0 : 2.0) * least;
	return beyond > 0.0 && abs(1.0 / beyond - next) < 0.3 * abs(least) + 0.02 / z ? least : 0.0;
}

void main() {
	ivec2 t = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(t, pc.size.xy))) {
		return;
	}
	float z = texelFetch(fog_depth, t, 0).r;
	// How the surface's plane goes on around the texel: 1 / depth is even across the screen.
	vec2 slope = vec2(slope_along(t, ivec2(1, 0), z), slope_along(t, ivec2(0, 1), z));
	vec4 sum = vec4(0.0);
	float weights = 0.0;
	for (int k = 0; k < 25; k++) {
		ivec2 o = ivec2(k % 5, k / 5) - 2;
		ivec2 q = clamp(t + o, ivec2(0), pc.size.xy - 1);
		float qz = texelFetch(fog_depth, q, 0).r;
		vec2 w2 = mix(vec2(2.0), vec2(1.0), vec2(equal(abs(o), ivec2(2))));
		// The sky (0) only with the sky.
		float near = (z <= 0.0 || qz <= 0.0) ? (z == qz ? 1.0 : 0.0) : max(1.0 - abs(qz * (1.0 + z * dot(slope, vec2(q - t))) - z) / (0.05 * z + 0.02), 0.0);
		float w = w2.x * w2.y * near;
		sum += texelFetch(fog_in, q, 0) * w;
		weights += w;
	}
	imageStore(fog_out, t, sum / max(weights, 1e-6));
}
)",
	// PASS_VOLUME_FILTER: the volume's light and direction (w: how far the light comes from) as published, at the
	// camera's exposure: each probe blended with the neighbours it sees (3 x 3 x 3, binomial; one is seen when each probe's reach toward the other is a
	// whole spacing).
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 40) uniform sampler3D light0;
layout(set = 0, binding = 41) uniform sampler3D light1;
layout(set = 0, binding = 42) uniform sampler3D light2;
layout(set = 0, binding = 43) uniform sampler3D direction0;
layout(set = 0, binding = 44) uniform sampler3D direction1;
layout(set = 0, binding = 45) uniform sampler3D direction2;
layout(set = 0, binding = 46) uniform sampler3D reach0;
layout(set = 0, binding = 47) uniform sampler3D reach1;
layout(set = 0, binding = 48) uniform sampler3D reach2;
layout(rgba16f, set = 0, binding = 50) uniform restrict writeonly image3D out_light0;
layout(rgba16f, set = 0, binding = 51) uniform restrict writeonly image3D out_light1;
layout(rgba16f, set = 0, binding = 52) uniform restrict writeonly image3D out_light2;
layout(rgba16f, set = 0, binding = 53) uniform restrict writeonly image3D out_direction0;
layout(rgba16f, set = 0, binding = 54) uniform restrict writeonly image3D out_direction1;
layout(rgba16f, set = 0, binding = 55) uniform restrict writeonly image3D out_direction2;
layout(push_constant, std430) uniform Params {
	ivec4 base[3]; // each level's first lattice point
}
pc;

const ivec3 VOLUME_SIZE = ivec3(32, 16, 32); // PhysXGIView::VOLUME_SIZE

vec4 light_at(int level, ivec3 t) {
	return level == 0 ? texelFetch(light0, t, 0) : (level == 1 ? texelFetch(light1, t, 0) : texelFetch(light2, t, 0));
}

vec4 direction_at(int level, ivec3 t) {
	return level == 0 ? texelFetch(direction0, t, 0) : (level == 1 ? texelFetch(direction1, t, 0) : texelFetch(direction2, t, 0));
}

uvec3 reach_at(int level, ivec3 t) {
	return uvec3((level == 0 ? texelFetch(reach0, t, 0) : (level == 1 ? texelFetch(reach1, t, 0) : texelFetch(reach2, t, 0))).rgb + 0.5);
}

// Whether a probe of reach r sees a whole spacing each way offset o goes.
bool clear_toward(uvec3 r, ivec3 o) {
	for (int a = 0; a < 3; a++) {
		if ((o[a] > 0 && (r[a] & 31u) != 31u) || (o[a] < 0 && (r[a] >> 5u) != 31u)) {
			return false;
		}
	}
	return true;
}

void main() {
	uint index = gl_GlobalInvocationID.y * 512u + gl_GlobalInvocationID.x;
	uint per_level = uint(VOLUME_SIZE.x * VOLUME_SIZE.y * VOLUME_SIZE.z);
	int level = int(index / per_level);
	if (level >= 3) {
		return;
	}
	uint i = index % per_level;
	ivec3 t = ivec3(int(i % uint(VOLUME_SIZE.x)), int((i / uint(VOLUME_SIZE.x)) % uint(VOLUME_SIZE.y)), int(i / uint(VOLUME_SIZE.x * VOLUME_SIZE.y)));
	ivec3 base = pc.base[level].xyz;
	ivec3 r = t - base;
	ivec3 c = base + r - VOLUME_SIZE * ivec3(floor(vec3(r) / vec3(VOLUME_SIZE)));
	uvec3 reach = reach_at(level, t);
	vec4 sum = vec4(0.0);
	vec4 toward = vec4(0.0);
	float weights = 0.0;
	for (int k = 0; k < 27; k++) {
		ivec3 o = ivec3(k % 3, (k / 3) % 3, k / 9) - 1;
		ivec3 n = c + o - base;
		if (k == 13 || any(lessThan(n, ivec3(0))) || any(greaterThanEqual(n, VOLUME_SIZE))) {
			continue;
		}
		ivec3 tn = (c + o) & (VOLUME_SIZE - 1); // the sizes are powers of 2
		if (!clear_toward(reach, o) || !clear_toward(reach_at(level, tn), -o)) {
			continue;
		}
		vec4 l = light_at(level, tn);
		float w = exp2(-float(abs(o.x) + abs(o.y) + abs(o.z)));
		sum += l * w;
		toward += direction_at(level, tn) * w;
		weights += w;
	}
	vec4 l = (sum + light_at(level, t)) / (weights + 1.0);
	vec4 d = (toward + direction_at(level, t)) / (weights + 1.0);
	l.rgb *= f.sun_color.w;
	d.xyz *= f.sun_color.w;
	if (level == 0) {
		imageStore(out_light0, t, l);
		imageStore(out_direction0, t, d);
	} else if (level == 1) {
		imageStore(out_light1, t, l);
		imageStore(out_direction1, t, d);
	} else {
		imageStore(out_light2, t, l);
		imageStore(out_direction2, t, d);
	}
}
)",
	// PASS_ALONG: before PASS_ATROUS, each texel blended with those along the contact beside it (the line on its surface
	// square to the side its near hits lie on), weighted by distance and by how alike their reach is: the same distance
	// from the contact. A contact's light changes fast across it, which keeps PASS_ATROUS's reach small there, but
	// slowly along it.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D light_in;
layout(set = 0, binding = 1) uniform sampler2D nee_tex; // as PASS_PT_HOLD's
layout(set = 0, binding = 2) uniform sampler2D guide_tex; // as PASS_ATROUS's
layout(rgba32f, set = 0, binding = 4) uniform restrict writeonly image2D light_out;
layout(set = 0, binding = 5) uniform sampler2D slope_in; // the light's direction (slope_axes)
layout(rgba16f, set = 0, binding = 6) uniform restrict writeonly image2D slope_out;

const int TAPS[5] = { 1, 2, 4, 6, 8 }; // texels away, each way
const float ALIKE = 0.5; // how far apart two reaches may be (log)

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.zw))) {
		return;
	}
	vec4 c = texelFetch(light_in, px, 0);
	vec4 g = texelFetch(guide_tex, px, 0);
	vec4 own = texelFetch(slope_in, px, 0);
	vec3 n = oct_decode(g.yz);
	// Over the texels around on this surface: the side one's few rays give is off by a good deal.
	vec4 nee = texelFetch(nee_tex, px, 0);
	for (int k = 0; k < 9; k++) {
		ivec2 q = clamp(px + ivec2(k % 3 - 1, k / 3 - 1), ivec2(0), f.sizes.zw - 1);
		vec4 gq = texelFetch(guide_tex, q, 0);
		if (k != 4 && gq.w > 0.0 && abs(gq.x - g.x) < 0.05 * g.x && dot(n, oct_decode(gq.yz)) > 0.99) {
			nee += texelFetch(nee_tex, q, 0);
		}
	}
	vec3 side = nee.rgb * mat3(f.view_to_world); // view space
	side -= n * dot(n, side);
	// 0: the near hits all round; about 0.6: all on one side (a wall beside a floor).
	float lean = length(side) / max(nee.a, 1e-6);
	if (g.x <= 0.0 || g.w <= 0.0 || lean < 1e-3) {
		imageStore(light_out, px, c);
		imageStore(slope_out, px, own);
		return;
	}
	float z = g.x;
	float reach = g.w;
	vec3 pos = view_from_linear(vec2(frame_pixel(px, f.sizes.zw)), z, f.proj_info);
	float texel = abs(f.proj_info.x) * z * float(f.sizes.x / f.sizes.z);
	vec3 along = normalize(cross(n, side));
	vec2 dir = (pixel_from_view(pos + along * texel, f.proj_info) - pixel_from_view(pos, f.proj_info)) / vec2(f.sizes.xy / f.sizes.zw);
	float major = max(abs(dir.x), abs(dir.y));
	if (major < 1e-4) {
		imageStore(light_out, px, c);
		imageStore(slope_out, px, own);
		return;
	}
	dir /= major;
	float span = reach * (1.0 + 50.0 * lean); // about 30 reaches beside a wall
	ivec2 row = abs(dir.x) >= abs(dir.y) ? ivec2(0, 1) : ivec2(1, 0); // a step across the line
	float plane_tolerance = 0.02 + 0.01 * z;
	// The taps in pairs, one each way, a pair weighted as the lesser and ending where either side does: a light that
	// changes evenly along the line keeps its value where the line ends (a corner).
	vec4 sum = c;
	float weights = 1.0;
	vec4 slopes = own;
	mat2x3 axes = slope_axes(n);
	for (int i = 0; i < TAPS.length(); i++) {
		int k = TAPS[i];
		vec4 pair = vec4(0.0);
		vec4 pair_slopes = vec4(0.0);
		float w = 1.0;
		bool ends = false;
		for (int way = -1; way <= 1; way += 2) {
			// The two texels either side of the line, those on this surface: beside a contact that isn't level the
			// nearest is soon past it.
			vec2 at = vec2(px) + dir * float(way * k);
			ivec2 base = ivec2(floor(at + 1e-3));
			float past = max(dot(at - vec2(base), vec2(row)), 0.0);
			vec4 light = vec4(0.0);
			vec4 light_slopes = vec4(0.0);
			float taken = 0.0;
			float on = 0.0; // the share of the tap on this surface
			for (int j = 0; j < 2; j++) {
				ivec2 q = base + row * j;
				float share = j == 0 ? 1.0 - past : past;
				if (share < 0.01 || any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, f.sizes.zw))) {
					continue;
				}
				vec4 gq = texelFetch(guide_tex, q, 0);
				vec3 d = view_from_linear(vec2(frame_pixel(q, f.sizes.zw)), gq.x, f.proj_info) - pos;
				float off = abs(dot(n, d));
				vec3 nq = oct_decode(gq.yz);
				float facing = dot(n, nq);
				if (gq.x <= 0.0 || off > 4.0 * plane_tolerance || dot(d, d) > 9.0 * span * span || facing < 0.9) {
					continue;
				}
				on += share;
				if (gq.w > 0.0) {
					float ratio = log(gq.w / reach);
					float wq = share * exp(-off / plane_tolerance - dot(d, d) / (2.0 * span * span) - ratio * ratio / (2.0 * ALIKE * ALIKE)) * pow32(facing);
					vec4 sq = texelFetch(slope_in, q, 0);
					light += turned_light(texelFetch(light_in, q, 0), sq, -nq * axes) * wq;
					light_slopes += sq * wq;
					taken += wq;
				}
			}
			if (on <= 0.0) {
				ends = true;
				break;
			}
			w = min(w, taken / on);
			pair += light / max(taken, 1e-6);
			pair_slopes += light_slopes / max(taken, 1e-6);
		}
		if (ends) {
			break;
		}
		sum += pair * w;
		slopes += pair_slopes * w;
		weights += 2.0 * w;
	}
	imageStore(light_out, px, sum / weights);
	imageStore(slope_out, px, slopes / weights);
}
)",
	// PASS_FOG_MAP_BLUR: PASS_FOG's map evened out like its screen texels, slice by slice: each column blended with the
	// 5 x 5 around, one that ends short of the slice (at a surface in front of it) as far as it reaches into it.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 4) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler3D map_in;
layout(rgba16f, set = 0, binding = 2) uniform restrict writeonly image3D map_out;
layout(push_constant, std430) uniform Params {
	ivec4 size; // xyz: the map's; the groups go through its slices four at a time, then on down its rows
	vec4 fog; // as PASS_FOG's
}
pc;

const int SIDE = 8 + 4; // the group's columns and two around
shared float s_surface[SIDE * SIDE]; // the depth of the surface each column ends at

float slice_depth(int k) {
	return k < 0 ? 0.0 : pc.fog.z * pow((float(k) + 0.5) / float(pc.size.z), pc.fog.w);
}

void main() {
	int layers = pc.size.z / 4;
	ivec2 base = ivec2(gl_WorkGroupID.x, int(gl_WorkGroupID.y) / layers) * 8;
	int li = int(gl_LocalInvocationIndex);
	if (li < SIDE * SIDE) {
		ivec2 q = clamp(base + ivec2(li % SIDE, li / SIDE) - 2, ivec2(0), pc.size.xy - 1);
		// As fog_column's.
		vec2 px = (vec2(q) + 0.5) / vec2(pc.size.xy) * vec2(f.sizes.xy);
		float depth = texelFetch(depth_tex, clamp(ivec2(px), ivec2(0), f.sizes.xy - 1), 0).r;
		s_surface[li] = depth > 0.0 ? linear_depth(depth, f.clip.x, f.clip.y) : pc.fog.z;
	}
	barrier();
	ivec2 l = ivec2(gl_LocalInvocationID.xy);
	ivec3 t = ivec3(base + l, int(gl_WorkGroupID.y) % layers * 4 + int(gl_LocalInvocationID.z));
	if (any(greaterThanEqual(t, pc.size.xyz))) {
		return;
	}
	float from = slice_depth(t.z - 1);
	float to = slice_depth(t.z);
	vec4 sum = vec4(0.0);
	float weights = 0.0;
	for (int k = 0; k < 25; k++) {
		ivec2 o = ivec2(k % 5, k / 5);
		vec2 w2 = mix(vec2(2.0), vec2(1.0), vec2(equal(abs(o - 2), ivec2(2))));
		float reached = clamp((s_surface[(l.y + o.y) * SIDE + l.x + o.x] - from) / (to - from), 0.001, 1.0);
		float w = w2.x * w2.y * reached;
		sum += texelFetch(map_in, ivec3(clamp(t.xy + o - 2, ivec2(0), pc.size.xy - 1), t.z), 0) * w;
		weights += w;
	}
	imageStore(map_out, t, sum / weights);
}
)",
	// PASS_REFLECT_FOG: the fog along each reflection ray (PASS_FOG's march of the reflections, evened out as
	// PASS_FOG_BLUR does) put over what the ray found; for one that left the scene over the sky, which Godot's
	// reflection shows through the alpha left. The march's fog around, as light per share hidden, times this ray's own
	// share: the rays' lengths may differ from texel to texel.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D surface_depth_tex;
layout(set = 0, binding = 1) uniform sampler2D fog_tex; // rgb: light per share hidden, a: the ray's length
layout(set = 0, binding = 2) uniform sampler2D fog_depth; // the surface's (0: none)
layout(set = 0, binding = 3) uniform sampler2D reach_tex;
layout(rgba16f, set = 0, binding = 4) uniform restrict image2D light_img; // PASS_REFLECT's, premultiplied
layout(set = 0, binding = 5) uniform sampler2D normal_tex;
layout(push_constant, std430) uniform Params {
	ivec4 region; // xy: the first reflection texel, zw: past the last
	vec4 fog; // x: 1 by formula, y: length, z: how much of it covers the sky
}
pc;

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy) + pc.region.xy;
	if (any(greaterThanEqual(px, pc.region.zw))) {
		return;
	}
	float reach = texelFetch(reach_tex, px, 0).r;
	if (reach <= 0.0) {
		return;
	}
	ivec2 fp = frame_pixel(px, textureSize(reach_tex, 0));
	float z = linear_depth(texelFetch(surface_depth_tex, fp, 0).r, f.clip.x, f.clip.y);
	float far = min(reach, max(pc.fog.y - z, 0.0));
	// The ray, as PASS_FOG marches it.
	vec3 at_surface = view_from_linear(vec2(fp), 1.0, f.proj_info);
	float altitude = f.fog.layer.z + dot(mat3(f.view_to_world) * (at_surface * z), f.fog.up.xyz);
	vec3 dir = mat3(f.view_to_world) * reflect(normalize(at_surface), normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0));
	float rise = dot(dir, f.fog.up.xyz);
	if (pc.fog.x > 0.5) {
		// Not over the sky, where the scene shader draws it.
		vec4 c = imageLoad(light_img, px);
		vec4 fog = fog_along(altitude, rise, far, dot(dir, f.fog.to_sun.xyz));
		imageStore(light_img, px, vec4(c.rgb * fog.a + fog.rgb * c.a, c.a));
		return;
	}
	if (f.sun_planets.y != 0 && rise < 0.0 && reach >= 60000.0) {
		far = min(far, max(altitude, 0.0) / -rise);
	}
	// Weights 1 out to 1.5 texels, down to 0 at 2.5: each of the 4 x 4 pattern's offsets counts the same.
	vec2 at = vec2(px) * 0.5 - 0.25;
	ivec2 first = ivec2(ceil(at - 2.5));
	ivec2 lo = pc.region.xy / 2;
	ivec2 hi = (pc.region.zw + 1) / 2;
	vec3 sum = vec3(0.0);
	float weights = 0.0;
	for (int k = 0; k < 25; k++) {
		ivec2 q = first + ivec2(k % 5, k / 5);
		if (any(lessThan(q, lo)) || any(greaterThanEqual(q, hi))) {
			continue;
		}
		vec2 w2 = clamp(2.5 - abs(vec2(q) - at), 0.0, 1.0);
		vec4 g = texelFetch(fog_tex, q, 0);
		float qz = texelFetch(fog_depth, q, 0).r;
		if (qz <= 0.0) {
			continue;
		}
		// Near this surface, and seeing about as far.
		float w = max(1.0 - abs(qz - z) / (0.1 * z + 0.05), 1e-3) * max(1.0 - abs(g.a - far) / (0.25 * far + 0.1), 1e-3);
		w *= w2.x * w2.y * (1.0 - exp(-fog_between(altitude, rise, g.a)));
		sum += g.rgb * w;
		weights += w;
	}
	if (weights <= 0.0) {
		return;
	}
	float hidden = (1.0 - exp(-fog_between(altitude, rise, far))) * (reach >= 60000.0 ? pc.fog.z : 1.0);
	vec4 c = imageLoad(light_img, px);
	imageStore(light_img, px, vec4(c.rgb * (1.0 - hidden) + sum / weights * hidden, 1.0 - (1.0 - hidden) * (1.0 - c.a)));
}
)",
	// PASS_MIRROR: the reflections of mirrors at the GI buffer's full size: each pixel's running mean of the spots its
	// reflection texels look at by turns (mirror_spot), following what it shows as that moves.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 size; // xy: the GI buffer, zw: the reflection texture
	ivec4 region; // xy: the first pixel this dispatch covers
}
pc;
layout(set = 0, binding = 0) uniform sampler2D trace_tex;
layout(set = 0, binding = 1) uniform sampler2D ray_tex; // w: -1 where the texel looked at its spot
layout(set = 0, binding = 2) uniform sampler2D way_tex; // PASS_REFLECT_TEMPORAL's way_out
layout(set = 0, binding = 3) uniform sampler2D depth_tex;
layout(set = 0, binding = 4) uniform sampler2D normal_tex;
layout(set = 0, binding = 5) uniform sampler2D prev_mirror;
layout(set = 0, binding = 6) uniform sampler2D prev_looks;
layout(rgba16f, set = 0, binding = 7) uniform restrict writeonly image2D mirror_out; // rgb: light (premultiplied), a: the share of rays that hit
layout(r8, set = 0, binding = 8) uniform restrict writeonly image2D looks_out; // how many looks at the pixel it holds, / 16

// Bright light counts less, as it does once tone mapped: an even edge around a lamp.
vec4 squeeze(vec4 c) {
	return vec4(c.rgb / (1.0 + max(c.r, max(c.g, c.b))), c.a);
}

vec4 unsqueeze(vec4 c) {
	return vec4(c.rgb / max(1.0 - max(c.r, max(c.g, c.b)), 1e-5), c.a);
}

// Last frame's picture at p_at (continuous pixels), by a Catmull-Rom spline: moved again and again it stays sharp.
vec4 spline_at(vec2 p_at) {
	vec2 mid = floor(p_at - 0.5) + 0.5;
	vec2 t = p_at - mid;
	vec2 w0 = t * (-0.5 + t * (1.0 - 0.5 * t));
	vec2 w1 = 1.0 + t * t * (-2.5 + 1.5 * t);
	vec2 w2 = t * (0.5 + t * (2.0 - 1.5 * t));
	vec2 w3 = t * t * (-0.5 + 0.5 * t);
	vec2 w12 = w1 + w2;
	vec2 size = vec2(pc.size.xy);
	vec2 a = (mid - 1.0) / size;
	vec2 b = (mid + w2 / w12) / size;
	vec2 c = (mid + 2.0) / size;
	vec4 sum = textureLod(prev_mirror, b, 0.0) * (w12.x * w12.y);
	sum += textureLod(prev_mirror, vec2(b.x, a.y), 0.0) * (w12.x * w0.y);
	sum += textureLod(prev_mirror, vec2(b.x, c.y), 0.0) * (w12.x * w3.y);
	sum += textureLod(prev_mirror, vec2(a.x, b.y), 0.0) * (w0.x * w12.y);
	sum += textureLod(prev_mirror, vec2(c.x, b.y), 0.0) * (w3.x * w12.y);
	return max(sum / (w12.x * w12.y + w12.x * (w0.y + w3.y) + w12.y * (w0.x + w3.x)), vec4(0.0));
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy) + pc.region.xy;
	if (any(greaterThanEqual(px, pc.size.xy))) {
		return;
	}
	ivec2 fp = shown_pixel(px, pc.size.xy);
	vec4 nr = texelFetch(normal_tex, fp, 0);
	float depth = texelFetch(depth_tex, fp, 0).r;
	if (decode_roughness(nr.w) >= MIRROR_ROUGH || depth <= 0.0) {
		imageStore(looks_out, px, vec4(0.0));
		return;
	}
	vec3 n = normalize(nr.xyz * 2.0 - 1.0);
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	vec2 each = vec2(f.sizes.xy) / vec2(pc.size.xy);
	vec2 at = (vec2(px) + 0.5) * each;
	vec4 sum = vec4(0.0);
	float seen = 0.0;
	vec4 around = vec4(0.0); // softer, for a pixel that holds nothing yet
	float weights = 0.0;
	vec4 lo = vec4(1e9);
	vec4 hi = vec4(-1e9);
	// By an edge the pixel follows the nearer thing, as the edge does.
	ivec2 leader = ivec2(-1);
	float leads = 1e9;
	for (int k = 0; k < 9; k++) {
		ivec2 t = fp / 2 + ivec2(k % 3, k / 3) - 1;
		if (any(lessThan(t, ivec2(0))) || any(greaterThanEqual(t, pc.size.zw))) {
			continue;
		}
		vec4 ray = texelFetch(ray_tex, t, 0);
		if (ray.w >= 0.0) {
			continue;
		}
		vec4 c = squeeze(texelFetch(trace_tex, t, 0));
		vec2 spot = mirror_spot(t);
		vec2 d = (spot - at) / each;
		float d2 = dot(d, d);
		// On this mirror, not on one behind it or around a corner.
		ivec2 sp = ivec2(spot);
		float slack = 0.02 - 0.005 * p.z;
		if (dot(normalize(texelFetch(normal_tex, sp, 0).xyz * 2.0 - 1.0), n) < 0.8 || abs(dot(view_from_pixel(vec2(sp), texelFetch(depth_tex, sp, 0).r, f.proj_info, f.clip.x, f.clip.y) - p, n)) > slack) {
			continue;
		}
		lo = min(lo, c);
		hi = max(hi, c);
		if (ray.z < leads) {
			leads = ray.z;
			leader = t;
		}
		float w = exp(-0.5 * d2 / 0.2);
		sum += c * w;
		seen += w;
		w = exp(-0.5 * d2) + 1e-5;
		around += c * w;
		weights += w;
	}
	vec3 way = leader.x < 0 ? vec3(0.0) : texelFetch(way_tex, leader, 0).xyz;
	vec4 was = vec4(0.0);
	float looks = 0.0;
	if (way.z > 0.0) {
		vec2 from = (at + way.xy) / each;
		ivec2 q = ivec2(floor(from - 0.5));
		vec2 ft = fract(from - 0.5);
		vec4 held = vec4(texelFetch(prev_looks, q, 0).r, texelFetch(prev_looks, q + ivec2(1, 0), 0).r, texelFetch(prev_looks, q + ivec2(0, 1), 0).r, texelFetch(prev_looks, q + 1, 0).r);
		vec4 w = vec4((1.0 - ft.x) * (1.0 - ft.y), ft.x * (1.0 - ft.y), (1.0 - ft.x) * ft.y, ft.x * ft.y);
		if (all(greaterThan(held, vec4(0.0)))) {
			was = spline_at(from);
			looks = 16.0 * dot(held, w);
		} else {
			w *= vec4(greaterThan(held, vec4(0.0)));
			float have = w.x + w.y + w.z + w.w;
			if (have > 0.1) {
				was = (texelFetch(prev_mirror, q, 0) * w.x + texelFetch(prev_mirror, q + ivec2(1, 0), 0) * w.y + texelFetch(prev_mirror, q + ivec2(0, 1), 0) * w.z + texelFetch(prev_mirror, q + 1, 0) * w.w) / have;
				looks = 16.0 * dot(held, w);
			}
		}
		was.rgb *= f.exposed.x;
		was = squeeze(was);
		looks = any(isnan(was)) ? 0.0 : min(looks, way.z);
	}
	if (looks <= 0.0 && weights <= 0.0) {
		imageStore(looks_out, px, vec4(0.0)); // the resolve looks around
		return;
	}
	if (looks > 0.0) {
		// What the texels around don't show now went away.
		was = lo.x < 1e8 ? clamp(was, lo, hi) : was;
		sum = seen > 0.0 ? mix(was, sum / seen, min(seen, 1.0) / (looks + min(seen, 1.0))) : was;
	} else {
		sum = around / weights;
	}
	imageStore(mirror_out, px, round_hits(unsqueeze(sum)));
	imageStore(looks_out, px, vec4(clamp((looks + min(seen, 1.0)) / 16.0, 0.01, 1.0)));
}
)",
	// PASS_SHADOW_TILES: sorts the screen's 16x16 pixel tiles for PASS_SHADOW. Where last frame's samples there and in the
	// tiles around were all lit or all blocked, a ray per 2x2 pixels does; it still finds a shadow that comes in.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = @ROWS@, local_size_z = 1) in;
@COMMON@
@SHADOW_TILES@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D velocity_tex;
layout(set = 0, binding = 2) uniform usampler2D kinds_tex; // last frame's, as the next
layout(set = 0, binding = 3) uniform usampler2D prev_guide_tex;
layout(push_constant, std430) uniform Params {
	ivec4 info; // x: velocity_tex is valid
}
pc;

void main() {
	const ivec2 POINTS[5] = ivec2[](ivec2(8, 8), ivec2(1, 1), ivec2(14, 1), ivec2(1, 14), ivec2(14, 14));
	ivec2 tile = ivec2(gl_GlobalInvocationID.xy);
	ivec2 last = textureSize(kinds_tex, 0) - 1;
	if (any(greaterThan(tile, last))) {
		return;
	}
	uint kinds = 0u;
	bool known = true;
	for (int k = 0; k < 5 && known; k++) {
		ivec2 px = min(tile * 16 + POINTS[k], f.sizes.xy - 1);
		float depth = texelFetch(depth_tex, px, 0).r;
		float expected;
		vec2 pp = prev_pixel(depth > 0.0 ? view_from_pixel(vec2(px), depth, f.proj_info, f.clip.x, f.clip.y) : view_from_linear(vec2(px), 1e4, f.proj_info), expected);
		if (depth > 0.0 && pc.info.x != 0) {
			pp = vec2(px) + 0.5 + texelFetch(velocity_tex, px, 0).xy * vec2(f.sizes.xy);
		}
		known = on_screen(pp);
		if (known && depth > 0.0) {
			known = abs(unpackHalf2x16(texelFetch(prev_guide_tex, ivec2(pp), 0).r).x - expected) < 0.05 * expected;
		}
		for (int j = 0; j < 9 && known; j++) {
			kinds |= texelFetch(kinds_tex, clamp(ivec2(pp) / 16 + ivec2(j % 3, j / 3) - 1, ivec2(0), last), 0).r;
		}
	}
	for (int s = 0; s < f.shadow_lights.y; s++) {
		uint kind = (kinds >> uint(3 * s)) & 7u;
		known = known && (kind & (kind - 1u)) == 0u; // one kind at most
	}
	uint id = uint(tile.x) | (uint(tile.y) << 16u);
	if (known) {
		tiles.list[tiles.list.length() - 1 - int(atomicAdd(tiles.sparse.y, 1u))] = id;
	} else {
		tiles.list[atomicAdd(tiles.full.y, 1u)] = id;
	}
}
)",
};

const char *PASS_NAMES[23] = { "atrous", "reflect", "reflect temporal", "cache", "resolve", "reflect filter", "reference", "shadow", "shadow filter", "shadow prefilter", "bright", "pt trace", "cap", "pt hold", "volume", "fog", "fog blur", "volume filter", "along", "fog map blur", "reflect fog", "mirror", "shadow tiles" };

// The rows of each pass's 8 wide groups (@ROWS@): 4 where threads take different paths (mostly the tracing ones). AMD's
// drivers run a group of 32 as one wave of 32 rather than half of one of 64, and fewer threads wait for the longest.
const int SUN_MAP_SIZE = 256; // the fog's sun map, texels a side
const int GROUP_ROWS[23] = { 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 4, 8, 8, 4, 8, 4, 8, 4, 8, 8, 8, 4 };

struct FrameData {
	float view_to_world[16];
	float world_to_view[16];
	float world_to_prev_view[16];
	float proj_info[4];
	float prev_proj_info[4];
	float shift[4];
	float clip[4];
	int32_t sizes[4];
	float misc[4];
	float sun_direction[4];
	float sun_color[4];
	float ambient[4];
	int32_t counts[4];
	float omni_position[8][4];
	float omni_color[8][4];
	float spot_position[8][4];
	float spot_direction[8][4];
	float spot_color[8][4];
	float spot_cone[8][4];
	float reflect[4];
	float emit_center[64][4];
	float emit_x[64][4];
	float emit_y[64][4];
	float emit_z[64][4];
	float emit_color[64][4];
	float emit_box[64][4];
	float emit_cdf[16][4];
	uint32_t cache[4];
	float probe_x[8][4];
	float probe_y[8][4];
	float probe_z[8][4];
	float probe_core[8][4];
	int32_t probes[4];
	float sky[4];
	float sky_x[4];
	float sky_y[4];
	float sky_z[4];
	float sky_flat[4];
	float src_x[8][4];
	float src_y[8][4];
	float src_z[8][4];
	float src_box[8][4];
	float src_offset[8][4];
	float src_capture[8][4];
	int32_t srcs[4];
	float src_border[4];
	float traced_lo[8][4];
	float traced_hi[8][4];
	int32_t traced[4];
	int32_t counting[4];
	float shadow_light_pos[8][4];
	float shadow_light_dir[8][4];
	float shadow_light_size[2][4];
	int32_t shadow_lights[4];
	float light_size[5][4];
	float mover_lo[8][4];
	float mover_hi[8][4];
	int32_t movers[4];
	float nee[4];
	float fog_energy[5][4];
	float prev_fog[4];
	int32_t fog_quality[4];
	float tree_lo[4];
	float tree_step[4];
	float exposed[4];
	int32_t sun_planets[4];
	RendererRD::SunPlanetData planets[RendererRD::MAX_SUN_PLANETS];
	RendererRD::PlanetFogData fog;
	float fog_glow[4];
};

// Fast path tracing's tiles of update_fraction pixels (1, 2, 3, 4, 6, 8, 9 or 16), whose pixels take turns, one traced a
// frame in an order spreading the turns over the tile: r_tile gets its size and the pixel whose turn frame p_frame is.
void pt_tile(int p_fraction, uint32_t p_frame, int32_t *r_tile) {
	struct Tile {
		int fraction, w, h;
		uint8_t order[16]; // x + y * w
	};
	static const Tile tiles[] = {
		{ 1, 1, 1, { 0 } },
		{ 2, 2, 1, { 0, 1 } },
		{ 3, 3, 1, { 0, 2, 1 } },
		{ 4, 2, 2, { 0, 3, 1, 2 } },
		{ 6, 3, 2, { 0, 4, 2, 3, 1, 5 } },
		{ 8, 4, 2, { 0, 2, 5, 7, 1, 3, 4, 6 } },
		{ 9, 3, 3, { 0, 7, 5, 2, 6, 4, 3, 1, 8 } },
		{ 16, 4, 4, { 0, 10, 2, 8, 5, 15, 7, 13, 1, 11, 3, 9, 4, 14, 6, 12 } },
	};
	const Tile *t = &tiles[0];
	for (const Tile &c : tiles) {
		if (c.fraction <= p_fraction) {
			t = &c;
		}
	}
	const int at = t->order[p_frame % t->fraction];
	r_tile[0] = t->w;
	r_tile[1] = t->h;
	r_tile[2] = at % t->w;
	r_tile[3] = at / t->w;
}

// p_shift: a temporal anti-aliasing's, in pixels.
void projection_info(const Projection &p_projection, const Vector2 &p_shift, const Size2i &p_size, float *r_info) {
	r_info[0] = -2.0f / (p_size.x * p_projection.columns[0][0]);
	r_info[1] = -2.0f / (p_size.y * p_projection.columns[1][1]);
	r_info[2] = (1.0f - p_projection.columns[2][0]) / p_projection.columns[0][0] - p_shift.x * r_info[0];
	r_info[3] = (1.0f + p_projection.columns[2][1]) / p_projection.columns[1][1] - p_shift.y * r_info[1];
}

} // namespace

void PhysXGIEffect::set_settings(const ObjectID &p_node, const Snapshot &p_snapshot) {
	MutexLock lock(mutex);
	settings[p_node] = p_snapshot;
}

uint64_t PhysXGIEffect::get_debug_stats(uint32_t r_stats[STAT_COUNT]) {
	MutexLock lock(mutex);
	memcpy(r_stats, debug_stats, sizeof(debug_stats));
	return debug_stat_serial;
}

uint64_t PhysXGIEffect::get_debug_cells(LocalVector<DebugCell> &r_cells) {
	MutexLock lock(mutex);
	r_cells = debug_cells;
	return debug_cell_serial;
}

void PhysXGIEffect::_read_debug_cells(RenderingDevice *p_rd, const Vector3 &p_camera) {
	const Vector<uint8_t> keys = p_rd->buffer_get_data(cache_keys);
	const Vector<uint8_t> cells = p_rd->buffer_get_data(cache_cells);
	if (keys.size() < CACHE_SLOTS * (int)sizeof(uint32_t) || cells.size() < CACHE_SLOTS * 28 * (int)sizeof(float)) {
		return;
	}
	const uint32_t *k = reinterpret_cast<const uint32_t *>(keys.ptr());
	const float *c = reinterpret_cast<const float *>(cells.ptr());
	LocalVector<DebugCell> found;
	for (int i = 0; i < CACHE_SLOTS; i++) {
		if ((k[i] & 1u) == 0) { // empty, or a freed slot
			continue;
		}
		const float *cell = c + i * 28; // pos, normal, albedo, incoming, outgoing, cover, sources
		const Vector3 position(cell[0], cell[1], cell[2]);
		if (position.distance_squared_to(p_camera) > 40.0f * 40.0f) {
			continue;
		}
		DebugCell d;
		d.position = position;
		d.normal = Vector3(cell[4], cell[5], cell[6]);
		d.light = Color(cell[16], cell[17], cell[18]);
		uint32_t used;
		memcpy(&used, &cell[3], sizeof(used));
		d.idle = frame - used;
		found.push_back(d);
	}
	MutexLock lock(mutex);
	debug_cells = found;
	debug_cell_serial++;
}

void PhysXGIEffect::remove_settings(const ObjectID &p_node) {
	MutexLock lock(mutex);
	settings.erase(p_node);
}

void PhysXGIEffect::attach_world(World3D *p_world) {
	ERR_FAIL_NULL(p_world);
	worlds[p_world->get_instance_id()]++;
}

void PhysXGIEffect::detach_world(const ObjectID &p_world) {
	int *count = worlds.getptr(p_world);
	if (count == nullptr || --(*count) > 0) {
		return;
	}
	worlds.erase(p_world);
	if (const Ref<PhysXGIEffect> *effect = effects.getptr(p_world)) {
		PhysXCompositorEffects::uninstall(p_world, *effect);
		parked_effect = *effect;
		effects.erase(p_world);
	}
}

void PhysXGIEffect::install(World3D *p_world, Camera3D *p_camera) {
	ERR_FAIL_NULL(p_world);
	ERR_FAIL_COND(!worlds.has(p_world->get_instance_id()));
	PhysXCompositorEffects::install(p_world, p_camera, get_effect(p_world->get_instance_id()), PhysXCompositorEffects::ORDER_GI);
}

Ref<PhysXGIEffect> PhysXGIEffect::get_effect(const ObjectID &p_world) {
	Ref<PhysXGIEffect> &effect = effects[p_world];
	if (effect.is_null() && parked_effect.is_valid() && parked_effect->world == p_world) {
		effect = parked_effect;
		parked_effect.unref();
	}
	if (effect.is_null()) {
		effect.instantiate();
		effect->world = p_world;
	}
	return effect;
}

void PhysXGIEffect::free_shared() {
	effects.clear();
	parked_effect.unref();
	godot_physx_run_on_render_thread([]() {
		RenderingDevice *rd = RenderingServer::get_singleton() ? RenderingServer::get_singleton()->get_rendering_device() : nullptr;
		if (rd == nullptr) {
			return;
		}
		for (int i = 0; i < PASS_COUNT; i++) {
			for (RID *r : { &pipelines[i], &shaders[i], &mesh_walk_pipelines[i], &mesh_walk_shaders[i], &hardware_pipelines[i], &hardware_shaders[i] }) {
				if (r->is_valid()) {
					rd->free_rid(*r);
					*r = RID();
				}
			}
		}
		for (RID *r : { &linear_sampler, &mip_sampler, &repeat_sampler, &nearest_sampler }) {
			if (r->is_valid()) {
				rd->free_rid(*r);
				*r = RID();
			}
		}
	});
}

PhysXGIEffect::PhysXGIEffect() {
	set_effect_callback_type(EFFECT_CALLBACK_TYPE_PRE_OPAQUE);
	set_needs_normal_roughness(true);
	set_needs_motion_vectors(true);
	RenderingServer::get_singleton()->compositor_effect_set_flag(get_rid(), RSE::COMPOSITOR_EFFECT_FLAG_PROVIDES_GI, true);
	RenderingServer::get_singleton()->compositor_effect_set_flag(get_rid(), RSE::COMPOSITOR_EFFECT_FLAG_PROVIDES_FOG, true);
	RenderingServer::get_singleton()->compositor_effect_set_callback(get_rid(), RSE::COMPOSITOR_EFFECT_CALLBACK_TYPE_PRE_OPAQUE, callable_mp(this, &PhysXGIEffect::_render));
}

PhysXGIEffect::~PhysXGIEffect() {
	// Freed on the render thread, wherever the last reference goes.
	godot_physx_run_on_render_thread([this]() {
		RenderingDevice *rd = RenderingServer::get_singleton() ? RenderingServer::get_singleton()->get_rendering_device() : nullptr;
		if (rd == nullptr) {
			return;
		}
		_free_structures(rd);
		for (RID r : { data_buffer, primitive_buffer, cache_keys, cache_cells, bright_cells, geometry_buffer, mesh_textures, stats_buffer }) {
			if (r.is_valid()) {
				rd->free_rid(r);
			}
		}
	});
}

bool PhysXGIEffect::_traces(int p_pass) {
	return p_pass == PASS_REFLECT || p_pass == PASS_CACHE || p_pass == PASS_REFERENCE || p_pass == PASS_SHADOW || p_pass == PASS_PT_TRACE || p_pass == PASS_VOLUME || p_pass == PASS_FOG;
}

bool PhysXGIEffect::_make_shader(RenderingDevice *p_rd, int p_pass, Walk p_walk, RID &r_shader, RID &r_pipeline) {
	Ref<RDShaderFile> file;
	file.instantiate();
	// The sky's radiance map is an array (a layer per roughness) or one texture (a mip per roughness), as the
	// project sets it for Godot's own shaders.
	String defines = RendererSceneRenderRD::get_singleton()->is_using_radiance_octmap_array() ? "#define SKY_OCTMAP_ARRAY\n" : "";
	if (p_walk != WALK_SHAPES) {
		defines += "#define MESH_WALK\n";
	}
	if (p_walk == WALK_HARDWARE) {
		defines += "#define HARDWARE_RAYS\n";
	}
	String source = String(SHADERS[p_pass]).replace("@WORLD@", WORLD).replace("@CACHE@", CACHE).replace("@SHADOW_TILES@", SHADOW_TILES).replace("@COMMON@", defines + String(sun_planets_inc_shader_glsl) + COMMON).replace("@PLANET_FOG@", planet_fog_inc_shader_glsl).replace("@ROWS@", itos(GROUP_ROWS[p_pass])).replace("@SUN_MAP_SIZE@", itos(SUN_MAP_SIZE)).replace("@BRIGHT@", BRIGHT).replace("@FRESH@", FRESH).replace("@BRIGHT_SAMPLE@", BRIGHT_SAMPLE).replace("@SCREEN@", SCREEN);
	if (p_walk == WALK_HARDWARE) {
		source = source.replace("#version 450", "#version 460\n#extension GL_EXT_ray_query : require");
	}
	if (file->parse_versions_from_text(source) != OK) {
		// A compile error comes back as a parse error: its first lines say where.
		const String err = file->get_spirv().is_valid() ? file->get_spirv()->get_stage_compile_error(RD::SHADER_STAGE_COMPUTE).get_slicec('\n', 0) + " " + file->get_spirv()->get_stage_compile_error(RD::SHADER_STAGE_COMPUTE).get_slicec('\n', 1) : file->get_base_error();
		ERR_FAIL_V_MSG(false, vformat("PhysXGI: %s shader failed to parse: %s", PASS_NAMES[p_pass], err));
	}
	Ref<RDShaderSPIRV> spirv = file->get_spirv();
	ERR_FAIL_COND_V(spirv.is_null(), false);
	const String err = spirv->get_stage_compile_error(RD::SHADER_STAGE_COMPUTE);
	ERR_FAIL_COND_V_MSG(!err.is_empty(), false, vformat("PhysXGI: %s shader: %s", PASS_NAMES[p_pass], err));
	r_shader = p_rd->shader_create_from_spirv(file->get_spirv_stages());
	ERR_FAIL_COND_V(!r_shader.is_valid(), false);
	r_pipeline = p_rd->compute_pipeline_create(r_shader);
	ERR_FAIL_COND_V(!r_pipeline.is_valid(), false);
	return true;
}

bool PhysXGIEffect::_ensure_hardware_shaders(RenderingDevice *p_rd) {
	if (hardware_pipelines[PASS_PT_TRACE].is_valid() && !hardware_failed) {
		return true;
	}
	if (hardware_failed) {
		return false;
	}
	hardware_failed = true;
	for (int i = 0; i < PASS_COUNT; i++) {
		if (_traces(i) && !_make_shader(p_rd, i, WALK_HARDWARE, hardware_shaders[i], hardware_pipelines[i])) {
			return false;
		}
	}
	hardware_failed = false;
	return true;
}

void PhysXGIEffect::_free_structures(RenderingDevice *p_rd) {
	// The scene's before the meshes', theirs before the triangles they are made from.
	if (scene_structure.is_valid()) {
		p_rd->free_rid(scene_structure);
		scene_structure = RID();
	}
	for (const KeyValue<int, RID> &E : mesh_structures) {
		p_rd->free_rid(E.value);
	}
	mesh_structures.clear();
	for (const KeyValue<int, SkinnedStructure> &E : skinned_structures) {
		p_rd->free_rid(E.value.blas);
	}
	skinned_structures.clear();
	for (RID *r : { &structure_geometry, &structure_dynamic, &structure_slots }) {
		if (r->is_valid()) {
			p_rd->free_rid(*r);
			*r = RID();
		}
	}
	scene_structure_capacity = 0;
	structure_slots_capacity = 0;
	structure_geometry_version = structure_dynamic_version = structure_primitives_version = UINT64_MAX;
}

bool PhysXGIEffect::_update_structures(RenderingDevice *p_rd, const Snapshot &p_snapshot) {
	if (!p_rd->has_feature(RD::SUPPORTS_RAY_QUERY) || p_snapshot.primitive_count == 0 || !p_snapshot.mesh_walk) {
		return false;
	}
	const float *records = p_snapshot.primitives.ptr();
	for (int i = 0; i < p_snapshot.primitive_count; i++) {
		if (int(records[i * PRIMITIVE_FLOATS + 12] + 0.5f) != 5) {
			WARN_PRINT_ONCE("PXTGI: hardware_rays needs a scene of triangle meshes alone; a collision shape is traced, so the trees are walked.");
			return false;
		}
	}
	if (!_ensure_hardware_shaders(p_rd)) {
		return false;
	}
	if (p_snapshot.geometry_version != structure_geometry_version || p_snapshot.geometry.size() != structure_static_floats || p_snapshot.dynamic_geometry.size() != structure_dynamic_floats) {
		_free_structures(p_rd);
		const BitField<RD::BufferCreationBits> bits = RD::BUFFER_CREATION_DEVICE_ADDRESS_BIT | RD::BUFFER_CREATION_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT;
		if (!p_snapshot.geometry.is_empty()) {
			structure_geometry = p_rd->vertex_buffer_create(p_snapshot.geometry.size() * sizeof(float), p_snapshot.geometry.to_byte_array(), bits);
		}
		if (!p_snapshot.dynamic_geometry.is_empty()) {
			structure_dynamic = p_rd->vertex_buffer_create(p_snapshot.dynamic_geometry.size() * sizeof(float), p_snapshot.dynamic_geometry.to_byte_array(), bits);
		}
		structure_geometry_version = p_snapshot.geometry_version;
		structure_dynamic_version = p_snapshot.dynamic_version;
		structure_dynamic_last = p_snapshot.dynamic_geometry;
		structure_static_floats = p_snapshot.geometry.size();
		structure_dynamic_floats = p_snapshot.dynamic_geometry.size();
	}
	const int dynamic_at = structure_static_floats / 4; // where the skinned meshes' part starts, in vec4s
	const bool posed = p_snapshot.dynamic_version != structure_dynamic_version;
	if (!posed && p_snapshot.primitives_version == structure_primitives_version && scene_structure.is_valid()) {
		return true;
	}
	if (posed && structure_dynamic.is_valid()) {
		p_rd->buffer_update(structure_dynamic, 0, p_snapshot.dynamic_geometry.size() * sizeof(float), p_snapshot.dynamic_geometry.ptr());
	}
	structure_dynamic_version = p_snapshot.dynamic_version;
	auto make = [&](const LocalVector<Vector3i> &p_meshes, bool p_skinned) {
		LocalVector<RD::AccelerationStructureGeometry> geometries;
		for (const Vector3i &mesh : p_meshes) {
			RD::AccelerationStructureGeometry geometry;
			geometry.flags = RD::ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT;
			geometry.vertex_buffer = p_skinned ? structure_dynamic : structure_geometry;
			geometry.vertex_offset = (mesh.x - (p_skinned ? dynamic_at : 0)) * 4 * sizeof(float);
			geometry.vertex_stride = 4 * sizeof(float);
			geometry.vertex_count = mesh.y * 3;
			geometry.vertex_format = RD::DATA_FORMAT_R32G32B32_SFLOAT;
			geometries.push_back(geometry);
		}
		BitField<RD::AccelerationStructureFlagBits> flags = RD::ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT;
		if (p_skinned) {
			flags.set_flag(RD::ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT);
		}
		const RID blas = p_rd->blas_create(geometries, flags);
		ERR_FAIL_COND_V(!blas.is_valid() || p_rd->blas_build(blas) != OK, RID());
		return blas;
	};
	auto instance_of = [&](int p_slot, int p_at, const RID &p_blas) {
		const float *q = records + p_slot * PRIMITIVE_FLOATS;
		Transform3D to_local;
		for (int r = 0; r < 3; r++) {
			to_local.basis.rows[r] = Vector3(q[r * 4], q[r * 4 + 1], q[r * 4 + 2]);
			to_local.origin[r] = q[r * 4 + 3];
		}
		RD::AccelerationStructureInstance instance;
		instance.transform = to_local.affine_inverse();
		instance.id = p_at;
		instance.mask = q[23] >= 0.5f ? 0xFF : 0xFE; // the first bit: what trace_static_only sees
		instance.hit_sbt_range = int64_t(1) << 32; // ray queries have no hit shaders, but none at all is refused
		instance.flags = RD::ACCELERATION_STRUCTURE_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT;
		instance.blas = p_blas;
		return instance;
	};
	LocalVector<RD::AccelerationStructureInstance> instances;
	LocalVector<int32_t> slots;
	HashMap<int, LocalVector<Vector3i>> characters;
	for (int i = 0; i < p_snapshot.primitive_count; i++) {
		int first;
		memcpy(&first, &records[i * PRIMITIVE_FLOATS + 14], sizeof(int));
		if (first >= dynamic_at) {
			for (const Vector3i &range : p_snapshot.dynamic_mesh_ranges) {
				if (range.x == first) {
					characters[range.z].push_back(Vector3i(first, range.y, i));
					break;
				}
			}
			continue;
		}
		RID *blas = mesh_structures.getptr(first);
		if (blas == nullptr) {
			LocalVector<Vector3i> mesh;
			for (const Vector2i &range : p_snapshot.mesh_ranges) {
				if (range.x == first) {
					mesh.push_back(Vector3i(first, range.y, i));
					break;
				}
			}
			ERR_FAIL_COND_V(mesh.is_empty(), false);
			const RID made = make(mesh, false);
			ERR_FAIL_COND_V(!made.is_valid(), false);
			blas = &mesh_structures.insert(first, made)->value;
		}
		instances.push_back(instance_of(i, slots.size(), *blas));
		slots.push_back(i);
	}
	for (KeyValue<int, LocalVector<Vector3i>> &E : characters) {
		E.value.sort(); // by their first triangles: the records' order changes as the shapes' tree is built again
		SkinnedStructure &structure = skinned_structures[E.key];
		bool same = structure.meshes.size() == E.value.size();
		bool moved = false;
		for (uint32_t k = 0; k < E.value.size() && same; k++) {
			const Vector3i &mesh = E.value[k];
			same = mesh.x == structure.meshes[k].x && mesh.y == structure.meshes[k].y;
			const int at = (mesh.x - dynamic_at) * 4;
			moved = moved || (posed && memcmp(p_snapshot.dynamic_geometry.ptr() + at, structure_dynamic_last.ptr() + at, mesh.y * 12 * sizeof(float)) != 0);
		}
		if (!same) { // one of them came or went (hidden, say)
			if (structure.blas.is_valid()) {
				p_rd->free_rid(structure.blas);
			}
			structure.blas = make(E.value, true);
			ERR_FAIL_COND_V(!structure.blas.is_valid(), false);
		} else if (moved) {
			ERR_FAIL_COND_V(p_rd->blas_update(structure.blas) != OK, false);
		}
		structure.meshes = E.value;
		instances.push_back(instance_of(E.value[0].z, slots.size(), structure.blas));
		for (const Vector3i &mesh : E.value) {
			slots.push_back(mesh.z);
		}
	}
	structure_dynamic_last = p_snapshot.dynamic_geometry;
	if (int(slots.size()) > structure_slots_capacity) {
		if (structure_slots.is_valid()) {
			p_rd->free_rid(structure_slots);
		}
		structure_slots_capacity = MAX(int(slots.size()) * 3 / 2, 64);
		structure_slots = p_rd->storage_buffer_create(structure_slots_capacity * sizeof(int32_t));
	}
	p_rd->buffer_update(structure_slots, 0, slots.size() * sizeof(int32_t), slots.ptr());
	if (p_snapshot.primitive_count > scene_structure_capacity || !scene_structure.is_valid()) {
		if (scene_structure.is_valid()) {
			p_rd->free_rid(scene_structure);
		}
		scene_structure_capacity = MAX(p_snapshot.primitive_count * 3 / 2, 64);
		scene_structure = p_rd->tlas_create(scene_structure_capacity, RD::ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT);
		ERR_FAIL_COND_V(!scene_structure.is_valid(), false);
	}
	ERR_FAIL_COND_V(p_rd->tlas_build(scene_structure, instances) != OK, false);
	structure_primitives_version = p_snapshot.primitives_version;
	return true;
}

bool PhysXGIEffect::_ensure_shaders(RenderingDevice *p_rd) {
	if (nearest_sampler.is_valid()) { // made last
		return true;
	}
	if (shaders_failed) {
		return false;
	}
	shaders_failed = true;
	for (int i = 0; i < PASS_COUNT; i++) {
		// The tracing passes twice: walking the shapes alone, and the shapes and the meshes in one loop.
		if (!_make_shader(p_rd, i, WALK_SHAPES, shaders[i], pipelines[i]) || (_traces(i) && !_make_shader(p_rd, i, WALK_MESHES, mesh_walk_shaders[i], mesh_walk_pipelines[i]))) {
			return false;
		}
	}
	RD::SamplerState state;
	state.mag_filter = RD::SAMPLER_FILTER_LINEAR;
	state.min_filter = RD::SAMPLER_FILTER_LINEAR;
	state.repeat_u = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
	state.repeat_v = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
	linear_sampler = p_rd->sampler_create(state);
	state.mip_filter = RD::SAMPLER_FILTER_LINEAR; // a probe's capture, between its roughness levels
	mip_sampler = p_rd->sampler_create(state);
	state.repeat_u = state.repeat_v = RD::SAMPLER_REPEAT_MODE_REPEAT;
	repeat_sampler = p_rd->sampler_create(state);
	state.repeat_u = state.repeat_v = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
	state.mip_filter = RD::SAMPLER_FILTER_NEAREST;
	state.mag_filter = RD::SAMPLER_FILTER_NEAREST;
	state.min_filter = RD::SAMPLER_FILTER_NEAREST;
	nearest_sampler = p_rd->sampler_create(state);
	shaders_failed = false;
	return true;
}

bool PhysXGIEffect::_ensure(RenderingDevice *p_rd) {
	if (!_ensure_shaders(p_rd)) {
		return false;
	}
	if (data_buffer.is_valid()) {
		return true;
	}
	data_buffer = p_rd->uniform_buffer_create(sizeof(FrameData));
	{
		Vector<uint8_t> zeros;
		zeros.resize(CACHE_KEYS_SIZE * sizeof(uint32_t));
		zeros.fill(0);
		cache_keys = p_rd->storage_buffer_create(zeros.size(), zeros);
		cache_cells = p_rd->storage_buffer_create(CACHE_SLOTS * 7 * 4 * sizeof(float));
		// Vulkan hands memory back as it was: a ray reading a just-claimed cell must not take old contents for light.
		p_rd->buffer_clear(cache_cells, 0, CACHE_SLOTS * 7 * 4 * sizeof(float));
		Vector<uint8_t> list;
		list.resize(4 * sizeof(uint32_t) + BRIGHT_MAX * 12 * sizeof(float));
		list.fill(0);
		bright_cells = p_rd->storage_buffer_create(list.size(), list);
	}
	if (stats_buffer.is_null()) {
		Vector<uint8_t> zeros;
		zeros.resize(STAT_COUNT * sizeof(uint32_t));
		zeros.fill(0);
		stats_buffer = p_rd->storage_buffer_create(zeros.size(), zeros);
	}
	return true;
}

void PhysXGIView::free_data() {
	RenderingDevice *rd = RenderingDevice::get_singleton();
	if (rd == nullptr) {
		return;
	}
	for (RID *r : { &accum[0], &accum[1], &accum_depth[0], &accum_depth[1], &filtered[0], &filtered[1], &guide, &fill_reach, &reflect_trace, &reflect_accum[0], &reflect_accum[1], &reflect_guide[0], &reflect_guide[1], &reflect_filtered[0], &reflect_filtered[1], &front_reflect_trace, &front_reflect_accum[0], &front_reflect_accum[1], &front_reflect_guide[0], &front_reflect_guide[1], &front_reflect_filtered[0], &front_reflect_filtered[1], &shown[0], &shown[1], &thin_light, &reference_sum, &reference_reflect_sum, &shadow_raw, &shadow_sums, &shadow_guide[0], &shadow_guide[1], &shadow_history[0], &shadow_history[1], &shadow_kinds, &shadow_tiles, &shadow_tiles_head, &pt_age[0], &pt_age[1], &pt_nee[0], &pt_nee[1], &pt_older[0], &pt_older[1], &pt_slope[0], &pt_slope[1], &pt_older_slope[0], &pt_older_slope[1], &filtered_slope[0], &filtered_slope[1], &volume_probes, &volume_pasts, &volume_light[0], &volume_light[1], &volume_light[2], &volume_direction[0], &volume_direction[1], &volume_direction[2], &volume_shadow[0], &volume_shadow[1], &volume_shadow[2], &volume_reach[0], &volume_reach[1], &volume_reach[2], &volume_filtered[0], &volume_filtered[1], &volume_filtered[2], &volume_filtered[3], &volume_filtered[4], &volume_filtered[5], &fresh, &fresh_head, &pt_spread[0], &pt_spread[1], &fog_raw, &fog_screen[0], &fog_screen[1], &fog_depth[0], &fog_depth[1], &fog_map_raw, &fog_map, &sun_map, &reflect_reach, &reflect_ray, &reflect_fog, &reflect_fog_depth, &front_reflect_reach, &front_reflect_ray, &front_reflect_fog, &front_reflect_fog_depth, &mirror[0], &mirror[1], &mirror_looks[0], &mirror_looks[1], &mirror_way, &front_mirror[0], &front_mirror[1], &front_mirror_looks[0], &front_mirror_looks[1], &front_mirror_way }) {
		if (r->is_valid()) {
			rd->free_rid(*r);
			*r = RID();
		}
	}
	targets_for = Size2i();
	have_history = false;
	have_front_history = false;
	reference_samples = 0;
	shadow_layers = 0;
	shadow_layer_lights.clear();
}

void PhysXGIView::ensure(RenderingDevice *p_rd, const Size2i &p_frame, int p_trace_shift) {
	if (p_frame == targets_for && p_trace_shift == trace_shift && filtered[0].is_valid()) {
		return;
	}
	free_data();
	targets_for = p_frame;
	trace_shift = p_trace_shift;
	trace_size = Size2i(MAX(p_frame.x >> p_trace_shift, 1), MAX(p_frame.y >> p_trace_shift, 1));
	RD::TextureFormat tf;
	tf.format = RD::DATA_FORMAT_R16G16B16A16_SFLOAT;
	// Copy-to, so they can be cleared below.
	tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
	tf.width = trace_size.x;
	tf.height = trace_size.y;
	for (int i = 0; i < 2; i++) {
		accum[i] = p_rd->texture_create(tf, RD::TextureView());
		pt_nee[i] = p_rd->texture_create(tf, RD::TextureView());
		pt_older[i] = p_rd->texture_create(tf, RD::TextureView());
		pt_slope[i] = p_rd->texture_create(tf, RD::TextureView());
		pt_older_slope[i] = p_rd->texture_create(tf, RD::TextureView());
		filtered_slope[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	guide = p_rd->texture_create(tf, RD::TextureView());
	tf.format = RD::DATA_FORMAT_R16G16_SFLOAT;
	for (int i = 0; i < 2; i++) {
		pt_spread[i] = p_rd->texture_create(tf, RD::TextureView());
		p_rd->texture_clear(pt_spread[i], Color(0, 0, 0, 0), 0, 1, 0, 1);
	}
	{
		Vector<uint8_t> head;
		head.resize(8 * sizeof(uint32_t));
		head.fill(0);
		fresh_head = p_rd->storage_buffer_create(head.size(), head, RD::STORAGE_BUFFER_USAGE_DISPATCH_INDIRECT);
		// A group traces four of them, and a dispatch has at most 65535.
		const int texels = CLAMP(trace_size.x * trace_size.y / FRESH_SHARE, 4, 4 * 65535);
		fresh = p_rd->storage_buffer_create((8 + texels) * sizeof(uint32_t));
		p_rd->buffer_clear(fresh, 0, (8 + texels) * sizeof(uint32_t));
	}
	tf.format = RD::DATA_FORMAT_R32G32B32A32_SFLOAT; // the share that hit is smooth here: half floats would show steps
	for (int i = 0; i < 2; i++) {
		filtered[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	tf.format = RD::DATA_FORMAT_R16_SFLOAT;
	fill_reach = p_rd->texture_create(tf, RD::TextureView());
	tf.format = RD::DATA_FORMAT_R8_UNORM;
	for (int i = 0; i < 2; i++) {
		pt_age[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	// The history's depth, and its normal (packed): what a texel reads back must be the same surface.
	tf.format = RD::DATA_FORMAT_R32G32_SFLOAT;
	for (int i = 0; i < 2; i++) {
		accum_depth[i] = p_rd->texture_create(tf, RD::TextureView());
	}

	reflect_size = Size2i(MAX(p_frame.x / 2, 1), MAX(p_frame.y / 2, 1));
	tf.width = reflect_size.x;
	tf.height = reflect_size.y;
	tf.format = RD::DATA_FORMAT_R16G16B16A16_SFLOAT;
	for (int i = 0; i < 2; i++) {
		reflect_guide[i] = p_rd->texture_create(tf, RD::TextureView());
		front_reflect_guide[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	reflect_ray = p_rd->texture_create(tf, RD::TextureView());
	front_reflect_ray = p_rd->texture_create(tf, RD::TextureView());
	reflect_trace = p_rd->texture_create(tf, RD::TextureView());
	front_reflect_trace = p_rd->texture_create(tf, RD::TextureView());
	for (int i = 0; i < 2; i++) {
		reflect_filtered[i] = p_rd->texture_create(tf, RD::TextureView());
		front_reflect_filtered[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	tf.format = RD::DATA_FORMAT_R16_SFLOAT;
	reflect_reach = p_rd->texture_create(tf, RD::TextureView());
	front_reflect_reach = p_rd->texture_create(tf, RD::TextureView());
	tf.format = RD::DATA_FORMAT_R32G32B32A32_SFLOAT; // a history: full floats, as above
	for (int i = 0; i < 2; i++) {
		reflect_accum[i] = p_rd->texture_create(tf, RD::TextureView());
		front_reflect_accum[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	tf.width = (reflect_size.x + 1) / 2;
	tf.height = (reflect_size.y + 1) / 2;
	tf.format = RD::DATA_FORMAT_R16G16B16A16_SFLOAT;
	reflect_fog = p_rd->texture_create(tf, RD::TextureView());
	front_reflect_fog = p_rd->texture_create(tf, RD::TextureView());
	tf.format = RD::DATA_FORMAT_R32_SFLOAT;
	reflect_fog_depth = p_rd->texture_create(tf, RD::TextureView());
	front_reflect_fog_depth = p_rd->texture_create(tf, RD::TextureView());
	tf.format = RD::DATA_FORMAT_R16_SFLOAT;
	tf.width = p_frame.x;
	tf.height = p_frame.y;
	for (int i = 0; i < 2; i++) {
		shown[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	tf.format = RD::DATA_FORMAT_R32G32_UINT;
	thin_light = p_rd->texture_create(tf, RD::TextureView());
	// A new texture's memory isn't cleared on every driver (Vulkan hands back what was there, D3D12 mostly zeros): start
	// them all black, so nothing a pass reads before it's been written (a neighbor, the other history) is garbage.
	for (const RID &r : { pt_slope[0], pt_slope[1], pt_older_slope[0], pt_older_slope[1], filtered_slope[0], filtered_slope[1], accum[0], accum[1], accum_depth[0], accum_depth[1], filtered[0], filtered[1], guide, reflect_trace, reflect_accum[0], reflect_accum[1], reflect_guide[0], reflect_guide[1], reflect_filtered[0], reflect_filtered[1], front_reflect_trace, front_reflect_accum[0], front_reflect_accum[1], front_reflect_guide[0], front_reflect_guide[1], front_reflect_filtered[0], front_reflect_filtered[1], shown[0], shown[1], thin_light, pt_age[0], pt_age[1], pt_nee[0], pt_nee[1], pt_older[0], pt_older[1] }) {
		if (r.is_valid()) {
			p_rd->texture_clear(r, Color(0, 0, 0, 0), 0, 1, 0, 1);
		}
	}
}

void PhysXGIView::ensure_mirror(RenderingDevice *p_rd, RID *r_light, RID *r_looks, RID &r_way) {
	if (r_way.is_valid()) {
		return;
	}
	auto make = [&](RD::DataFormat p_format, const Size2i &p_size) {
		RD::TextureFormat tf;
		tf.format = p_format;
		tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
		tf.width = p_size.x;
		tf.height = p_size.y;
		const RID made = p_rd->texture_create(tf, RD::TextureView());
		p_rd->texture_clear(made, Color(0, 0, 0, 0), 0, 1, 0, 1);
		return made;
	};
	for (int i = 0; i < 2; i++) {
		r_light[i] = make(RD::DATA_FORMAT_R16G16B16A16_SFLOAT, targets_for);
		r_looks[i] = make(RD::DATA_FORMAT_R8_UNORM, targets_for);
	}
	r_way = make(RD::DATA_FORMAT_R16G16B16A16_SFLOAT, reflect_size);
}

void PhysXGIView::ensure_volume(RenderingDevice *p_rd) {
	if (volume_probes.is_valid()) {
		return;
	}
	const int probes = VOLUME_LEVELS * VOLUME_SIZE[0] * VOLUME_SIZE[1] * VOLUME_SIZE[2];
	Vector<uint8_t> zeros;
	zeros.resize(probes * 16 * sizeof(float));
	zeros.fill(0);
	volume_probes = p_rd->storage_buffer_create(zeros.size(), zeros);
	zeros.resize(probes * 24 * sizeof(float));
	zeros.fill(0);
	volume_pasts = p_rd->storage_buffer_create(zeros.size(), zeros);
	RD::TextureFormat tf;
	tf.texture_type = RD::TEXTURE_TYPE_3D;
	tf.format = RD::DATA_FORMAT_R16G16B16A16_SFLOAT;
	tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
	tf.width = VOLUME_SIZE[0];
	tf.height = VOLUME_SIZE[1];
	tf.depth = VOLUME_SIZE[2];
	for (int i = 0; i < VOLUME_LEVELS; i++) {
		volume_light[i] = p_rd->texture_create(tf, RD::TextureView());
		volume_direction[i] = p_rd->texture_create(tf, RD::TextureView());
		volume_reach[i] = p_rd->texture_create(tf, RD::TextureView());
		volume_filtered[i] = p_rd->texture_create(tf, RD::TextureView());
		volume_filtered[VOLUME_LEVELS + i] = p_rd->texture_create(tf, RD::TextureView());
		p_rd->texture_clear(volume_filtered[i], Color(0, 0, 0, 0), 0, 1, 0, 1);
		p_rd->texture_clear(volume_filtered[VOLUME_LEVELS + i], Color(0, 0, 0, 0), 0, 1, 0, 1);
		p_rd->texture_clear(volume_light[i], Color(0, 0, 0, 0), 0, 1, 0, 1);
		p_rd->texture_clear(volume_direction[i], Color(0, 0, 0, 0), 0, 1, 0, 1);
		p_rd->texture_clear(volume_reach[i], Color(0, 0, 0, 0), 0, 1, 0, 1);
	}
	tf.format = RD::DATA_FORMAT_R8G8B8A8_UNORM;
	for (int i = 0; i < VOLUME_LEVELS; i++) {
		volume_shadow[i] = p_rd->texture_create(tf, RD::TextureView());
		p_rd->texture_clear(volume_shadow[i], Color(0, 0, 0, 0), 0, 1, 0, 1);
	}
}

const Size2i PT_SPLIT = Size2i(4, 2); // PASS_PT_TRACE's SPLIT

void PhysXGIEffect::_dispatch(int p_stage, int p_pass, const Vector<RD::Uniform> &p_uniforms, const Size2i &p_size, const void *p_push, uint32_t p_push_size, const char *p_name) {
	Dispatch d;
	d.stage = p_stage;
	d.pass = p_pass;
	d.name = p_name != nullptr ? p_name : PASS_NAMES[p_pass];
	d.uniforms = p_uniforms;
	d.uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 9, data_buffer));
	d.uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 60, Vector<RID>({ nearest_sampler, prev_fog[0] })));
	d.uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 61, Vector<RID>({ nearest_sampler, prev_fog[1] })));
	d.groups = Size2i((p_size.x + 7) / 8, (p_size.y + GROUP_ROWS[p_pass] - 1) / GROUP_ROWS[p_pass]);
	ERR_FAIL_COND(p_push_size > sizeof(d.push));
	d.push_size = p_push_size;
	if (p_push_size > 0) {
		memcpy(d.push, p_push, p_push_size);
	}
	dispatches.push_back(d);
}

void PhysXGIEffect::_run_dispatches(RenderingDevice *p_rd, bool p_one_by_one) {
	LocalVector<RID> sets;
	for (int stage = 0; stage < STAGE_COUNT; stage++) {
		LocalVector<const Dispatch *> members;
		String name;
		for (const Dispatch &d : dispatches) {
			if (d.stage == stage) {
				members.push_back(&d);
				if (!name.contains(String(" ") + d.name)) { // the front layer's go by the same names
					name += (name.is_empty() ? "PXTGI " : " + ") + String(d.name);
				}
			}
		}
		if (members.is_empty()) {
			continue;
		}
		for (const Dispatch *d : members) {
			if (d->args.is_valid()) {
				p_rd->buffer_copy(d->args_from, d->args, 0, 0, 8 * sizeof(uint32_t));
			}
		}
		RD::ComputeListID list = RD::INVALID_ID;
		for (const Dispatch *d : members) {
			const bool walk_meshes = mesh_walk && mesh_walk_pipelines[d->pass].is_valid();
			const bool hardware = walk_meshes && (hardware_rays == 2 || (hardware_rays == 1 && d->pass == PASS_PT_TRACE));
			Vector<RD::Uniform> uniforms = d->uniforms;
			if (hardware) {
				uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_ACCELERATION_STRUCTURE, 62, scene_structure));
				uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 63, structure_slots));
			}
			const RID set = p_rd->uniform_set_create(uniforms, hardware ? hardware_shaders[d->pass] : (walk_meshes ? mesh_walk_shaders[d->pass] : shaders[d->pass]), 0);
			ERR_CONTINUE(!set.is_valid());
			sets.push_back(set);
			if (list == RD::INVALID_ID || p_one_by_one) {
				if (list != RD::INVALID_ID) {
					p_rd->compute_list_end();
				}
				// GPU timestamps (the visual profiler shows them): a stage's, or each pass's.
				p_rd->capture_timestamp(p_one_by_one ? String("PXTGI ") + d->name + (hardware ? " (hardware)" : "") : name);
				list = p_rd->compute_list_begin();
			}
			p_rd->compute_list_bind_compute_pipeline(list, hardware ? hardware_pipelines[d->pass] : (walk_meshes ? mesh_walk_pipelines[d->pass] : pipelines[d->pass]));
			p_rd->compute_list_bind_uniform_set(list, set, 0);
			if (d->push_size > 0) {
				p_rd->compute_list_set_push_constant(list, d->push, d->push_size);
			}
			if (d->args.is_valid()) {
				p_rd->compute_list_dispatch_indirect(list, d->args, d->args_offset);
			} else {
				p_rd->compute_list_dispatch(list, d->groups.x, d->groups.y, 1);
			}
		}
		if (list != RD::INVALID_ID) {
			p_rd->compute_list_end();
		}
	}
	for (const RID &set : sets) {
		p_rd->free_rid(set);
	}
	dispatches.clear();
}

void PhysXGIEffect::_render(int p_callback_type, const RenderData *p_render_data) {
	Snapshot s;
	{
		MutexLock lock(mutex);
		const Snapshot *found = nullptr;
		for (const KeyValue<ObjectID, Snapshot> &E : settings) {
			if (E.value.world == world) {
				found = &E.value;
				break;
			}
		}
		if (found == nullptr) {
			return;
		}
		s = *found;
	}
	if (p_render_data == nullptr) {
		return;
	}
	RenderSceneBuffersRD *buffers = Object::cast_to<RenderSceneBuffersRD>(p_render_data->get_render_scene_buffers().ptr());
	const RenderSceneData *scene = p_render_data->get_render_scene_data();
	RenderingDevice *rd = RenderingServer::get_singleton()->get_rendering_device();
	if (buffers == nullptr || scene == nullptr || rd == nullptr || !_ensure(rd)) {
		return;
	}
	static const StringName gi_scope = "rbgi", ambient_name = "ambient", reflection_name = "reflection";
	static const StringName clustered_scope = "forward_clustered", normal_name = "normal_roughness";
	if (!buffers->has_texture(clustered_scope, normal_name)) {
		return;
	}
	// The GI buffers, made as Godot's own GI step would (it doesn't run: this provides the GI).
	if (!buffers->has_texture(gi_scope, ambient_name)) {
		RendererRD::GI *gi = RendererSceneRenderRD::get_singleton()->get_gi();
		const bool half = gi->half_resolution;
		Size2i gi_size = buffers->get_internal_size();
		if (half) {
			gi_size.x >>= 1;
			gi_size.y >>= 1;
		}
		const uint32_t usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT;
		buffers->create_texture(gi_scope, ambient_name, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage_bits, RD::TEXTURE_SAMPLES_1, gi_size);
		buffers->create_texture(gi_scope, reflection_name, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage_bits, RD::TEXTURE_SAMPLES_1, gi_size);
		if (buffers->has_custom_data(gi_scope)) {
			Ref<RendererRD::GI::RenderBuffersGI> rbgi = buffers->get_custom_data(gi_scope);
			rbgi->using_half_size_gi = half;
		}
	}
	const Size2i size = buffers->get_internal_size();
	const RID ambient = buffers->get_texture(gi_scope, ambient_name);
	const RID reflection = buffers->get_texture(gi_scope, reflection_name);
	const RID normal = buffers->get_texture(clustered_scope, normal_name);
	const RID depth = buffers->get_depth_texture();
	// This frame's motion, written by the depth pre-pass (see set_needs_motion_vectors).
	const RID velocity = buffers->has_velocity_buffer(false) ? buffers->get_velocity_buffer(false) : RID();
	RID color = buffers->get_internal_texture(); // still last frame's image: the opaque pass hasn't run yet
	const RD::TextureFormat out_format = rd->texture_get_format(ambient);
	const Size2i out_size(out_format.width, out_format.height);
	// This viewport's targets and history.
	static const StringName view_scope = "pxtgi";
	Ref<PhysXGIView> view = buffers->has_custom_data(view_scope) ? Ref<PhysXGIView>(buffers->get_custom_data(view_scope)) : Ref<PhysXGIView>();
	if (view.is_null()) {
		view.instantiate();
		buffers->set_custom_data(view_scope, view);
	}
	PhysXGIView &v = *view.ptr();
	v.ensure(rd, size, s.trace_resolution);
	// A camera cut (PXTGI3D::reset_history): this view starts over, and once for all views, the cache too if asked.
	if (v.history_serial != s.history_serial) {
		v.history_serial = s.history_serial;
		v.have_history = false;
	}
	if (history_serial != s.history_serial) {
		history_serial = s.history_serial;
		if (s.cache_reset && cache_keys.is_valid()) {
			rd->buffer_clear(cache_keys, 0, CACHE_KEYS_SIZE * sizeof(uint32_t));
			rd->buffer_clear(cache_cells, 0, CACHE_SLOTS * 7 * 4 * sizeof(float));
		}
	}
	// No last frame yet (the first, or the first since the buffers were remade at a new size): Godot's image is a new
	// texture then, never drawn into, and on Vulkan holds whatever its memory did. Read as the light at the rays' hits,
	// that garbage would go into the radiance cache and spread from there for hundreds of frames; black instead.
	if (!v.have_history) {
		color = RendererRD::TextureStorage::get_singleton()->texture_rd_get_default(RendererRD::TextureStorage::DEFAULT_RD_TEXTURE_BLACK);
	}

	const Transform3D cam_transform = scene->get_cam_transform();
	// The raw projection, as Godot's own GI step uses it: get_cam_projection() already has the depth correction (and TAA
	// jitter) applied, which the depth linearisation below doesn't expect. The jitter goes into projection_info.
	const RenderSceneDataRD *scene_rd = Object::cast_to<RenderSceneDataRD>(scene);
	ERR_FAIL_NULL(scene_rd);
	const Projection projection = scene_rd->cam_projection;
	const Vector2 shift = scene_rd->taa_jitter * Vector2(size) * 0.5f;
	v.still_frames++;
	if (v.have_history && (cam_transform != v.prev_cam_transform || projection != v.prev_projection)) {
		unsettle();
		v.still_frames = 0;
	}
	if (!v.have_history) {
		v.prev_cam_transform = cam_transform;
		v.prev_projection = projection;
		v.prev_shift = shift;
	}
	FrameData data = {};
	RendererRD::MaterialStorage::store_transform(cam_transform, data.view_to_world);
	RendererRD::MaterialStorage::store_transform(cam_transform.affine_inverse(), data.world_to_view);
	RendererRD::MaterialStorage::store_transform(v.prev_cam_transform.affine_inverse(), data.world_to_prev_view);
	projection_info(projection, shift, size, data.proj_info);
	projection_info(v.prev_projection, v.prev_shift, size, data.prev_proj_info);
	data.shift[0] = shift.x - v.prev_shift.x;
	data.shift[1] = shift.y - v.prev_shift.y;
	data.clip[0] = projection.get_z_near();
	data.clip[1] = projection.get_z_far();
	data.clip[2] = v.prev_projection.get_z_near();
	data.clip[3] = v.prev_projection.get_z_far();
	data.sizes[0] = size.x;
	data.sizes[1] = size.y;
	data.sizes[2] = v.trace_size.x;
	data.sizes[3] = v.trace_size.y;
	data.misc[0] = (float)(frame++ % 4096);
	data.misc[1] = s.reflection_screen_distance;
	data.misc[2] = s.intensity;
	data.misc[3] = (float)s.debug;
	data.sun_direction[0] = s.sun_direction.x;
	data.sun_direction[1] = s.sun_direction.y;
	data.sun_direction[2] = s.sun_direction.z;
	data.sun_direction[3] = s.sun_color.get_luminance() > 0.0f ? 1.0f : 0.0f;
	// The camera's exposure, which Godot scales its lights and emission by (as the frame the screen rays read is).
	// Never 0: light kept at an exposure of 1 is divided by it.
	const float exposure = MAX(p_render_data->get_camera_attributes().is_valid() ? RSG::camera_attributes->camera_attributes_get_exposure_normalization_factor(p_render_data->get_camera_attributes()) : 1.0f, 1e-9f);
	data.exposed[0] = v.have_history ? exposure / v.prev_exposure : 1.0f;
	v.prev_exposure = exposure;
	data.sun_color[0] = s.sun_color.r * exposure;
	data.sun_color[1] = s.sun_color.g * exposure;
	data.sun_color[2] = s.sun_color.b * exposure;
	data.sun_color[3] = exposure;
	// The ambient light every surface patch gets (the environment's ambient colour, when that's its source), and what a
	// ray that leaves the scene sees: the sky, or the background colour (as Godot draws them, exposure and nits included).
	RID sky_map;
	bool fog_on = false; // the environment's or a planet's
	{
		RendererSceneRenderRD *scene_render = RendererSceneRenderRD::get_singleton();
		const RID env = p_render_data->get_environment();
		Color ambient_color(0, 0, 0);
		if (env.is_valid()) {
			if (scene_render->environment_get_ambient_source(env) == RSE::ENV_AMBIENT_SOURCE_COLOR) {
				ambient_color = scene_render->environment_get_ambient_light(env).srgb_to_linear() * scene_render->environment_get_ambient_light_energy(env);
			}
			const RSE::EnvironmentBG bg = scene_render->environment_get_background(env);
			const float bg_energy = scene_render->environment_get_bg_energy_multiplier(env);
			if (bg == RSE::ENV_BG_CLEAR_COLOR || bg == RSE::ENV_BG_COLOR) {
				// bg_intensity: the nits with physical light units, else 1.
				const float nits = scene_render->environment_get_bg_intensity(env);
				const Color c = (bg == RSE::ENV_BG_CLEAR_COLOR ? RSG::texture_storage->get_default_clear_color() : scene_render->environment_get_bg_color(env)).srgb_to_linear() * bg_energy * nits * exposure;
				data.sky_flat[0] = c.r;
				data.sky_flat[1] = c.g;
				data.sky_flat[2] = c.b;
			} else if (bg == RSE::ENV_BG_SKY) {
				const RID sky = scene_render->environment_get_sky(env);
				const RendererRD::SkyRD::Sky *sky_data = sky.is_valid() ? scene_render->get_sky()->get_sky(sky) : nullptr;
				if (sky_data && sky_data->radiance.is_valid()) {
					// The radiance map is baked at an exposure of its own (Godot's IBL normalization).
					float exposure_ibl = 1.0f;
					if (p_render_data->get_camera_attributes().is_valid()) {
						exposure_ibl = exposure * scene_render->environment_get_bg_intensity(env) / MAX(0.001f, scene_render->get_sky()->sky_get_baked_exposure(sky));
					}
					sky_map = sky_data->radiance;
					data.sky[0] = float(scene_render->get_roughness_layers() - 1);
					data.sky[1] = sky_data->uv_border_size;
					data.sky[2] = 1.0f - sky_data->uv_border_size * 2.0f;
					data.sky[3] = bg_energy * exposure_ibl;
					const Basis to_sky = scene_render->environment_get_sky_orientation(env).inverse();
					float *rows[3] = { data.sky_x, data.sky_y, data.sky_z };
					for (int k = 0; k < 3; k++) {
						rows[k][0] = to_sky.rows[k].x;
						rows[k][1] = to_sky.rows[k].y;
						rows[k][2] = to_sky.rows[k].z;
					}
				}
			}
		}
		data.ambient[0] = ambient_color.r;
		data.ambient[1] = ambient_color.g;
		data.ambient[2] = ambient_color.b;
	}
	if (sky_map.is_null()) {
		sky_map = RendererRD::TextureStorage::get_singleton()->texture_rd_get_default(RendererSceneRenderRD::get_singleton()->is_using_radiance_octmap_array() ? RendererRD::TextureStorage::DEFAULT_RD_TEXTURE_2D_ARRAY_BLACK : RendererRD::TextureStorage::DEFAULT_RD_TEXTURE_BLACK);
	}
	// Traced + probes: the reflection probes Godot draws this frame (those whose box the view reaches) and have been
	// captured. Their captures, in Godot's reflection atlas, colour the reflections' off-screen hits, and inside their box
	// fill in what the rays don't give (misses, the cutoff's fade, rougher surfaces) as Godot's own probe would.
	RID probe_atlas;
	if (s.reflection_mode == 3) {
		const RenderDataRD *render_data = Object::cast_to<RenderDataRD>(p_render_data);
		RendererRD::LightStorage *light_storage = RendererRD::LightStorage::get_singleton();
		if (render_data && render_data->reflection_atlas.is_valid() && render_data->reflection_probes) {
			const float border = light_storage->reflection_atlas_get_border_size(render_data->reflection_atlas);
			data.src_border[0] = border;
			data.src_border[1] = 1.0f - border * 2.0f;
			data.src_border[2] = float(RendererSceneRenderRD::get_singleton()->get_roughness_layers() - 1);
			int count = 0;
			for (uint64_t i = 0; i < render_data->reflection_probes->size() && count < 8; i++) {
				const RID instance = (*render_data->reflection_probes)[i];
				const int layer = light_storage->reflection_probe_instance_get_atlas_index(instance);
				if (layer < 0) {
					continue;
				}
				const RID probe = light_storage->reflection_probe_instance_get_probe(instance);
				const Transform3D xf = light_storage->reflection_probe_instance_get_transform(instance);
				const Transform3D to_box = xf.affine_inverse();
				const Vector3 extents = light_storage->reflection_probe_get_size(probe) * 0.5f;
				const Vector3 offset = light_storage->reflection_probe_get_origin_offset(probe);
				const Vector3 capture = xf.xform(offset);
				float *rows[3] = { data.src_x[count], data.src_y[count], data.src_z[count] };
				for (int k = 0; k < 3; k++) {
					rows[k][0] = to_box.basis.rows[k].x;
					rows[k][1] = to_box.basis.rows[k].y;
					rows[k][2] = to_box.basis.rows[k].z;
					rows[k][3] = to_box.origin[k];
				}
				data.src_box[count][0] = extents.x;
				data.src_box[count][1] = extents.y;
				data.src_box[count][2] = extents.z;
				data.src_box[count][3] = float(layer * 2 + (light_storage->reflection_probe_is_box_projection(probe) ? 1 : 0));
				data.src_offset[count][0] = offset.x;
				data.src_offset[count][1] = offset.y;
				data.src_offset[count][2] = offset.z;
				// Captured at an exposure of its own, as Godot's own reflection scales it.
				data.src_offset[count][3] = p_render_data->get_camera_attributes().is_valid() ? exposure / MAX(0.001f, light_storage->reflection_probe_get_baked_exposure(probe)) : 1.0f;
				data.src_capture[count][0] = capture.x;
				data.src_capture[count][1] = capture.y;
				data.src_capture[count][2] = capture.z;
				data.src_capture[count][3] = light_storage->reflection_probe_get_blend_distance(probe);
				count++;
			}
			data.srcs[0] = count;
			if (count > 0) {
				probe_atlas = light_storage->reflection_atlas_get_texture(render_data->reflection_atlas);
			}
		}
	}
	if (probe_atlas.is_null()) {
		data.srcs[0] = 0;
		probe_atlas = RendererRD::TextureStorage::get_singleton()->texture_rd_get_default(RendererRD::TextureStorage::DEFAULT_RD_TEXTURE_2D_ARRAY_BLACK);
	}
	data.ambient[3] = s.world_distance;
	data.counts[0] = s.primitive_count;
	// The shapes' tree goes after the geometry (its first vec4 is never the buffer's: see below).
	const int tree_at = 1 + (s.geometry.size() + s.dynamic_geometry.size()) / 4;
	data.counts[1] = s.nodes.is_empty() ? 0 : tree_at;
	if (!s.nodes.is_empty()) {
		memcpy(data.tree_lo, s.nodes.ptr(), sizeof(data.tree_lo));
		memcpy(data.tree_step, s.nodes.ptr() + 4, sizeof(data.tree_step));
	}
	data.counts[2] = s.omni_count;
	data.counts[3] = s.spot_count;
	for (int i = 0; i < s.spot_count; i++) {
		data.spot_position[i][0] = s.spot_position[i].x;
		data.spot_position[i][1] = s.spot_position[i].y;
		data.spot_position[i][2] = s.spot_position[i].z;
		data.spot_position[i][3] = s.spot_inv_range[i];
		data.spot_direction[i][0] = s.spot_direction[i].x;
		data.spot_direction[i][1] = s.spot_direction[i].y;
		data.spot_direction[i][2] = s.spot_direction[i].z;
		data.spot_direction[i][3] = s.spot_cos_angle[i];
		data.spot_color[i][0] = s.spot_color[i].r * exposure;
		data.spot_color[i][1] = s.spot_color[i].g * exposure;
		data.spot_color[i][2] = s.spot_color[i].b * exposure;
		data.spot_color[i][3] = s.spot_attenuation[i];
		data.spot_cone[i][0] = s.spot_cone_attenuation[i];
		data.light_size[2 + i / 4][i % 4] = s.spot_size[i];
		data.fog_energy[2 + i / 4][i % 4] = s.spot_fog[i];
	}
	data.light_size[4][0] = s.sun_size;
	data.fog_energy[4][0] = s.sun_fog;
	mesh_walk = s.mesh_walk;
	data.reflect[0] = (float)s.reflection_mode;
	data.reflect[1] = s.reflection_cutoff;
	data.reflect[2] = (float)s.emissive_count;
	data.reflect[3] = (float)MIN(s.light_change_age, 1 << 16);
	float running = 0.0f;
	for (int i = 0; i < s.emissive_count; i++) {
		const Vector3 c = s.emissive_center[i];
		data.emit_center[i][0] = c.x;
		data.emit_center[i][1] = c.y;
		data.emit_center[i][2] = c.z;
		data.emit_center[i][3] = (float)s.emissive_slot[i];
		running += s.emissive_pick[i];
		data.emit_cdf[i / 4][i % 4] = i == s.emissive_count - 1 ? 1.0f : running;
		float *axes[3] = { data.emit_x[i], data.emit_y[i], data.emit_z[i] };
		for (int k = 0; k < 3; k++) {
			axes[k][0] = s.emissive_axis[i][k].x;
			axes[k][1] = s.emissive_axis[i][k].y;
			axes[k][2] = s.emissive_axis[i][k].z;
			axes[k][3] = s.emissive_facing[i][k]; // the axes' w: which way a one-sided glow faces
		}
		data.emit_color[i][0] = s.emissive_color[i].r * exposure;
		data.emit_color[i][1] = s.emissive_color[i].g * exposure;
		data.emit_color[i][2] = s.emissive_color[i].b * exposure;
		const Vector3 lens(s.emissive_axis[i][0].length(), s.emissive_axis[i][1].length(), s.emissive_axis[i][2].length());
		data.emit_color[i][3] = (lens + Vector3(0.031, 0.031, 0.031)).length_squared();
		// A one-sided glow (a panel, a strip) has only the face whose axis lines up best with the way it faces: for a
		// flat box, its flat axis.
		int front = -1;
		if (s.emissive_facing[i].length_squared() > 0.5f) {
			Vector3 al;
			for (int a = 0; a < 3; a++) {
				al[a] = Math::abs(s.emissive_facing[i].dot(s.emissive_axis[i][a])) / MAX(lens[a], 1e-6f);
			}
			for (int a = 0; a < 3; a++) {
				if (lens[a] < 1e-5f) {
					al[a] = 2.0f;
					break;
				}
			}
			front = al.max_axis_index();
		}
		data.emit_box[i][0] = lens.x;
		data.emit_box[i][1] = lens.y;
		data.emit_box[i][2] = lens.z;
		data.emit_box[i][3] = (float)front;
	}
	data.cache[0] = frame;
	data.cache[1] = CACHE_SLOTS - 1;
	data.cache[2] = s.multi_bounce ? 1 : 0;
	data.cache[3] = s.rays_per_texel;
	data.traced[0] = s.traced_count;
	for (int i = 0; i < s.traced_count; i++) {
		for (int a = 0; a < 3; a++) {
			data.traced_lo[i][a] = s.traced_lo[i][a];
			data.traced_hi[i][a] = s.traced_hi[i][a];
		}
	}
	data.movers[0] = s.mover_count;
	data.movers[1] = s.cache_history;
	for (int i = 0; i < s.mover_count; i++) {
		for (int a = 0; a < 3; a++) {
			data.mover_lo[i][a] = s.mover_lo[i][a];
			data.mover_hi[i][a] = s.mover_hi[i][a];
		}
		data.mover_lo[i][3] = s.mover_step[i];
	}
	data.probes[0] = s.probe_count;
	if (s.debug_view == 3) {
		data.counting[0] = 1;
		rd->buffer_clear(stats_buffer, 0, STAT_COUNT * sizeof(uint32_t));
	}
	for (int i = 0; i < s.probe_count; i++) {
		const Transform3D &t = s.probe_to_local[i];
		for (int k = 0; k < 3; k++) {
			float *row = k == 0 ? data.probe_x[i] : (k == 1 ? data.probe_y[i] : data.probe_z[i]);
			row[0] = t.basis.rows[k].x;
			row[1] = t.basis.rows[k].y;
			row[2] = t.basis.rows[k].z;
			row[3] = t.origin[k];
		}
		data.probe_core[i][0] = s.probe_core[i].x;
		data.probe_core[i][1] = s.probe_core[i].y;
		data.probe_core[i][2] = s.probe_core[i].z;
		data.probe_core[i][3] = (float)s.probe_overrides[i];
	}
	for (int i = 0; i < s.omni_count; i++) {
		data.omni_position[i][0] = s.omni_position[i].x;
		data.omni_position[i][1] = s.omni_position[i].y;
		data.omni_position[i][2] = s.omni_position[i].z;
		data.omni_position[i][3] = s.omni_inv_range[i];
		data.omni_color[i][0] = s.omni_color[i].r * exposure;
		data.omni_color[i][1] = s.omni_color[i].g * exposure;
		data.omni_color[i][2] = s.omni_color[i].b * exposure;
		data.omni_color[i][3] = s.omni_attenuation[i];
		data.light_size[i / 4][i % 4] = s.omni_size[i];
		data.fog_energy[i / 4][i % 4] = s.omni_fog[i];
	}
	// Traced shadows: the emissives lit as lights (the brightest, first in their order), then the lights this view draws
	// whose shadows PXTGI traces, the suns first, then the nearest. Each gets a layer of the mask here, before Godot fills
	// its light buffers for the view (one left over is drawn unshadowed).
	const int emissive_lights = MIN(MIN(s.emissive_lights, s.emissive_count), Snapshot::MAX_EMISSIVE_LIGHTS);
	int shadow_count = 0;
	int soft_count = 0;
	LocalVector<uint64_t> soft_lights; // what each soft layer is for, in order: a light's RID, or an emissive's id (top bit set)
	for (int i = 0; i < emissive_lights; i++) {
		const Vector3 c = s.emissive_center[i];
		data.shadow_light_pos[i][0] = c.x;
		data.shadow_light_pos[i][1] = c.y;
		data.shadow_light_pos[i][2] = c.z;
		data.shadow_light_pos[i][3] = 1e9f;
		data.shadow_light_dir[i][3] = -2.0f;
		// Its size, for the penumbrae: the sphere around its box.
		data.shadow_light_size[i / 4][i % 4] = Vector3(s.emissive_axis[i][0].length(), s.emissive_axis[i][1].length(), s.emissive_axis[i][2].length()).length();
		soft_lights.push_back((uint64_t(1) << 63) | s.emissive_id[i]);
	}
	shadow_count = emissive_lights;
	soft_count = emissive_lights;
	// The other emissives' direct light, sampled by every pixel each frame in a layer they share and filtered as a soft
	// light's; the resolve adds their exact light times it. The filter takes the light to be the brightest of them (its
	// size and place).
	data.nee[0] = -1.0f;
	if (s.emissive_count > emissive_lights) {
		const int e = emissive_lights;
		data.shadow_light_pos[e][0] = s.emissive_center[e].x;
		data.shadow_light_pos[e][1] = s.emissive_center[e].y;
		data.shadow_light_pos[e][2] = s.emissive_center[e].z;
		data.shadow_light_pos[e][3] = 1e9f;
		data.shadow_light_dir[e][3] = -2.0f;
		data.shadow_light_size[e / 4][e % 4] = Vector3(s.emissive_axis[e][0].length(), s.emissive_axis[e][1].length(), s.emissive_axis[e][2].length()).length();
		// A sample's light is at most about twice its emissive's glow over its share: the weights scaled by the largest.
		const float skipped = e > 0 ? data.emit_cdf[(e - 1) / 4][(e - 1) % 4] : 0.0f;
		float scale = 0.0f;
		for (int i = e; i < s.emissive_count; i++) {
			const float share = s.emissive_pick[i] / MAX(1.0f - skipped, 1e-6f);
			if (share > 0.0f) {
				scale = MAX(scale, (0.2126f * data.emit_color[i][0] + 0.7152f * data.emit_color[i][1] + 0.0722f * data.emit_color[i][2]) / share);
			}
		}
		data.nee[0] = (float)e;
		data.nee[1] = scale > 0.0f ? 1.0f / scale : 0.0f;
		soft_lights.push_back(uint64_t(1) << 62);
		shadow_count++;
		soft_count++;
	}
	const int scene_shadows = shadow_count; // the scene's lights' layers follow the emissives'
	{
		RendererRD::LightStorage *light_storage = RendererRD::LightStorage::get_singleton();
		const RenderDataRD *render_data = Object::cast_to<RenderDataRD>(p_render_data);
		LocalVector<Pair<float, RID>> lights;
		if (render_data != nullptr && render_data->lights != nullptr) {
			for (uint64_t i = 0; i < render_data->lights->size(); i++) {
				const RID instance = (*render_data->lights)[i];
				if (!light_storage->owns_light_instance(instance)) {
					continue;
				}
				const RID base = light_storage->light_instance_get_base_light(instance);
				const RSE::LightType type = light_storage->light_get_type(base);
				if (!light_storage->light_is_traced_shadow(base) || type == RSE::LIGHT_AREA) {
					continue;
				}
				const float order = type == RSE::LIGHT_DIRECTIONAL ? -1.0f : light_storage->light_instance_get_base_transform(instance).origin.distance_to(cam_transform.origin);
				lights.push_back(Pair<float, RID>(order, instance));
			}
		}
		lights.sort_custom<PairSort<float, RID>>();
		// The lights with a size first: their layers are the filtered ones.
		auto light_size = [&](RID p_instance) {
			const RID base = light_storage->light_instance_get_base_light(p_instance);
			const float size = MAX(light_storage->light_get_param(base, RSE::LIGHT_PARAM_SIZE), 0.0f);
			return light_storage->light_get_type(base) == RSE::LIGHT_DIRECTIONAL ? Math::sin(Math::deg_to_rad(MIN(size, 180.0f)) * 0.5f) : size;
		};
		LocalVector<RID> traced;
		int soft_traced = 0;
		for (const Pair<float, RID> &l : lights) {
			if ((int)traced.size() + shadow_count == MAX_TRACED_SHADOWS) {
				light_storage->light_set_traced_shadow_layer(light_storage->light_instance_get_base_light(l.second), -1);
			} else if (light_size(l.second) > 0.0f) {
				traced.insert(soft_traced++, l.second);
			} else {
				traced.push_back(l.second);
			}
		}
		soft_count += soft_traced;
		for (const RID &instance : traced) {
			const RID base = light_storage->light_instance_get_base_light(instance);
			const Transform3D xf = light_storage->light_instance_get_base_transform(instance);
			const RSE::LightType type = light_storage->light_get_type(base);
			const Vector3 back = xf.basis.get_column(2).normalized();
			float *pos = data.shadow_light_pos[shadow_count];
			float *dir = data.shadow_light_dir[shadow_count];
			data.shadow_light_size[shadow_count / 4][shadow_count % 4] = light_size(instance);
			if (shadow_count < soft_count) {
				soft_lights.push_back(base.get_id());
			}
			if (type == RSE::LIGHT_DIRECTIONAL) {
				pos[0] = back.x;
				pos[1] = back.y;
				pos[2] = back.z;
				pos[3] = 0.0f;
			} else {
				pos[0] = xf.origin.x;
				pos[1] = xf.origin.y;
				pos[2] = xf.origin.z;
				pos[3] = MAX(light_storage->light_get_param(base, RSE::LIGHT_PARAM_RANGE), 0.001f);
			}
			dir[0] = -back.x;
			dir[1] = -back.y;
			dir[2] = -back.z;
			dir[3] = type == RSE::LIGHT_SPOT ? Math::cos(Math::deg_to_rad(light_storage->light_get_param(base, RSE::LIGHT_PARAM_SPOT_ANGLE))) : -2.0f;
			light_storage->light_set_traced_shadow_layer(base, shadow_count);
			shadow_count++;
		}
		data.shadow_lights[0] = shadow_count;
		data.shadow_lights[1] = soft_count;
		data.shadow_lights[3] = emissive_lights;
	}
	// Last frame's fog (v.current is still last frame's), if it drew some at this size and scale (a new scale makes the
	// fog's textures anew below, freeing these).
	const bool had_fog = v.have_history && v.fog_drawn[v.current] && s.fog_scale == v.fog_scale && v.fog_size == Size2i((size.x + v.fog_scale - 1) / v.fog_scale, (size.y + v.fog_scale - 1) / v.fog_scale);
	prev_fog[0] = had_fog ? v.fog_screen[v.current] : depth;
	prev_fog[1] = had_fog ? v.fog_depth[v.current] : depth;
	data.prev_fog[0] = had_fog ? 1.0f : 0.0f;
	data.prev_fog[1] = v.fog_scale;
	const bool sun_map = s.sun_color.get_luminance() > 0.0f && s.sun_fog > 0.0f && s.fog_sun_map;
	data.fog_quality[0] = s.fog_steps;
	data.fog_quality[1] = sun_map ? 1 : 0;
	{
		// The planets around the sun's light, and the fog: the nearest planet's that has some, else the environment's.
		RendererRD::LightStorage *light_storage = RendererRD::LightStorage::get_singleton();
		const RenderDataRD *render_data = Object::cast_to<RenderDataRD>(p_render_data);
		if (render_data != nullptr && render_data->lights != nullptr) {
			for (uint64_t i = 0; i < render_data->lights->size(); i++) {
				const RID instance = (*render_data->lights)[i];
				if (light_storage->owns_light_instance(instance) && light_storage->light_instance_get_base_light(instance) == s.sun_light) {
					// The light's own, which may differ from its node's.
					const Vector3 to_sun = light_storage->light_instance_get_base_transform(instance).basis.get_column(2).normalized();
					for (int k = 0; k < 3; k++) {
						data.sun_direction[k] = to_sun[k];
					}
				}
			}
		}
		const Vector3 to_sun(data.sun_direction[0], data.sun_direction[1], data.sun_direction[2]);
		const Vector3 eye = cam_transform.origin;
		const PackedVector4Array planets = light_storage->owns_light(s.sun_light) ? light_storage->light_directional_get_planets(s.sun_light) : PackedVector4Array();
		data.sun_planets[0] = RendererRD::LightStorage::sun_planets(planets, eye, to_sun, Basis(), data.planets);

		RendererSceneRenderRD *scene_render = RendererSceneRenderRD::get_singleton();
		const RID env = p_render_data->get_environment();
		if (env.is_valid() && scene_render->environment_get_volumetric_fog_enabled(env)) {
			fog_on = true;
			data.fog.layer[0] = scene_render->environment_get_volumetric_fog_density(env);
			data.fog.layer[1] = 1e12f;
			const Color glow = scene_render->environment_get_volumetric_fog_emission(env).srgb_to_linear() * scene_render->environment_get_volumetric_fog_emission_energy(env);
			const Color albedo = scene_render->environment_get_volumetric_fog_scattering(env).srgb_to_linear();
			for (int k = 0; k < 3; k++) {
				data.fog_glow[k] = glow[k];
				data.fog.color[k] = albedo[k];
			}
			data.fog.up[1] = 1.0f;
			data.fog.up[3] = scene_render->environment_get_volumetric_fog_anisotropy(env);
		}
		// A planet's own, in place of the environment's. Godot's lights are pi times as bright as the trace's (light_strength).
		if (RendererRD::LightStorage::planet_fog(planets, eye, to_sun, Math::PI * Vector3(data.sun_color[0], data.sun_color[1], data.sun_color[2]), Basis(), data.fog)) {
			fog_on = true;
			data.sun_planets[1] = 1;
			data.fog_glow[0] = data.fog_glow[1] = data.fog_glow[2] = 0.0f;
			if (v.have_history && v.fog_by_formula) {
				data.prev_fog[0] = 2.0f;
			}
		}
	}
	rd->buffer_update(data_buffer, 0, sizeof(data), &data);

	// The shapes, grown as needed (an empty buffer can't be bound: at least one); sent only when they changed.
	const bool send_primitives = s.primitives_version != primitives_uploaded;
	primitives_uploaded = s.primitives_version;
	if (s.primitive_count > primitive_capacity || primitive_buffer.is_null()) {
		if (primitive_buffer.is_valid()) {
			rd->free_rid(primitive_buffer);
		}
		primitive_capacity = MAX(s.primitive_count, 64);
		primitive_buffer = rd->storage_buffer_create(primitive_capacity * PRIMITIVE_FLOATS * sizeof(float));
		primitives_uploaded = UINT64_MAX;
	}
	if ((send_primitives || primitives_uploaded == UINT64_MAX) && s.primitive_count > 0) {
		rd->buffer_update(primitive_buffer, 0, s.primitive_count * PRIMITIVE_FLOATS * sizeof(float), s.primitives.ptr());
	}
	if (primitives_uploaded == UINT64_MAX) {
		primitives_uploaded = s.primitives_version;
	}
	// The geometry, after it the traced meshes' part, a vec4 to spare, then the shapes' tree: the whole buffer made again
	// when the geometry changes, a part's size does or the tree outgrows it, else the traced part and the tree rewritten
	// when they change (every frame they move).
	const int64_t tree_offset = int64_t(tree_at) * 4 * sizeof(float);
	bool send_tree = send_primitives;
	if (s.geometry_version != geometry_uploaded || geometry_buffer.is_null() || s.geometry.size() != geometry_static_floats || s.dynamic_geometry.size() != geometry_dynamic_floats || s.nodes.size() > tree_capacity) {
		if (geometry_buffer.is_valid()) {
			rd->free_rid(geometry_buffer);
		}
		tree_capacity = MAX(int(s.nodes.size()) * 3 / 2, 256);
		Vector<uint8_t> bytes;
		bytes.resize(tree_offset + tree_capacity * sizeof(float));
		bytes.fill(0);
		if (s.geometry.size() > 0) {
			memcpy(bytes.ptrw(), s.geometry.ptr(), s.geometry.size() * sizeof(float));
		}
		if (s.dynamic_geometry.size() > 0) {
			memcpy(bytes.ptrw() + s.geometry.size() * sizeof(float), s.dynamic_geometry.ptr(), s.dynamic_geometry.size() * sizeof(float));
		}
		geometry_buffer = rd->storage_buffer_create(bytes.size(), bytes);
		geometry_uploaded = s.geometry_version;
		dynamic_uploaded = s.dynamic_version;
		geometry_static_floats = s.geometry.size();
		geometry_dynamic_floats = s.dynamic_geometry.size();
		send_tree = true;
	} else if (s.dynamic_version != dynamic_uploaded && s.dynamic_geometry.size() > 0) {
		rd->buffer_update(geometry_buffer, s.geometry.size() * sizeof(float), s.dynamic_geometry.size() * sizeof(float), s.dynamic_geometry.ptr());
		dynamic_uploaded = s.dynamic_version;
	}
	if (send_tree && s.nodes.size() > 0) {
		rd->buffer_update(geometry_buffer, tree_offset, s.nodes.size() * sizeof(float), s.nodes.ptr());
	}

	hardware_rays = 0;
	if (s.hardware_rays > 0) {
		rd->capture_timestamp("PXTGI structures");
		if (_update_structures(rd, s)) {
			hardware_rays = s.hardware_rays;
		}
	}

	if (s.mesh_textures.size() != mesh_textures_held) {
		if (mesh_textures.is_valid()) {
			rd->free_rid(mesh_textures);
			mesh_textures = RID();
		}
		mesh_textures_held = s.mesh_textures.size();
		if (mesh_textures_held > 0) {
			RD::TextureFormat tf;
			tf.format = RD::DATA_FORMAT_R8G8B8A8_SRGB;
			tf.texture_type = RD::TEXTURE_TYPE_2D_ARRAY;
			tf.width = tf.height = Snapshot::TEXTURE_SIDE;
			tf.array_layers = mesh_textures_held;
			tf.mipmaps = Image::get_image_required_mipmaps(tf.width, tf.height, Image::FORMAT_RGBA8) + 1;
			tf.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT;
			mesh_textures = rd->texture_create(tf, RD::TextureView(), s.mesh_textures);
		}
	}

	auto sampled = [&](int p_binding, const RID &p_sampler, const RID &p_texture) {
		return RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, p_binding, Vector<RID>({ p_sampler, p_texture }));
	};
	const int prev = v.current;
	v.current = 1 - v.current;
	v.fog_drawn[v.current] = false;

	// PASS_FOG's parameters and what each of its marches binds, kept for the reflections' (while fog_marches).
	struct {
		int32_t size[4];
		float fog[4];
		float scattering[4];
		float emission[4];
		float ambient[4];
		int32_t base[3][4];
	} march = {};
	Vector<RD::Uniform> fog_uniforms;
	bool fog_marches = false;
	float fog_sky_affect = 1.0f;
	// The fog along the reflection rays of a region of texels, put over the light they found.
	auto fog_reflections = [&](const RID &p_light, const RID &p_depth, const RID &p_normal, const Rect2i &p_region, const RID &p_reach, const RID &p_fog, const RID &p_fog_depth) {
		struct {
			int32_t region[4];
			float fog[4];
		} put = { { p_region.position.x, p_region.position.y, p_region.get_end().x, p_region.get_end().y }, { 0.0f, march.fog[2], fog_sky_affect, 0.0f } };
		if (!fog_marches) {
			if (data.sun_planets[1]) {
				put.fog[0] = 1.0f;
				put.fog[1] = 1e9f;
				_dispatch(STAGE_FILTER + 2, PASS_REFLECT_FOG, { sampled(0, nearest_sampler, p_depth), sampled(1, nearest_sampler, p_depth), sampled(2, nearest_sampler, p_depth), sampled(3, nearest_sampler, p_reach), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, p_light), sampled(5, nearest_sampler, p_normal) }, p_region.size, &put, sizeof(put));
			}
			return;
		}
		const Point2i from = p_region.position / 2;
		march.size[0] = (v.reflect_size.x + 1) / 2;
		march.size[1] = (v.reflect_size.y + 1) / 2;
		march.size[2] = -2;
		march.size[3] = from.x | (from.y << 16);
		Vector<RD::Uniform> uniforms = fog_uniforms;
		uniforms.append_array({ sampled(0, nearest_sampler, p_depth), sampled(1, nearest_sampler, p_normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 30, p_fog), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 31, p_fog_depth), sampled(35, nearest_sampler, p_reach) });
		_dispatch(STAGE_FILTER + 1, PASS_FOG, uniforms, (p_region.get_end() + Point2i(1, 1)) / 2 - from, &march, sizeof(march), "reflect fog march");
		_dispatch(STAGE_FILTER + 2, PASS_REFLECT_FOG, { sampled(0, nearest_sampler, p_depth), sampled(1, nearest_sampler, p_fog), sampled(2, nearest_sampler, p_fog_depth), sampled(3, nearest_sampler, p_reach), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, p_light), sampled(5, nearest_sampler, p_normal) }, p_region.size, &put, sizeof(put));
	};

	if (s.multi_bounce && s.primitive_count > 0) {
		const int32_t screen[4] = { velocity.is_valid() ? 1 : 0, 0, 0, 0 };
		_dispatch(STAGE_CACHE, PASS_CACHE, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 26, bright_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), sampled(21, nearest_sampler, velocity.is_valid() ? velocity : depth), sampled(22, nearest_sampler, v.shown[prev]) }, Size2i(CACHE_ROW, CACHE_SLOTS / CACHE_ROW), screen, sizeof(screen));
	}
	// The bright list summed (empty without the cache pass).
	_dispatch(STAGE_BRIGHT, PASS_BRIGHT, { RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 26, bright_cells) }, Size2i(1, 1), nullptr, 0);
	{
		// The GI volume around the camera, for the transparent surfaces and the fog: levels of 0.5, 2 and 8 m.
		v.ensure_volume(rd);
		struct {
			int32_t base[PhysXGIView::VOLUME_LEVELS][4];
			float spacing[4];
			int32_t screen[4];
			int32_t lights[4];
		} volume = {};
		RenderSceneBuffersRD::GIVolume &published = buffers->gi_volume;
		static_assert(PhysXGIView::VOLUME_LEVELS == RenderSceneBuffersRD::GI_VOLUME_LEVELS);
		const Vector3 eye = cam_transform.origin;
		for (int i = 0; i < PhysXGIView::VOLUME_LEVELS; i++) {
			const float spacing = 0.5f * float(1 << (2 * i));
			volume.spacing[i] = spacing;
			for (int a = 0; a < 3; a++) {
				// The point at (c + 0.5) x spacing nearest the camera in the middle.
				const int base = int(Math::floor(eye[a] / spacing)) - PhysXGIView::VOLUME_SIZE[a] / 2;
				volume.base[i][a] = base;
				published.lo[i][a] = (float(base) + 0.5f) * spacing;
				published.hi[i][a] = (float(base + PhysXGIView::VOLUME_SIZE[a]) - 0.5f) * spacing;
			}
			published.lo[i][3] = 1.0f / spacing;
			published.hi[i][3] = 1.0f;
			published.light[i] = v.volume_filtered[i];
			published.direction[i] = v.volume_filtered[PhysXGIView::VOLUME_LEVELS + i];
			published.shadow[i] = v.volume_shadow[i];
			published.reach[i] = v.volume_reach[i];
		}
		// The first four of the scene's lights with traced shadows, a channel each.
		volume.lights[0] = scene_shadows;
		volume.lights[1] = MIN(shadow_count, scene_shadows + 4);
		published.shadow_channels = 0;
		for (int i = volume.lights[0]; i < volume.lights[1]; i++) {
			published.shadow_channels |= uint32_t(i - scene_shadows + 1) << (4 * i);
		}
		for (int i = 0; i < PhysXGIView::VOLUME_LEVELS; i++) {
			volume.base[i][3] = 4 << i; // the frames between a probe's rays: 4, 8, 16
		}
		volume.screen[0] = velocity.is_valid() ? 1 : 0;
		volume.screen[1] = 1; // rays a probe takes at a time
		Vector<RD::Uniform> uniforms = { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 26, bright_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), sampled(21, nearest_sampler, velocity.is_valid() ? velocity : depth), sampled(22, nearest_sampler, v.shown[prev]), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 30, v.volume_probes), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 29, v.volume_pasts) };
		for (int i = 0; i < PhysXGIView::VOLUME_LEVELS; i++) {
			uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 31 + i, v.volume_light[i]));
			uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 34 + i, v.volume_direction[i]));
			uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 37 + i, v.volume_shadow[i]));
			uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 40 + i, v.volume_reach[i]));
		}
		const int probes = PhysXGIView::VOLUME_LEVELS * PhysXGIView::VOLUME_SIZE[0] * PhysXGIView::VOLUME_SIZE[1] * PhysXGIView::VOLUME_SIZE[2];
		_dispatch(STAGE_TRACE, PASS_VOLUME, uniforms, Size2i(512, probes / 512), &volume, sizeof(volume));
		Vector<RD::Uniform> filter_uniforms;
		for (int i = 0; i < PhysXGIView::VOLUME_LEVELS; i++) {
			filter_uniforms.push_back(sampled(40 + i, nearest_sampler, v.volume_light[i]));
			filter_uniforms.push_back(sampled(43 + i, nearest_sampler, v.volume_direction[i]));
			filter_uniforms.push_back(sampled(46 + i, nearest_sampler, v.volume_reach[i]));
			filter_uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 50 + i, v.volume_filtered[i]));
			filter_uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 53 + i, v.volume_filtered[PhysXGIView::VOLUME_LEVELS + i]));
		}
		_dispatch(STAGE_FILTER, PASS_VOLUME_FILTER, filter_uniforms, Size2i(512, probes / 512), volume.base, sizeof(volume.base));

		// The volumetric fog (COMPOSITOR_EFFECT_FLAG_PROVIDES_FOG): marched per screen texel, then evened out; and the
		// map, for the transparent surfaces.
		RendererSceneRenderRD *scene_render = RendererSceneRenderRD::get_singleton();
		const RID env = p_render_data->get_environment();
		buffers->provided_fog = RenderSceneBuffersRD::ProvidedFog();
		if (env.is_valid() && fog_on && s.fog_traced && !projection.is_orthogonal()) {
			const int scale = s.fog_scale;
			const int map_scale = PhysXGIView::FOG_MAP_SCALE;
			const Size2i fog_size((size.x + scale - 1) / scale, (size.y + scale - 1) / scale);
			const Size2i map_size((size.x + map_scale - 1) / map_scale, (size.y + map_scale - 1) / map_scale);
			if (v.fog_raw.is_null() || v.fog_size != fog_size) {
				for (RID *r : { &v.fog_raw, &v.fog_screen[0], &v.fog_screen[1], &v.fog_depth[0], &v.fog_depth[1], &v.fog_map_raw, &v.fog_map }) {
					if (r->is_valid()) {
						rd->free_rid(*r);
					}
				}
				v.fog_drawn[0] = v.fog_drawn[1] = false;
				RD::TextureFormat tf;
				tf.format = RD::DATA_FORMAT_R16G16B16A16_SFLOAT;
				tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT;
				tf.width = fog_size.x;
				tf.height = fog_size.y;
				v.fog_raw = rd->texture_create(tf, RD::TextureView());
				v.fog_screen[0] = rd->texture_create(tf, RD::TextureView());
				v.fog_screen[1] = rd->texture_create(tf, RD::TextureView());
				tf.format = RD::DATA_FORMAT_R32_SFLOAT;
				v.fog_depth[0] = rd->texture_create(tf, RD::TextureView());
				v.fog_depth[1] = rd->texture_create(tf, RD::TextureView());
				tf.texture_type = RD::TEXTURE_TYPE_3D;
				tf.format = RD::DATA_FORMAT_R16G16B16A16_SFLOAT;
				tf.width = map_size.x;
				tf.height = map_size.y;
				tf.depth = PhysXGIView::FOG_MAP_SLICES;
				v.fog_map_raw = rd->texture_create(tf, RD::TextureView());
				v.fog_map = rd->texture_create(tf, RD::TextureView());
				v.fog_size = fog_size;
			}
			const Color ambient = scene_render->environment_get_ambient_light(env).srgb_to_linear();
			// The map for transparent surfaces reaches to where a planet's fog hides nearly all.
			const float length = data.sun_planets[1] ? CLAMP(6.0f / data.fog.layer[0], 64.0f, 2048.0f) : MAX(scene_render->environment_get_volumetric_fog_length(env), 0.01f);
			const float spread = MAX(scene_render->environment_get_volumetric_fog_detail_spread(env), 0.01f);
			march.size[0] = fog_size.x;
			march.size[1] = fog_size.y;
			march.size[2] = 0;
			march.size[3] = scale;
			march.fog[1] = data.fog.up[3];
			// A planet's fog is drawn as far as it reaches, but in the map.
			march.fog[2] = data.sun_planets[1] ? MAX(length, 20000.0f) : length;
			march.fog[3] = spread;
			march.scattering[0] = data.fog.color[0];
			march.scattering[1] = data.fog.color[1];
			march.scattering[2] = data.fog.color[2];
			march.scattering[3] = scene_render->environment_get_volumetric_fog_gi_inject(env);
			march.emission[0] = data.fog_glow[0];
			march.emission[1] = data.fog_glow[1];
			march.emission[2] = data.fog_glow[2];
			march.emission[3] = scene_render->environment_get_volumetric_fog_ambient_inject(env) * scene_render->environment_get_ambient_light_energy(env);
			march.ambient[0] = ambient.r;
			march.ambient[1] = ambient.g;
			march.ambient[2] = ambient.b;
			march.ambient[3] = scene_render->environment_get_ambient_sky_contribution(env);
			for (int i = 0; i < PhysXGIView::VOLUME_LEVELS; i++) {
				for (int a = 0; a < 3; a++) {
					march.base[i][a] = volume.base[i][a];
				}
				memcpy(&march.base[i][3], &volume.spacing[i], sizeof(float));
			}
			fog_uniforms = { sampled(2, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), sampled(21, nearest_sampler, velocity.is_valid() ? velocity : depth), sampled(22, nearest_sampler, v.shown[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 32, v.fog_map_raw) };
			for (int i = 0; i < PhysXGIView::VOLUME_LEVELS; i++) {
				fog_uniforms.push_back(sampled(40 + i, nearest_sampler, v.volume_filtered[i]));
				fog_uniforms.push_back(sampled(46 + i, nearest_sampler, v.volume_reach[i]));
			}
			const Vector<RD::Uniform> screen_uniforms = { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 30, v.fog_raw), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 31, v.fog_depth[v.current]), sampled(35, nearest_sampler, depth) };
			if (sun_map) {
				if (v.sun_map.is_null()) {
					RD::TextureFormat tf;
					tf.format = RD::DATA_FORMAT_R32_SFLOAT;
					tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT;
					tf.width = SUN_MAP_SIZE;
					tf.height = SUN_MAP_SIZE;
					v.sun_map = rd->texture_create(tf, RD::TextureView());
				}
				Vector<RD::Uniform> sun_uniforms = fog_uniforms;
				sun_uniforms.append_array(screen_uniforms);
				sun_uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 33, v.sun_map));
				sun_uniforms.push_back(sampled(34, nearest_sampler, depth));
				march.size[0] = march.size[1] = SUN_MAP_SIZE;
				march.size[2] = -1;
				_dispatch(STAGE_CACHE, PASS_FOG, sun_uniforms, Size2i(SUN_MAP_SIZE, SUN_MAP_SIZE), &march, sizeof(march), "fog sun map");
				march.size[0] = fog_size.x;
				march.size[1] = fog_size.y;
				march.size[2] = 0;
			}
			// Without the sun's light in the fog the map isn't read: anything bound there.
			fog_uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 33, v.fog_depth[v.current]));
			fog_uniforms.push_back(sampled(34, nearest_sampler, sun_map ? v.sun_map : depth));
			Vector<RD::Uniform> march_uniforms = fog_uniforms;
			march_uniforms.append_array(screen_uniforms);
			_dispatch(STAGE_FILTER + 1, PASS_FOG, march_uniforms, fog_size, &march, sizeof(march));
			march.size[0] = map_size.x;
			march.size[1] = map_size.y;
			march.size[2] = PhysXGIView::FOG_MAP_SLICES;
			march.size[3] = map_scale;
			const float reach = march.fog[2];
			march.fog[2] = length;
			// The map pass's groups hold four columns of 16 threads, two slices each.
			static_assert(PhysXGIView::FOG_MAP_SLICES == 32);
			_dispatch(STAGE_FILTER + 1, PASS_FOG, march_uniforms, Size2i((map_size.x + 3) / 4 * 8, map_size.y * 8), &march, sizeof(march), "fog map");
			march.fog[2] = reach;
			struct {
				int32_t size[4];
				float fog[4];
			} map_blur = { { map_size.x, map_size.y, PhysXGIView::FOG_MAP_SLICES, 0 }, { 0.0f, 0.0f, length, spread } };
			// Its groups are 8 x 8 columns and 4 slices, the slices' groups counted along y too.
			_dispatch(STAGE_FILTER + 2, PASS_FOG_MAP_BLUR, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, v.fog_map_raw), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 2, v.fog_map) }, Size2i(map_size.x, (map_size.y + 7) / 8 * (PhysXGIView::FOG_MAP_SLICES / 4) * 8), &map_blur, sizeof(map_blur));
			const int32_t blur[4] = { fog_size.x, fog_size.y, 0, 0 };
			_dispatch(STAGE_FILTER + 2, PASS_FOG_BLUR, { sampled(0, nearest_sampler, v.fog_raw), sampled(1, nearest_sampler, v.fog_depth[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 2, v.fog_screen[v.current]) }, fog_size, blur, sizeof(blur));
			v.fog_drawn[v.current] = true;
			v.fog_scale = scale;
			RenderSceneBuffersRD::ProvidedFog &fog = buffers->provided_fog;
			fog.screen = v.fog_screen[v.current];
			fog.screen_depth = v.fog_depth[v.current];
			fog.map = v.fog_map;
			fog.length = length;
			fog.spread = spread;
			fog.screen_scale = scale;
			fog_marches = true;
			fog_sky_affect = scene_render->environment_get_volumetric_fog_sky_affect(env);
		}
	}
	v.fog_by_formula = data.sun_planets[1] && !fog_marches;
	RID light_in;
	RID slope_in; // its direction
	{
		// A pixel of each tile traced (PASS_PT_TRACE), the others keeping their last trace's light (PASS_PT_HOLD, first),
		// then the spatial filter.
		v.pt_frame = (v.pt_frame + 1) % (1 << 20);
		int32_t pt[8] = { (int32_t)v.pt_frame, s.update_fraction, velocity.is_valid() ? 1 : 0, 0, 1, 1, 0, 0 };
		pt_tile(s.update_fraction, v.pt_frame, pt + 4);
		pt[1] = pt[4] * pt[5]; // the fraction the tiles have
		// While the view moves, a pixel's light is a running mean of its surface's traces, the newest this much of it: each
		// comes from another pixel's rays, whose error would shimmer. The light then lags pt[1] / share - 1 frames: at most
		// 11, or what the tracing itself takes. A still view's are the same rays each time: only the newest counts there,
		// which follows the light faster (after a while: a camera may move on physics ticks only).
		const float moving_share = CLAMP((float)pt[1] / 12.0f, 1.0f / 3.0f, 1.0f);
		const int32_t share = (int32_t)Math::round(1000.0f * CLAMP((float)v.still_frames / 48.0f, moving_share, 1.0f));
		pt[3] = v.have_history ? share : 0;
		if (s.light_change_age == 0) {
			// The light sources changed: every pixel traced this frame (PASS_PT_TRACE takes pt[1]'s share of the rays).
			pt[4] = pt[5] = 1;
			pt[6] = pt[7] = 0;
		}
		_dispatch(STAGE_CACHE, PASS_PT_HOLD, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.accum[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, v.accum_depth[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, v.pt_age[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 6, v.pt_nee[v.current]), sampled(7, nearest_sampler, v.accum[prev]), sampled(8, nearest_sampler, v.accum_depth[prev]), sampled(10, nearest_sampler, v.pt_age[prev]), sampled(11, nearest_sampler, v.pt_nee[prev]), sampled(12, nearest_sampler, velocity.is_valid() ? velocity : depth), sampled(13, nearest_sampler, v.pt_older[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 14, v.pt_older[v.current]), sampled(15, nearest_sampler, v.pt_slope[prev]), sampled(16, nearest_sampler, v.pt_older_slope[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 17, v.pt_slope[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 18, v.pt_older_slope[v.current]), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 24, v.fresh), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 25, v.fresh_head), sampled(27, nearest_sampler, v.pt_spread[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 28, v.pt_spread[v.current]) }, v.trace_size, pt, sizeof(pt));
		const Vector<RD::Uniform> trace_uniforms = { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.accum[v.current]), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 18, v.pt_age[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 19, v.pt_nee[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 23, v.pt_slope[v.current]), sampled(21, nearest_sampler, velocity.is_valid() ? velocity : depth), sampled(22, nearest_sampler, v.shown[prev]), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 26, bright_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 24, v.fresh), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 27, v.pt_spread[v.current]) };
		_dispatch(STAGE_TRACE, PASS_PT_TRACE, trace_uniforms, Size2i((v.trace_size.x + pt[4] - 1) / pt[4], (v.trace_size.y + pt[5] - 1) / pt[5]) * PT_SPLIT, pt, sizeof(pt));
		if (pt[4] * pt[5] > 1) {
			// And the texels PASS_PT_HOLD found just uncovered, which would wait for their turn dark or smeared.
			const uint32_t none[8] = { 0, 1, 1, 0, 0, 0, 0, 0 };
			rd->buffer_update(v.fresh, 0, sizeof(none), none);
			const int32_t listed[8] = { pt[0], pt[1], pt[2], pt[3], 0, 0, 0, 0 };
			_dispatch(STAGE_TRACE, PASS_PT_TRACE, trace_uniforms, Size2i(), listed, sizeof(listed), "pt trace fresh");
			Dispatch &d = dispatches[dispatches.size() - 1];
			d.args_from = v.fresh;
			d.args = v.fresh_head;
		}
		// A pixel whose rays found a small bright spot can't stand out of its neighbors. y: the filter's reach per meter
		// of hit distance.
		const int32_t cap[4] = { (int32_t)Math::round(250.0f * s.filter_width), pt[1], share, 0 };
		_dispatch(STAGE_FILTER, PASS_CAP, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, nearest_sampler, v.accum[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.filtered[1]), sampled(4, nearest_sampler, v.pt_age[v.current]), sampled(5, nearest_sampler, v.pt_nee[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 6, v.guide), sampled(7, nearest_sampler, v.pt_older[v.current]), sampled(8, nearest_sampler, v.pt_slope[v.current]), sampled(10, nearest_sampler, v.pt_older_slope[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 11, v.filtered_slope[1]), sampled(27, nearest_sampler, v.pt_spread[v.current]), sampled(28, nearest_sampler, v.accum_depth[v.current]) }, v.trace_size, cap, sizeof(cap));
		// The spatial filter: a pass along contacts, then four passes, the taps 1 to 8 pixels apart (a fifth smooths little
		// more and blurs contacts). Off, one still fills the pixels without light.
		light_in = v.filtered[1];
		slope_in = v.filtered_slope[1];
		int parity = 0;
		if (s.filter_width > 0.0f) {
			_dispatch(STAGE_FILTER + 1, PASS_ALONG, { sampled(0, nearest_sampler, light_in), sampled(1, nearest_sampler, v.pt_nee[v.current]), sampled(2, nearest_sampler, v.guide), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, v.filtered[0]), sampled(5, nearest_sampler, slope_in), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 6, v.filtered_slope[0]) }, v.trace_size, nullptr, 0);
			light_in = v.filtered[0];
			slope_in = v.filtered_slope[0];
			parity = 1;
		}
		for (int i = 0; i < (s.filter_width > 0.0f ? 4 : 1); i++) {
			const int32_t step[8] = { 1 << i, 0, 0, 0, pt[4], pt[5], pt[6], pt[7] };
			_dispatch(STAGE_FILTER + 2 + i, PASS_ATROUS, { sampled(0, nearest_sampler, light_in), sampled(2, nearest_sampler, v.guide), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, v.filtered[(i + parity) & 1]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, v.fill_reach), sampled(6, nearest_sampler, slope_in), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 7, v.filtered_slope[(i + parity) & 1]) }, v.trace_size, step, sizeof(step));
			light_in = v.filtered[(i + parity) & 1];
			slope_in = v.filtered_slope[(i + parity) & 1];
		}
	}

	auto mirrors = [&](const RID &p_trace, const RID &p_ray, const RID &p_way, const RID &p_depth, const RID &p_normal, const RID *p_light, const RID *p_looks, const Rect2i &p_region) {
		const int32_t params[8] = { out_size.x, out_size.y, v.reflect_size.x, v.reflect_size.y, p_region.position.x, p_region.position.y, 0, 0 };
		_dispatch(STAGE_FILTER + 4, PASS_MIRROR, { sampled(0, nearest_sampler, p_trace), sampled(1, nearest_sampler, p_ray), sampled(2, nearest_sampler, p_way), sampled(3, nearest_sampler, p_depth), sampled(4, nearest_sampler, p_normal), sampled(5, linear_sampler, p_light[prev]), sampled(6, nearest_sampler, p_looks[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 7, p_light[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 8, p_looks[v.current]) }, p_region.size, params, sizeof(params));
	};
	v.ensure_mirror(rd, v.mirror, v.mirror_looks, v.mirror_way);
	RID reflections = v.reflect_accum[v.current]; // what the resolve reads: the accumulated reflections, filtered
	// Not while Godot draws the reflections (mode 0): the resolve reads none, and the old history is too stale to build
	// on once they're back.
	if (s.reflection_mode == 0) {
		v.have_reflect_history = false;
	} else {
		const int32_t reflect_params[4] = { v.reflect_size.x, v.reflect_size.y, 0, 0 };
		_dispatch(STAGE_TRACE, PASS_REFLECT, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.reflect_trace), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 15, v.reflect_reach), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 16, v.reflect_ray), sampled(40, nearest_sampler, v.reflect_guide[prev]), sampled(41, nearest_sampler, reflection), sampled(42, repeat_sampler, mesh_textures.is_valid() ? mesh_textures : probe_atlas), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), sampled(12, linear_sampler, probe_atlas), sampled(13, nearest_sampler, depth), sampled(14, nearest_sampler, normal) }, v.reflect_size, reflect_params, sizeof(reflect_params));
		fog_reflections(v.reflect_trace, depth, normal, Rect2i(Point2i(), v.reflect_size), v.reflect_reach, v.reflect_fog, v.reflect_fog_depth);
		const int32_t temporal_params[12] = { v.reflect_size.x, v.reflect_size.y, v.have_history && v.have_reflect_history ? 1 : 0, velocity.is_valid() ? 1 : 0, 0, 0, 0, 0, 0, 0, v.reflect_size.x, v.reflect_size.y };
		v.have_reflect_history = true;
		_dispatch(STAGE_FILTER + 3, PASS_REFLECT_TEMPORAL, { sampled(0, nearest_sampler, v.reflect_trace), sampled(1, linear_sampler, v.reflect_accum[prev]), sampled(2, nearest_sampler, v.reflect_guide[prev]), sampled(3, nearest_sampler, depth), sampled(4, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, v.reflect_accum[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 6, v.reflect_guide[v.current]), sampled(7, nearest_sampler, v.reflect_ray), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 8, v.mirror_way), sampled(14, nearest_sampler, velocity.is_valid() ? velocity : depth) }, v.reflect_size, temporal_params, sizeof(temporal_params));
		mirrors(v.reflect_trace, v.reflect_ray, v.mirror_way, depth, normal, v.mirror, v.mirror_looks, Rect2i(Point2i(), out_size));
		// Two filter passes, the taps 1 and 2 texels apart, into their own textures (the history stays unfiltered).
		for (int i = 0; i < 2; i++) {
			int32_t step[8] = { 1 << i, 0, v.reflect_size.x, v.reflect_size.y, 0, 0, 0, 0 };
			_dispatch(STAGE_FILTER + 4 + i, PASS_REFLECT_FILTER, { sampled(0, nearest_sampler, reflections), sampled(1, nearest_sampler, v.reflect_guide[v.current]), sampled(2, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.reflect_filtered[i]) }, v.reflect_size, step, sizeof(step));
			reflections = v.reflect_filtered[i];
		}
	}

	int32_t shadow_reference_frames = -1; // the frames the reference summed before this one (-1: off)
	bool shadow_reference_adds = false;
	int32_t reference_add = 0; // paths the reference adds this frame
	if (s.reference) {
		// Summed while the view, the shapes and the lights stay as they are; started over when any changes.
		uint32_t key = hash_murmur3_one_64(s.primitives_version);
		key = hash_murmur3_one_64(s.dynamic_version, key);
		key = hash_murmur3_one_32(out_size.x | (out_size.y << 16), key);
		for (int i = 0; i < 12; i++) {
			key = hash_murmur3_one_float(i < 9 ? cam_transform.basis.rows[i / 3][i % 3] : cam_transform.origin[i - 9], key);
		}
		for (int i = 0; i < 16; i++) {
			key = hash_murmur3_one_float(projection.columns[i / 4][i % 4], key);
		}
		key = hash_murmur3_one_float(s.sun_color.get_luminance() + s.sun_direction.x + s.sun_direction.y * 3.1f, key);
		for (int i = 0; i < s.omni_count; i++) {
			key = hash_murmur3_one_float(s.omni_color[i].get_luminance() + s.omni_position[i].x + s.omni_position[i].y * 3.1f + s.omni_position[i].z * 7.3f, key);
		}
		for (int i = 0; i < s.spot_count; i++) {
			key = hash_murmur3_one_float(s.spot_color[i].get_luminance() + s.spot_position[i].x + s.spot_direction[i].y * 3.1f + s.spot_direction[i].z * 7.3f, key);
		}
		for (int i = 0; i < s.emissive_count; i++) {
			key = hash_murmur3_one_float(s.emissive_color[i].get_luminance() + s.emissive_center[i].x + s.emissive_center[i].y * 3.1f, key);
		}
		key = hash_murmur3_one_32(s.emissive_lights, key); // the traced shadows' sums
		if (v.reference_sum.is_null() || v.reference_size != out_size) {
			if (v.reference_sum.is_valid()) {
				rd->free_rid(v.reference_sum);
				rd->free_rid(v.reference_reflect_sum);
			}
			RD::TextureFormat tf;
			tf.format = RD::DATA_FORMAT_R32G32B32A32_SFLOAT;
			tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT;
			tf.width = out_size.x;
			tf.height = out_size.y;
			v.reference_sum = rd->texture_create(tf, RD::TextureView());
			v.reference_reflect_sum = rd->texture_create(tf, RD::TextureView());
			v.reference_size = out_size;
			v.reference_samples = 0;
		}
		if (key != v.reference_key) {
			v.reference_key = key;
			v.reference_samples = 0;
		}
		reference_add = v.reference_samples < REFERENCE_PATHS ? 8 : 0;
		shadow_reference_frames = v.reference_samples / 8;
		shadow_reference_adds = reference_add > 0;
	}

	// The traced shadows before the resolve, which lights the emissives lit as lights through their layers.
	RID shadow_mask = RendererRD::TextureStorage::get_singleton()->texture_rd_get_default(RendererRD::TextureStorage::DEFAULT_RD_TEXTURE_2D_ARRAY_WHITE);
	if (shadow_count > 0) {
		// The mask: a layer per light, kept on the view's buffers for Godot's opaque pass (grown in fours as needed).
		RD::TextureFormat mask_format;
		const bool have_mask = buffers->has_texture(RB_SCOPE_TRACED_SHADOWS, RB_TRACED_SHADOW_MASK);
		if (have_mask) {
			mask_format = buffers->get_texture_format(RB_SCOPE_TRACED_SHADOWS, RB_TRACED_SHADOW_MASK);
		}
		if (!have_mask || mask_format.array_layers < (uint32_t)shadow_count || mask_format.width != (uint32_t)size.x || mask_format.height != (uint32_t)size.y) {
			if (have_mask) {
				buffers->clear_context(RB_SCOPE_TRACED_SHADOWS);
			}
			RD::TextureFormat tf;
			tf.format = RD::DATA_FORMAT_R8_UNORM;
			tf.texture_type = RD::TEXTURE_TYPE_2D_ARRAY;
			tf.width = size.x;
			tf.height = size.y;
			tf.array_layers = (shadow_count + 3) & ~3;
			tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT;
			buffers->create_texture_from_format(RB_SCOPE_TRACED_SHADOWS, RB_TRACED_SHADOW_MASK, tf);
		}
		const RID mask = buffers->get_texture(RB_SCOPE_TRACED_SHADOWS, RB_TRACED_SHADOW_MASK);
		shadow_mask = mask;
		// The soft lights' samples and filtered history: a layer each (at least one, the shadow pass binds it).
		const int soft_layers = MAX(soft_count, 1);
		if (v.shadow_raw.is_null() || v.shadow_size != size || v.shadow_layers != soft_layers) {
			for (RID *r : { &v.shadow_raw, &v.shadow_sums, &v.shadow_guide[0], &v.shadow_guide[1], &v.shadow_history[0], &v.shadow_history[1], &v.shadow_kinds, &v.shadow_tiles, &v.shadow_tiles_head }) {
				if (r->is_valid()) {
					rd->free_rid(*r);
				}
			}
			RD::TextureFormat tf;
			tf.texture_type = RD::TEXTURE_TYPE_2D_ARRAY;
			tf.width = size.x;
			tf.height = size.y;
			tf.array_layers = soft_layers;
			tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT;
			tf.format = RD::DATA_FORMAT_R16G16_SFLOAT;
			v.shadow_raw = rd->texture_create(tf, RD::TextureView());
			tf.format = RD::DATA_FORMAT_R16G16B16A16_SFLOAT;
			v.shadow_sums = rd->texture_create(tf, RD::TextureView());
			v.shadow_history[0] = rd->texture_create(tf, RD::TextureView());
			v.shadow_history[1] = rd->texture_create(tf, RD::TextureView());
			tf.texture_type = RD::TEXTURE_TYPE_2D;
			tf.array_layers = 1;
			tf.format = RD::DATA_FORMAT_R32_UINT;
			v.shadow_guide[0] = rd->texture_create(tf, RD::TextureView());
			v.shadow_guide[1] = rd->texture_create(tf, RD::TextureView());
			tf.width = (size.x + 15) / 16;
			tf.height = (size.y + 15) / 16;
			v.shadow_kinds = rd->texture_create(tf, RD::TextureView());
			v.shadow_tiles = rd->storage_buffer_create((8 + tf.width * tf.height) * sizeof(uint32_t));
			v.shadow_tiles_head = rd->storage_buffer_create(8 * sizeof(uint32_t), Vector<uint8_t>(), RD::STORAGE_BUFFER_USAGE_DISPATCH_INDIRECT);
			v.shadow_size = size;
			v.shadow_layers = soft_layers;
			v.shadow_layer_lights.clear();
		}
		// A layer's history is its light's if it was last frame's layer for it, and summed the same way.
		if (soft_count > 0 && v.shadow_reference != s.reference) {
			v.shadow_reference = s.reference;
			v.shadow_layer_lights.clear();
		}
		int32_t kept = 0;
		for (int i = 0; i < soft_count; i++) {
			if (v.have_history && i < (int)v.shadow_layer_lights.size() && v.shadow_layer_lights[i] == soft_lights[i]) {
				kept |= 1 << i;
			}
		}
		// The rays: a pixel each, but fewer where the lights' histories tell that there's no shadow's edge.
		const bool sorted = soft_count > 0 && soft_count == shadow_count && kept == (1 << soft_count) - 1 && !s.reference;
		if (sorted) {
			const uint32_t none[8] = { 8, 0, 1, 0, 2, 0, 1, 0 };
			rd->buffer_update(v.shadow_tiles, 0, sizeof(none), none);
			const int32_t info[4] = { velocity.is_valid() ? 1 : 0, 0, 0, 0 };
			_dispatch(STAGE_SORT, PASS_SHADOW_TILES, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, velocity.is_valid() ? velocity : depth), sampled(2, nearest_sampler, v.shadow_kinds), sampled(3, nearest_sampler, v.shadow_guide[prev]), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 20, v.shadow_tiles) }, (size + Size2i(15, 15)) / 16, info, sizeof(info));
		}
		const Vector<RD::Uniform> shadow_uniforms = { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 2, v.shadow_raw), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, mask), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 8, ambient), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 20, v.shadow_tiles) };
		for (int i = sorted ? 1 : 0; i <= (sorted ? 2 : 0); i++) {
			const int32_t shown[4] = { out_size.x, out_size.y, s.reference ? 1 : 0, i };
			_dispatch(STAGE_CACHE, PASS_SHADOW, shadow_uniforms, size, shown, sizeof(shown), i == 2 ? "shadow sparse" : nullptr);
			if (i > 0) {
				Dispatch &d = dispatches[dispatches.size() - 1];
				d.args_from = v.shadow_tiles;
				d.args = v.shadow_tiles_head;
				d.args_offset = (i - 1) * 4 * sizeof(uint32_t);
			}
		}
		if (soft_count > 0) {
			// While the view moves, about 9 frames averaged, as each has other pixels' samples; a still view's repeat every 4.
			const int32_t tail = (int32_t)Math::round(1000.0f * CLAMP(5.5f - (float)v.still_frames * 3.0f / 32.0f, 1.0f, 4.0f));
			const int32_t filter[8] = { kept, velocity.is_valid() ? 1 : 0, shadow_reference_frames, 0, out_size.x, out_size.y, shadow_reference_adds ? 1 : 0, tail };
			_dispatch(STAGE_TRACE, PASS_SHADOW_PREFILTER, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, nearest_sampler, v.shadow_raw), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.shadow_sums), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, v.shadow_guide[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, v.shadow_kinds) }, (size + Size2i(1, 1)) / 2, nullptr, 0); // 16x16 groups
			_dispatch(STAGE_FILTER, PASS_SHADOW_FILTER, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, nearest_sampler, v.shadow_raw), sampled(7, nearest_sampler, v.shadow_sums), sampled(10, nearest_sampler, v.shadow_guide[v.current]), sampled(11, nearest_sampler, v.shadow_guide[prev]), sampled(12, nearest_sampler, v.shadow_kinds), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, mask), sampled(4, nearest_sampler, v.shadow_history[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, v.shadow_history[v.current]), sampled(6, nearest_sampler, velocity.is_valid() ? velocity : depth), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 8, ambient) }, size, filter, sizeof(filter));
		}
		v.shadow_layer_lights = soft_lights;
	}

	int32_t out[8] = { out_size.x, out_size.y, v.reflect_size.x, v.reflect_size.y, 0, 0, 0, velocity.is_valid() ? 1 : 0 };
	_dispatch(STAGE_RESOLVE, PASS_RESOLVE, { sampled(0, nearest_sampler, light_in), sampled(1, nearest_sampler, v.guide), sampled(2, nearest_sampler, depth), sampled(3, nearest_sampler, normal), sampled(6, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, ambient), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, reflection), sampled(7, nearest_sampler, reflections), sampled(8, nearest_sampler, v.reflect_guide[v.current]), sampled(11, nearest_sampler, v.mirror[v.current]), sampled(15, nearest_sampler, v.mirror_looks[v.current]), sampled(12, mip_sampler, probe_atlas), sampled(13, nearest_sampler, shadow_mask), sampled(14, nearest_sampler, slope_in), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 10, v.shown[v.current]), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 16, stats_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 17, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 18, cache_cells), sampled(19, nearest_sampler, velocity.is_valid() ? velocity : depth), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 20, v.thin_light) }, out_size, out, sizeof(out));

	// The front layer (RB_SCOPE_FRONT_LAYER): the nearest lit see-through surface's reflection, traced as the opaque
	// surfaces' are, for the transparent pass. Asked for by making its reflection texture; Godot draws it from then on.
	const bool front_wanted = s.reflection_mode != 0 && buffers->get_view_count() == 1 && buffers->get_msaa_3d() == RSE::VIEWPORT_MSAA_DISABLED;
	if (!front_wanted) {
		if (buffers->has_texture(RB_SCOPE_FRONT_LAYER, RB_FRONT_REFLECTION)) {
			buffers->clear_context(RB_SCOPE_FRONT_LAYER);
		}
		v.have_front_history = false;
	} else if (!buffers->has_texture(RB_SCOPE_FRONT_LAYER, RB_FRONT_REFLECTION)) {
		const RID made = buffers->create_texture(RB_SCOPE_FRONT_LAYER, RB_FRONT_REFLECTION, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT, RD::TEXTURE_SAMPLES_1, out_size);
		rd->texture_clear(made, Color(0, 0, 0, 0), 0, 1, 0, 1);
		v.have_front_history = false;
	} else if (buffers->front_layer_surfaces == 0) {
		v.have_front_history = false;
	} else {
		const RID front_depth = buffers->get_texture(RB_SCOPE_FRONT_LAYER, RB_FRONT_DEPTH);
		const RID front_normal = buffers->get_texture(RB_SCOPE_FRONT_LAYER, RB_FRONT_NORMAL_ROUGHNESS);
		const RID front_reflection = buffers->get_texture(RB_SCOPE_FRONT_LAYER, RB_FRONT_REFLECTION);
		v.ensure_mirror(rd, v.front_mirror, v.front_mirror_looks, v.front_mirror_way);
		// Only where its surfaces may be on screen: in reflection texels (a texel shows the frame pixel within one of
		// twice it), whole 2 x 2 blocks of them (the fog's), and in the GI buffer's pixels.
		const Rect2i rect = buffers->front_layer_rect;
		const Point2i r0 = (rect.position / 2 - Point2i(1, 1)).max(Point2i()) / 2 * 2;
		const Point2i r1 = (((rect.get_end() + Point2i(1, 1)) / 2 + Point2i(2, 2)) / 2 * 2).min(v.reflect_size);
		const Rect2i region(r0, r1 - r0);
		const Point2i o0 = (rect.position * out_size / size - Point2i(1, 1)).max(Point2i());
		const Point2i o1 = (rect.get_end() * out_size / size + Point2i(2, 2)).min(out_size);
		const int32_t front_params[4] = { v.reflect_size.x, v.reflect_size.y, region.position.x, region.position.y };
		_dispatch(STAGE_TRACE, PASS_REFLECT, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.front_reflect_trace), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 15, v.front_reflect_reach), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 16, v.front_reflect_ray), sampled(40, nearest_sampler, v.reflect_guide[prev]), sampled(41, nearest_sampler, reflection), sampled(42, repeat_sampler, mesh_textures.is_valid() ? mesh_textures : probe_atlas), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), sampled(12, linear_sampler, probe_atlas), sampled(13, nearest_sampler, front_depth), sampled(14, nearest_sampler, front_normal) }, region.size, front_params, sizeof(front_params));
		fog_reflections(v.front_reflect_trace, front_depth, front_normal, region, v.front_reflect_reach, v.front_reflect_fog, v.front_reflect_fog_depth);
		// Reprojected by the camera alone: the motion vectors are the opaque surfaces' behind.
		const Rect2i was = v.front_region;
		const int32_t temporal_params[12] = { v.reflect_size.x, v.reflect_size.y, v.have_history && v.have_front_history ? 1 : 0, 0, region.position.x, region.position.y, 0, 0, was.position.x, was.position.y, was.get_end().x, was.get_end().y };
		v.have_front_history = true;
		v.front_region = region;
		_dispatch(STAGE_FILTER + 3, PASS_REFLECT_TEMPORAL, { sampled(0, nearest_sampler, v.front_reflect_trace), sampled(1, linear_sampler, v.front_reflect_accum[prev]), sampled(2, nearest_sampler, v.front_reflect_guide[prev]), sampled(3, nearest_sampler, front_depth), sampled(4, nearest_sampler, front_normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, v.front_reflect_accum[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 6, v.front_reflect_guide[v.current]), sampled(7, nearest_sampler, v.front_reflect_ray), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 8, v.front_mirror_way), sampled(14, nearest_sampler, depth) }, region.size, temporal_params, sizeof(temporal_params));
		mirrors(v.front_reflect_trace, v.front_reflect_ray, v.front_mirror_way, front_depth, front_normal, v.front_mirror, v.front_mirror_looks, Rect2i(o0, o1 - o0));
		RID front_reflections = v.front_reflect_accum[v.current];
		for (int i = 0; i < 2; i++) {
			int32_t step[8] = { 1 << i, 0, v.reflect_size.x, v.reflect_size.y, region.position.x, region.position.y, 0, 0 };
			_dispatch(STAGE_FILTER + 4 + i, PASS_REFLECT_FILTER, { sampled(0, nearest_sampler, front_reflections), sampled(1, nearest_sampler, v.front_reflect_guide[v.current]), sampled(2, nearest_sampler, front_normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.front_reflect_filtered[i]) }, region.size, step, sizeof(step));
			front_reflections = v.front_reflect_filtered[i];
		}
		const int32_t front_out[8] = { out_size.x, out_size.y, v.reflect_size.x, v.reflect_size.y, 1, o0.x, o0.y, 0 };
		_dispatch(STAGE_RESOLVE, PASS_RESOLVE, { sampled(0, nearest_sampler, light_in), sampled(1, nearest_sampler, v.guide), sampled(2, nearest_sampler, front_depth), sampled(3, nearest_sampler, front_normal), sampled(6, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, ambient), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, front_reflection), sampled(7, nearest_sampler, front_reflections), sampled(8, nearest_sampler, v.front_reflect_guide[v.current]), sampled(11, nearest_sampler, v.front_mirror[v.current]), sampled(15, nearest_sampler, v.front_mirror_looks[v.current]), sampled(12, mip_sampler, probe_atlas), sampled(13, nearest_sampler, shadow_mask), sampled(14, nearest_sampler, slope_in), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 10, v.shown[v.current]), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 16, stats_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 17, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 18, cache_cells), sampled(19, nearest_sampler, velocity.is_valid() ? velocity : depth), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 20, v.thin_light) }, o1 - o0, front_out, sizeof(front_out));
	}
	if (s.reference) {
		const int32_t ref[4] = { (int32_t)v.reference_samples, reference_add, out_size.x, out_size.y };
		_dispatch(STAGE_REFERENCE, PASS_REFERENCE, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, ambient), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, reflection), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 8, v.reference_sum), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 12, v.reference_reflect_sum), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map) }, out_size, ref, sizeof(ref));
		v.reference_samples += reference_add;
		if (reference_add > 0) {
			unsettle(2); // the editor keeps drawing until the sum is done
		}
	}
	_run_dispatches(rd, s.measure_passes);

	// The debug views: read back here (stalling for the GPU: only while one is on). The cache's cells only now and then.
	if (s.debug_view == 2 && frame - debug_cells_read >= 15) {
		debug_cells_read = frame;
		_read_debug_cells(rd, cam_transform.origin);
	}
	if (s.debug_view == 3) {
		const Vector<uint8_t> bytes = rd->buffer_get_data(stats_buffer);
		if (bytes.size() >= STAT_COUNT * (int)sizeof(uint32_t)) {
			MutexLock lock(mutex);
			memcpy(debug_stats, bytes.ptr(), STAT_COUNT * sizeof(uint32_t));
			debug_stat_serial++;
		}
	}

	rd->capture_timestamp("PXTGI end");
	v.have_history = true;
	v.prev_cam_transform = cam_transform;
	v.prev_projection = projection;
	v.prev_shift = shift;
}
