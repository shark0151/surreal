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
LocalVector<PhysXGIEffect::DebugRay> PhysXGIEffect::debug_rays;
uint64_t PhysXGIEffect::debug_ray_serial = 0;
LocalVector<PhysXGIEffect::DebugCell> PhysXGIEffect::debug_cells;
uint64_t PhysXGIEffect::debug_cell_serial = 0;
uint32_t PhysXGIEffect::debug_stats[PhysXGIEffect::STAT_COUNT] = {};
uint64_t PhysXGIEffect::debug_stat_serial = 0;

namespace {

Ref<PhysXGIEffect> shared_effect;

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
	vec4 clip; // near, far, previous near, previous far
	ivec4 sizes; // xy: the frame, zw: the trace
	vec4 misc; // frame index, max ray distance, intensity, debug mode
	vec4 sun_direction; // toward the sun, world space
	vec4 sun_color; // w: the camera's exposure, which the shapes' glow is scaled by
	vec4 ambient; // w: how far a GI ray goes against the collision shapes
	ivec4 counts; // x: primitives, y: tree nodes, z: omni lights, w: spot lights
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
	vec4 emit_color[64];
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
	ivec4 debug_ray; // xy: the texel whose rays the ray view draws, z: on
	// Traced shadows, a mask layer each: where the light is (w: its range), or toward a sun (w: 0); a spot's direction
	// (w: the cosine of its cone's half angle; -2 for an omni).
	vec4 shadow_light_pos[8];
	vec4 shadow_light_dir[8];
	vec4 shadow_light_size[2]; // a light each: its radius, or a sun's tangent of half its angular size (0: a point)
	// x: count, y: how many of them (the first) have a size, filtered by PASS_SHADOW_FILTER, z: contact shadows from the
	// depth buffer, w: how many of those first are emissives lit as lights (emissives 0 to w - 1, the resolve adds their
	// light)
	ivec4 shadow_lights;
	// The lights' sizes, which Godot shades a surface with as well as its shadows: the omni lights' radii (0 and 1, four
	// to a vec4), the spot lights' (2 and 3); x of 4: the sun's wrap (1 - cos of its angular size, 0: none).
	vec4 light_size[5];
	// Boxes around the shapes that moved lately (Snapshot::mover_lo / hi).
	vec4 mover_lo[8];
	vec4 mover_hi[8];
	ivec4 movers; // x: count, y: the samples a cache cell averages (cache_history)
	// Fast Path Tracing's emissives (those not lit as lights), their direct light in one shadow layer: x the layer (-1:
	// none), y what its samples' weights are scaled by (to fit the filter's half floats).
	vec4 nee;
}
f;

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

// Where a current view-space point was on last frame's screen.
vec2 prev_pixel(vec3 v, out float prev_depth) {
	vec3 w = (f.view_to_world * vec4(v, 1.0)).xyz;
	vec3 pv = (f.world_to_prev_view * vec4(w, 1.0)).xyz;
	prev_depth = -pv.z;
	return pixel_from_view(pv, f.prev_proj_info);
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

ivec2 frame_pixel(ivec2 px, ivec2 size) {
	return ivec2((vec2(px) + 0.5) * vec2(f.sizes.xy) / vec2(size));
}

// Whether history texel t (linear depth z last frame) lies on the plane through world point w facing wn. Its center
// is up to a texel away from w: on a surface seen edge-on, a depth comparison would fail there.
bool on_history_plane(ivec2 t, float z, vec3 w, vec3 wn) {
	vec3 q = view_from_linear(vec2(frame_pixel(t, f.sizes.zw)), z, f.prev_proj_info);
	vec3 pw = (f.world_to_prev_view * vec4(w, 1.0)).xyz;
	return z > 0.0 && abs(dot(mat3(f.world_to_prev_view) * wn, q - pw)) < 0.02 + 0.01 * z;
}

// The most frames of history the light at trace texel px allows: its share that changed since last frame, by the kept
// hits traced again (PASS_RETRACE's light_change) over the 5x5 texels on this surface, may lag behind by CHANGE_LAG.
float history_allowed(sampler2D change_tex, sampler2D depth_tex, ivec2 px, float depth) {
	const float CHANGE_LAG = 0.1;
	float own_depth = linear_depth(depth, f.clip.x, f.clip.y);
	vec3 sum = vec3(0.0);
	for (int k = 0; k < 25; k++) {
		ivec2 q = px + ivec2(k % 5 - 2, k / 5 - 2);
		if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, f.sizes.zw))) {
			continue;
		}
		float qd = texelFetch(depth_tex, frame_pixel(q, f.sizes.zw), 0).r;
		if (qd > 0.0 && abs(linear_depth(qd, f.clip.x, f.clip.y) - own_depth) < 0.05 * own_depth) {
			sum += texelFetch(change_tex, q, 0).xyz;
		}
	}
	float changed = sum.z > 0.0 ? (sum.x + abs(sum.y)) / sum.z : 0.0;
	return changed > 0.0 ? max(CHANGE_LAG / changed, 1.0) : 1e30;
}

// The faces of emissive i's box that glow toward x, one per axis at most (r_seen): each one's centre, half axes across
// it and outward normal. A one-sided glow (a panel, a strip) has only the face whose axis lines up best with the way it
// faces (for a flat box, its flat axis).
void emissive_faces(vec3 x, int i, out bool r_seen[3], out vec3 r_c[3], out vec3 r_u[3], out vec3 r_v[3], out vec3 r_n[3]) {
	vec3 c = f.emit_center[i].xyz;
	vec3 axes[3] = vec3[3](f.emit_x[i].xyz, f.emit_y[i].xyz, f.emit_z[i].xyz);
	vec3 lens = vec3(length(axes[0]), length(axes[1]), length(axes[2]));
	vec3 facing = vec3(f.emit_x[i].w, f.emit_y[i].w, f.emit_z[i].w);
	bool one_sided = dot(facing, facing) > 0.5;
	int front = -1;
	if (one_sided) {
		vec3 al = abs(vec3(dot(facing, axes[0]) / max(lens.x, 1e-6), dot(facing, axes[1]) / max(lens.y, 1e-6), dot(facing, axes[2]) / max(lens.z, 1e-6)));
		for (int a = 0; a < 3; a++) {
			if (lens[a] < 1e-5) {
				al[a] = 2.0;
				break;
			}
		}
		front = al.x >= al.y && al.x >= al.z ? 0 : (al.y >= al.z ? 1 : 2);
	}
	for (int a = 0; a < 3; a++) {
		r_seen[a] = false;
		r_c[a] = c;
		r_u[a] = axes[(a + 1) % 3];
		r_v[a] = axes[(a + 2) % 3];
		r_n[a] = vec3(0.0, 1.0, 0.0);
		if ((one_sided && a != front) || lens[(a + 1) % 3] < 1e-5 || lens[(a + 2) % 3] < 1e-5) {
			continue;
		}
		vec3 fn = lens[a] > 1e-5 ? axes[a] / lens[a] : normalize(cross(r_u[a], r_v[a]));
		float side = dot(x - c, fn);
		if (one_sided ? dot(fn, facing) < 0.0 : side < 0.0) {
			fn = -fn;
			side = -side;
		}
		if (side - lens[a] <= 1e-4) {
			continue;
		}
		r_seen[a] = true;
		r_c[a] = c + fn * lens[a];
		r_n[a] = fn;
	}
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
		vec3 ax = f.emit_x[i].xyz;
		vec3 ay = f.emit_y[i].xyz;
		vec3 az = f.emit_z[i].xyz;
		if (abs(dot(d, ax)) <= dot(ax, ax) + 0.03 * length(ax) && abs(dot(d, ay)) <= dot(ay, ay) + 0.03 * length(ay) && abs(dot(d, az)) <= dot(az, az) + 0.03 * length(az)) {
			return i;
		}
	}
	return -1;
}

// The light emissive i gives x (normal n) if nothing is in the way, as the GI buffer holds light (irradiance / pi): its
// glow times the share of x's cosine-weighted hemisphere its faces cover, each cut at x's horizon (Lambert's formula for
// a polygon, exact for a diffuse surface).
vec3 emissive_light_exact(vec3 x, vec3 n, int i) {
	bool seen[3];
	vec3 fc[3];
	vec3 fu[3];
	vec3 fv[3];
	vec3 fn[3];
	emissive_faces(x, i, seen, fc, fu, fv, fn);
	float ff = 0.0;
	for (int a = 0; a < 3; a++) {
		if (!seen[a]) {
			continue;
		}
		vec3 to = fc[a] - x;
		vec3 u = fu[a];
		vec3 v = fv[a];
		float d2 = dot(to, to);
		if (d2 > 1024.0 * dot(u + v, u + v)) {
			// Far off, where the exact sum runs out of float precision: area times both cosines over pi d^2.
			ff += 4.0 * length(u) * length(v) * max(dot(n, to), 0.0) * dot(-to, fn[a]) / (3.14159265 * d2 * d2);
			continue;
		}
		vec3 p0 = to - u - v;
		vec3 p1 = to + u - v;
		vec3 p2 = to + u + v;
		vec3 p3 = to - u + v;
		float h0 = dot(n, p0);
		float h1 = dot(n, p1);
		float h2 = dot(n, p2);
		float h3 = dot(n, p3);
		float s;
		if (min(min(h0, h1), min(h2, h3)) >= 0.0) {
			// All of it above the horizon (most of the time): nothing to cut.
			vec3 q0 = normalize(p0);
			vec3 q1 = normalize(p1);
			vec3 q2 = normalize(p2);
			vec3 q3 = normalize(p3);
			s = dot(n, lambert_edge_vector(q0, q1) + lambert_edge_vector(q1, q2) + lambert_edge_vector(q2, q3) + lambert_edge_vector(q3, q0));
		} else {
			vec3 down = vec3(0.0);
			vec3 up = vec3(0.0);
			s = horizon_edge(p0, p1, h0, h1, n, down, up) + horizon_edge(p1, p2, h1, h2, n, down, up) + horizon_edge(p2, p3, h2, h3, n, down, up) + horizon_edge(p3, p0, h3, h0, n, down, up);
			if (dot(down, down) > 0.0 && dot(up, up) > 0.0) {
				s += lambert_edge(down, up, n); // along the horizon, closing the part above it
			}
		}
		ff += abs(s);
	}
	return f.emit_color[i].rgb * ff;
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
	vec4 glow_lo; // where on the shape the glow is, in its local frame (w 1: set; unset: all of it)
	vec4 glow_hi; // w: 1 for a traced skinned mesh
};
layout(std430, set = 0, binding = 4) restrict readonly buffer Primitives {
	Primitive p[];
}
prims;

struct Node {
	vec4 lo;
	vec4 hi;
};

// Hull planes (normal, offset), mesh tree nodes (two each, as the scene tree's) and mesh triangles (three corners).
layout(std430, set = 0, binding = 10) restrict readonly buffer Geometry {
	vec4 v[];
}
geo;

// The color of the triangle the last trace hit, plus 1 (a traced skinned mesh's triangles carry their own); zero when
// it hit something else, or a triangle without one (its shape's albedo).
vec3 traced_albedo = vec3(0.0);

// While set, traces see only static bodies' shapes (what a reflection probe's capture can be trusted to hold).
bool trace_static_only = false;

// Triangles nearer than this along a ray don't count: a triangle mesh is hit from either side, so a ray from a surface
// a little behind its mesh shape (not quite where the mesh drawn is) would hit it at once.
float mesh_min_t = 0.0;

vec3 triangle_albedo(int tris, int k) {
	return vec3(geo.v[tris + k * 3].w, geo.v[tris + k * 3 + 1].w, geo.v[tris + k * 3 + 2].w);
}

// Where a local ray enters a mesh tree node's box (1e30: it misses it, or only beyond best).
float mesh_box_entry(vec3 o, vec3 inv, int at, float best) {
	vec3 t0 = (geo.v[at].xyz - o) * inv;
	vec3 t1 = (geo.v[at + 1].xyz - o) * inv;
	vec3 near_t = min(t0, t1);
	vec3 far_t = max(t0, t1);
	float enter = max(max(near_t.x, near_t.y), max(near_t.z, 0.0));
	float leave = min(min(far_t.x, far_t.y), min(far_t.z, best));
	return enter <= leave ? enter : 1e30;
}

// The nearest triangle of a mesh along a local ray (either side), walking its own tree near child first (the far
// one waits, and is skipped once a triangle nearer than its box has been found).
bool hit_mesh(int nodes, int tris, vec3 o, vec3 d, inout float t, out vec3 n) {
	bool found = false;
	vec3 inv = 1.0 / d;
	int stack[24];
	int top = 0;
	int node = 0;
	if (mesh_box_entry(o, inv, nodes, t) >= 1e30) {
		return false;
	}
	while (true) {
		vec4 lo = geo.v[nodes + node * 2];
		vec4 hi = geo.v[nodes + node * 2 + 1];
		{
			int count = floatBitsToInt(hi.w);
			if (count == 0) {
				int left = node + 1;
				int right = floatBitsToInt(lo.w);
				float tl = mesh_box_entry(o, inv, nodes + left * 2, t);
				float tr = mesh_box_entry(o, inv, nodes + right * 2, t);
				if (tl < 1e30 && tr < 1e30) {
					bool left_first = tl <= tr;
					if (top < 24) {
						stack[top++] = left_first ? right : left;
					}
					node = left_first ? left : right;
					continue;
				} else if (tl < 1e30) {
					node = left;
					continue;
				} else if (tr < 1e30) {
					node = right;
					continue;
				}
			} else {
			int first = floatBitsToInt(lo.w);
			for (int k = first; k < first + count; k++) {
				vec3 a = geo.v[tris + k * 3].xyz;
				vec3 e1 = geo.v[tris + k * 3 + 1].xyz - a;
				vec3 e2 = geo.v[tris + k * 3 + 2].xyz - a;
				vec3 pv = cross(d, e2);
				float det = dot(e1, pv);
				if (abs(det) < 1e-12) {
					continue;
				}
				float inv_det = 1.0 / det;
				vec3 tv = o - a;
				float u = dot(tv, pv) * inv_det;
				if (u < 0.0 || u > 1.0) {
					continue;
				}
				vec3 qv = cross(tv, e1);
				float w = dot(d, qv) * inv_det;
				if (w < 0.0 || u + w > 1.0) {
					continue;
				}
				float th = dot(e2, qv) * inv_det;
				if (th > mesh_min_t && th < t) {
					t = th;
					n = cross(e1, e2);
					found = true;
					traced_albedo = triangle_albedo(tris, k);
				}
			}
			}
		}
		// The next waiting node that could still hold a nearer triangle (its box again: cheaper than keeping each
		// one's distance in registers).
		bool next = false;
		while (top > 0) {
			top--;
			if (mesh_box_entry(o, inv, nodes + stack[top] * 2, t) < 1e30) {
				node = stack[top];
				next = true;
				break;
			}
		}
		if (!next) {
			break;
		}
	}
	// Facing the ray: a mesh is hit from either side.
	if (found && dot(n, d) > 0.0) {
		n = -n;
	}
	return found;
}
layout(std430, set = 0, binding = 5) restrict readonly buffer Nodes {
	Node n[];
}
bvh;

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

// The nearest of the collision shapes along a world-space ray, closer than best; its world normal.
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
	} else if (type == 5) {
		t = best;
		if (!hit_mesh(floatBitsToInt(q.shape.y), floatBitsToInt(q.shape.z), lo, ld, t, n)) {
			return false;
		}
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
		vec3 inv = 1.0 / ld;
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
	if (type != 5) {
		traced_albedo = vec3(0.0);
	}
	// Local to world for a normal: the transpose of the world-to-local rows.
	normal = normalize(n.x * q.r0.xyz + n.y * q.r1.xyz + n.z * q.r2.xyz);
	return true;
}

// Where the ray enters a node's box (1e30: it misses it, or only beyond best).
float box_entry(vec3 o, vec3 inv, vec3 lo, vec3 hi, float best) {
	vec3 t0 = (lo - o) * inv;
	vec3 t1 = (hi - o) * inv;
	vec3 near_t = min(t0, t1);
	vec3 far_t = max(t0, t1);
	float enter = max(max(near_t.x, near_t.y), max(near_t.z, 0.0));
	float leave = min(min(far_t.x, far_t.y), min(far_t.z, best));
	return enter <= leave ? enter : 1e30;
}

)"
					R"(
// The walks' stacks, in shared memory rather than registers (an array indexed at run time takes a register an entry,
// and a chain of selects an access): a thread's entries a group apart.
#ifdef MESH_WALK
const int WALK_DEPTH = 40;
#else
const int WALK_DEPTH = 16;
#endif
const uint WALK_GROUP = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
shared int walk_stack[WALK_GROUP * WALK_DEPTH];
#define WALK_AT(i) walk_stack[uint(i) * WALK_GROUP + gl_LocalInvocationIndex]

#ifdef MESH_WALK
// With triangle meshes among the shapes: the shape tree and the meshes' trees walked in one loop, a node a step (a
// shape tree node, or ~node: a node of the mesh being walked, in its own space). Rays in different meshes keep
// stepping together, where walking each mesh in a loop of its own leaves the rest of their group idle until it's done.
// The shape tree then has leaves of one shape; a mesh's entries sit above the shape tree's on the shared stack, so
// popping one of the shape tree's means the mesh is done.
int walk_world(vec3 o, vec3 d, inout float t, out vec3 normal, bool any_hit) {
	int hit = -1;
	if (f.counts.y == 0) {
		return hit;
	}
	vec3 inv = 1.0 / d;
	if (box_entry(o, inv, bvh.n[0].lo.xyz, bvh.n[0].hi.xyz, t) >= 1e30) {
		return hit;
	}
	int top = 0;
	int node = 0;
	int mesh = -1; // the record whose mesh is being walked
	int mesh_nodes = 0;
	int mesh_tris = 0;
	vec3 lo = o;
	vec3 ld = d;
	vec3 linv = inv;
	while (true) {
		bool in_mesh = node < 0;
		int at = in_mesh ? ~node : node;
		vec4 nlo;
		vec4 nhi;
		if (in_mesh) {
			nlo = geo.v[mesh_nodes + at * 2];
			nhi = geo.v[mesh_nodes + at * 2 + 1];
		} else {
			nlo = bvh.n[at].lo;
			nhi = bvh.n[at].hi;
		}
		int count = floatBitsToInt(nhi.w);
		bool entered = false;
		if (count == 0) {
			int left = at + 1;
			int right = floatBitsToInt(nlo.w);
			vec3 ro = in_mesh ? lo : o;
			vec3 rinv = in_mesh ? linv : inv;
			vec4 al;
			vec4 ah;
			vec4 bl;
			vec4 bh;
			if (in_mesh) {
				al = geo.v[mesh_nodes + left * 2];
				ah = geo.v[mesh_nodes + left * 2 + 1];
				bl = geo.v[mesh_nodes + right * 2];
				bh = geo.v[mesh_nodes + right * 2 + 1];
			} else {
				al = bvh.n[left].lo;
				ah = bvh.n[left].hi;
				bl = bvh.n[right].lo;
				bh = bvh.n[right].hi;
			}
			float tl = box_entry(ro, rinv, al.xyz, ah.xyz, t);
			float tr = box_entry(ro, rinv, bl.xyz, bh.xyz, t);
			int el = in_mesh ? ~left : left;
			int er = in_mesh ? ~right : right;
			if (tl < 1e30 && tr < 1e30) {
				bool left_first = tl <= tr;
				if (top < WALK_DEPTH) {
					WALK_AT(top) = left_first ? er : el;
					top++;
				}
				node = left_first ? el : er;
				continue;
			} else if (tl < 1e30) {
				node = el;
				continue;
			} else if (tr < 1e30) {
				node = er;
				continue;
			}
		} else if (in_mesh) {
			int first = floatBitsToInt(nlo.w);
			for (int k = first; k < first + count; k++) {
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
						n = -n;
					}
					Primitive q = prims.p[mesh];
					normal = normalize(n.x * q.r0.xyz + n.y * q.r1.xyz + n.z * q.r2.xyz);
					hit = mesh;
					traced_albedo = triangle_albedo(mesh_tris, k);
					if (any_hit) {
						return hit;
					}
				}
			}
		} else {
			int first = floatBitsToInt(nlo.w);
			for (int i = first; i < first + count; i++) {
				if (trace_static_only && prims.p[i].emission.w < 0.5) {
					continue;
				}
				vec4 shape = prims.p[i].shape;
				if (int(shape.x + 0.5) == 5) {
					// Into a mesh: the ray in its space, its own tree from its root (a leaf holds one shape).
					Primitive q = prims.p[i];
					vec3 mo = vec3(dot(q.r0.xyz, o) + q.r0.w, dot(q.r1.xyz, o) + q.r1.w, dot(q.r2.xyz, o) + q.r2.w);
					vec3 md = vec3(dot(q.r0.xyz, d), dot(q.r1.xyz, d), dot(q.r2.xyz, d));
					vec3 minv = 1.0 / md;
					int mn = floatBitsToInt(shape.y);
					if (mesh_box_entry(mo, minv, mn, t) < 1e30) {
						mesh = i;
						mesh_nodes = mn;
						mesh_tris = floatBitsToInt(shape.z);
						lo = mo;
						ld = md;
						linv = minv;
						entered = true;
						break;
					}
				} else {
					vec3 n;
					if (hit_primitive(prims.p[i], o, d, t, n)) {
						hit = i;
						normal = n;
						traced_albedo = vec3(0.0);
						if (any_hit) {
							return hit;
						}
					}
				}
			}
		}
		if (entered) {
			node = ~0;
			continue;
		}
		// The next waiting node that could still hold something nearer.
		bool found = false;
		while (top > 0) {
			top--;
			int e = WALK_AT(top);
			if (e < 0) {
				vec4 bl = geo.v[mesh_nodes + (~e) * 2];
				vec4 bh = geo.v[mesh_nodes + (~e) * 2 + 1];
				if (box_entry(lo, linv, bl.xyz, bh.xyz, t) < 1e30) {
					node = e;
					found = true;
					break;
				}
			} else {
				mesh = -1;
				if (box_entry(o, inv, bvh.n[e].lo.xyz, bvh.n[e].hi.xyz, t) < 1e30) {
					node = e;
					found = true;
					break;
				}
			}
		}
		if (!found) {
			break;
		}
	}
	return hit;
}
#else
// The nearest shape along the ray, walking the tree near child first (the far one waits on the stack, and is skipped
// when a hit closer than its box has been found by then). With any_hit, the first shape in the way will do (shadow
// rays): returns at once.
int walk_world(vec3 o, vec3 d, inout float t, out vec3 normal, bool any_hit) {
	int hit = -1;
	if (f.counts.y == 0) {
		return hit;
	}
	vec3 inv = 1.0 / d;
	int top = 0;
	int node = 0;
	if (box_entry(o, inv, bvh.n[0].lo.xyz, bvh.n[0].hi.xyz, t) >= 1e30) {
		return hit;
	}
	while (true) {
		Node nd = bvh.n[node];
		int count = floatBitsToInt(nd.hi.w);
		if (count == 0) {
			int left = node + 1;
			int right = floatBitsToInt(nd.lo.w);
			float tl = box_entry(o, inv, bvh.n[left].lo.xyz, bvh.n[left].hi.xyz, t);
			float tr = box_entry(o, inv, bvh.n[right].lo.xyz, bvh.n[right].hi.xyz, t);
			if (tl < 1e30 && tr < 1e30) {
				bool left_first = tl <= tr;
				if (top < WALK_DEPTH) {
					WALK_AT(top) = left_first ? right : left;
					top++;
				}
				node = left_first ? left : right;
				continue;
			} else if (tl < 1e30) {
				node = left;
				continue;
			} else if (tr < 1e30) {
				node = right;
				continue;
			}
		} else {
			int first = floatBitsToInt(nd.lo.w);
			for (int i = first; i < first + count; i++) {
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
		// The next waiting node that could still hold something nearer than what's been hit.
		bool found = false;
		while (top > 0) {
			top--;
			// Its box again (cheaper than keeping each waiting node's distance in registers).
			int e = WALK_AT(top);
			if (box_entry(o, inv, bvh.n[e].lo.xyz, bvh.n[e].hi.xyz, t) < 1e30) {
				node = e;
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
	vec3 inv = 1.0 / d;
	vec3 far_t = max((bvh.n[0].lo.xyz - x) * inv, (bvh.n[0].hi.xyz - x) * inv);
	return max(min(min(far_t.x, far_t.y), far_t.z), 0.0) + 1.0;
}

// The radiance cache. A slot's key is a fingerprint of its cell (odd; 0: empty, CACHE_FREED: a cell was freed there,
// which a search for another key must step past, not stop at); its cell holds where it was first hit
// (w: the frame a pixel's ray last used it), its normal (w: refinements so far), its albedo, the bounce light arriving
// (a running mean, as the GI buffer holds it) and the light leaving it.
layout(std430, set = 0, binding = 6) restrict buffer CacheKeys {
	uint k[];
}
cache_keys;
struct Cell {
	vec4 pos;
	vec4 normal;
	vec4 albedo;
	vec4 incoming;
	vec4 outgoing;
	vec4 cover; // x: the share of the cell's square on its plane that its surface covers, y: the tests it's from
	vec4 sources; // PT's: the light arriving straight from the emissives and the sky (a running mean); incoming then the bounce
};
layout(std430, set = 0, binding = 7) restrict buffer CacheCells {
	Cell c[];
}
cells;
const uint CACHE_FREED = 2u;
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

// The slot of the cell holding x (facing n), claiming an empty one when asked; -1 when the table is full there.
int cache_slot(vec3 x, vec3 n, bool claim, out bool claimed) {
	claimed = false;
	uint level = cache_level(x);
	ivec3 cell = ivec3(floor(x / (0.25 * float(1u << level))));
	vec3 a = abs(n);
	uint facing = a.x > a.y && a.x > a.z ? (n.x > 0.0 ? 0u : 1u) : (a.y > a.z ? (n.y > 0.0 ? 2u : 3u) : (n.z > 0.0 ? 4u : 5u));
	uint h = hash_u(uint(cell.x) + hash_u(uint(cell.y) + hash_u(uint(cell.z) + hash_u(facing * 8u + level))));
	uint key = hash_u(h ^ 0x9e3779b9u) | 1u;
	int freed = -1; // the first freed slot passed, reused when claiming
	for (uint i = 0u; i < 8u; i++) {
		uint slot = (h + i) & f.cache.y;
		uint was = cache_keys.k[slot];
		if (was == key) {
			return int(slot);
		}
		if (was == CACHE_FREED) {
			freed = freed < 0 ? int(slot) : freed;
			continue;
		}
		if (was == 0u) {
			if (!claim) {
				return -1;
			}
			if (freed >= 0 && atomicCompSwap(cache_keys.k[freed], CACHE_FREED, key) == CACHE_FREED) {
				claimed = true;
				return freed;
			}
			was = atomicCompSwap(cache_keys.k[slot], 0u, key);
			if (was == 0u) {
				claimed = true;
				return int(slot);
			}
			if (was == key) {
				return int(slot);
			}
		}
	}
	if (claim && freed >= 0 && atomicCompSwap(cache_keys.k[freed], CACHE_FREED, key) == CACHE_FREED) {
		claimed = true;
		return freed;
	}
	return -1;
}

// The light arriving at x (facing n), the light leaving it, or the bounce alone (what), blended from the eight refined cells
// around it as a texture is filtered: one cell's own value shows as a square patch where a reflection looks at it.
// Black when none is refined yet.
const int CACHE_ARRIVING = 0;
const int CACHE_LEAVING = 1;
const int CACHE_BOUNCE = 2; // the light arriving but straight from the emissives and the sky (PT's cells keep it apart)
vec3 smooth_cache(vec3 x, vec3 n, int what) {
	float dist = length(x - f.view_to_world[3].xyz);
	uint level = uint(clamp(floor(log2(max(dist, 1.0) / 8.0)) + 1.0, 0.0, 5.0));
	vec3 c = x / (0.25 * float(1u << level)) - 0.5;
	ivec3 base = ivec3(floor(c));
	vec3 t = c - vec3(base);
	vec3 a = abs(n);
	uint facing = a.x > a.y && a.x > a.z ? (n.x > 0.0 ? 0u : 1u) : (a.y > a.z ? (n.y > 0.0 ? 2u : 3u) : (n.z > 0.0 ? 4u : 5u));
	vec4 sum = vec4(0.0);
	for (int i = 0; i < 8; i++) {
		ivec3 o = ivec3(i & 1, (i >> 1) & 1, i >> 2);
		ivec3 cell = base + o;
		uint h = hash_u(uint(cell.x) + hash_u(uint(cell.y) + hash_u(uint(cell.z) + hash_u(facing * 8u + level))));
		uint key = hash_u(h ^ 0x9e3779b9u) | 1u;
		for (uint j = 0u; j < 8u; j++) {
			uint slot = (h + j) & f.cache.y;
			uint was = cache_keys.k[slot];
			if (was == key) {
				if (cells.c[slot].normal.w > 0.5) {
					if (reading_for_pixels) {
						cells.c[slot].pos.w = uintBitsToFloat(f.cache.x);
					}
					vec3 w3 = mix(1.0 - t, t, vec3(o));
					float w = w3.x * w3.y * w3.z;
					vec3 c = what == CACHE_LEAVING ? cells.c[slot].outgoing.rgb : cells.c[slot].incoming.rgb + (what == CACHE_ARRIVING ? cells.c[slot].sources.rgb : vec3(0.0));
					sum += vec4(c * w, w);
				}
				break;
			}
			if (was == 0u) {
				break;
			}
		}
	}
	return sum.w > 1e-4 ? sum.rgb / sum.w : vec3(0.0);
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
// Whether a ray that hit nothing within reach has left the scene (the box around every shape): only then does it see
// the background. One that ran out of reach inside a large closed space (a long tunnel) doesn't.
bool escapes(vec3 o, vec3 d, float reach) {
	if (f.counts.y == 0) {
		return true;
	}
	vec3 inv = 1.0 / d;
	vec3 t0 = (bvh.n[0].lo.xyz - o) * inv;
	vec3 t1 = (bvh.n[0].hi.xyz - o) * inv;
	vec3 far_t = max(t0, t1);
	return min(min(far_t.x, far_t.y), far_t.z) <= reach;
}

// N.L as Godot shades a light of radius p_size p_dist away: widened by how big the light looks from there, so a surface
// close to a big light is lit as if facing it.
// Not physically based: a sphere light wholly above the horizon falls off as N.L, like a point light; only one across
// the horizon reaches further, and by less. The horizon-clipped sphere form factor (Lagarde and de Rousiers, "Moving
// Frostbite to PBR", 2014) is right, but must replace Godot's wrap (light_compute's A) too, or the two disagree.
float sized_nl(float p_nl, float p_size, float p_dist) {
	if (p_size <= 0.0) {
		return p_nl;
	}
	float t = p_size / max(0.001, p_dist);
	return min(p_nl + 1.0 - inversesqrt(1.0 + t * t), 1.0);
}

// The light a surface patch receives straight from the sun and the omni lights (shadowed by the shapes), and the
// ambient light: what it shows times its albedo, before any bounce light. As Godot draws it, so what a ray reads off
// the screen and what it works out off it agree. The shadow rays are traced from the lights' side: just off the floor
// a character stands on lies inside the character, and a ray leaving it doesn't see it.
vec3 direct_light(vec3 x, vec3 n) {
	vec3 light = f.ambient.rgb;
	vec3 o = x + n * 0.02;
	float lit = min(dot(n, f.sun_direction.xyz) + f.light_size[4].x, 1.0);
	if (lit > 0.0 && f.sun_direction.w > 0.5) {
		float out_t = scene_exit(o, f.sun_direction.xyz);
		if (!blocked(o + f.sun_direction.xyz * out_t, -f.sun_direction.xyz, out_t)) {
			light += f.sun_color.rgb * lit;
		}
	}
	// Omni lights, falling off as Godot's do, shadowed by the shapes.
	for (int i = 0; i < f.counts.z; i++) {
		vec3 to = f.omni_position[i].xyz - x;
		float dist = length(to);
		vec3 l = to / max(dist, 1e-4);
		float nl = sized_nl(dot(n, l), f.light_size[i >> 2][i & 3], dist);
		if (nl <= 0.0) {
			continue;
		}
		float nd = dist * f.omni_position[i].w;
		nd *= nd;
		nd *= nd;
		nd = max(1.0 - nd, 0.0);
		float falloff = nd * nd * pow(max(dist, 1e-4), -f.omni_color[i].w);
		if (falloff <= 0.0) {
			continue;
		}
		if (blocked(o + l * (dist - 0.05), -l, dist - 0.05)) {
			continue;
		}
		light += f.omni_color[i].rgb * nl * falloff;
	}
	// Spot lights: the omni falloff inside a cone, its edge softened as Godot's are.
	for (int i = 0; i < f.counts.w; i++) {
		vec3 to = f.spot_position[i].xyz - x;
		float dist = length(to);
		vec3 l = to / max(dist, 1e-4);
		float nl = sized_nl(dot(n, l), f.light_size[2 + (i >> 2)][i & 3], dist);
		if (nl <= 0.0) {
			continue;
		}
		float cos_cone = f.spot_direction[i].w;
		float scos = max(dot(-l, f.spot_direction[i].xyz), cos_cone);
		float rim = max(1e-4, (1.0 - scos) / (1.0 - cos_cone));
		float cone = 1.0 - pow(rim, f.spot_cone[i].x);
		float nd = dist * f.spot_position[i].w;
		nd *= nd;
		nd *= nd;
		nd = max(1.0 - nd, 0.0);
		float falloff = nd * nd * pow(max(dist, 1e-4), -f.spot_color[i].w) * cone;
		if (falloff <= 0.0) {
			continue;
		}
		if (blocked(o + l * (dist - 0.05), -l, dist - 0.05)) {
			continue;
		}
		light += f.spot_color[i].rgb * nl * falloff;
	}
	return light;
}

// Whether the sun, an omni or a spot light shines on point x facing n, shadows aside: Godot's shading of it then
// depends on the view (screen_edge_on).
bool godot_lit(vec3 x, vec3 n) {
	if (f.sun_direction.w > 0.5 && dot(n, f.sun_direction.xyz) + f.light_size[4].x > 0.0) {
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

// Whether world point x on shape hit is where its glow is (its glowing surface's box, when it has one).
bool in_glow(int hit, vec3 x) {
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
	bool seen[3];
	vec3 c[3], u[3], v[3], fn[3];
	emissive_faces(x + n * 0.05, e, seen, c, u, v, fn);
	for (int a = 0; a < 3; a++) {
		if (seen[a] && dot(fn[a], n) > 0.9 && abs(dot(x - c[a], fn[a])) < 0.05 && in_glow(hit, x)) {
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

bool prev_lit(vec2 pp, bool p_on_emissive) {
	return true;
}
#endif

vec3 world_light(vec3 x, vec3 n, int hit, sampler2D depth_tex, sampler2D color_tex, bool from_pixels, bool with_glow, bool sharp) {
	reading_for_pixels = from_pixels;
	// The hit triangle's own color, if it has one (read before any shadow ray traces again).
	vec3 triangle = traced_albedo;
	// Without with_glow the emissives lit as lights go without their glow here (it would count them twice); every
	// other one glows as it is hit. Only where on the shape its glow is: a pot's light strip, not the pot.
	bool glowing_here = prims.p[hit].emission.rgb != vec3(0.0) && in_glow(hit, x);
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
			cells.c[slot].outgoing = vec4(0.0, 0.0, 0.0, glowing_here && !lit_emissive(hit) ? dot(prims.p[hit].emission.rgb * f.sun_color.w, vec3(0.2126, 0.7152, 0.0722)) : 0.0);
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
			if (!other_glow && abs(surface + v.z) < 0.1 + 0.02 * surface && !screen_not_diffuse(sp) && !view_dependent) {
				float pd;
				vec2 pp = screen_prev(sp, v, pd);
				if (on_screen(pp) && prev_lit(pp, glowing_here)) {
					vec3 seen = texelFetch(color_tex, ivec2(pp), 0).rgb;
					return glows || !glowing_here ? seen : max(seen - prims.p[hit].emission.rgb * f.sun_color.w, vec3(0.0));
				}
			}
		}
	}
#ifdef PROBE_SOURCES
	// Off screen, a reflection probe's capture may have seen the point itself (textures and all).
	if (sharp && probe_texture) {
		vec3 seen;
		if (probe_source(x, n, hit, seen)) {
			return seen;
		}
	}
#endif
	vec3 glow = glows && glowing_here ? prims.p[hit].emission.rgb * f.sun_color.w : vec3(0.0);
	if (stale_cells) {
		return glow + albedo * direct_light(x, n);
	}
	if (prims.p[hit].glow_hi.w > 0.5 && f.cache.z != 0u) {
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
		if (lit_here) {
			return glow + albedo * (direct_light(x, n) + smooth_cache(xc, n, CACHE_ARRIVING));
		}
		// Elsewhere the cells' light leaving (white: the light arriving there, direct light included).
		vec3 arriving = smooth_cache(xc, n, CACHE_LEAVING);
		return glow + albedo * (arriving != vec3(0.0) ? arriving : direct_light(x, n));
	}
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
	if (slot >= 0 && !claimed && cells.c[slot].normal.w > 0.5 && !short_lit) {
#ifdef PROBE_SOURCES
		bool lit_here = sharp && mirror_hit;
#else
		bool lit_here = sharp;
#endif
		if (!sharp) {
			return glow + cells.c[slot].outgoing.rgb;
		}
		return glow + (lit_here ? albedo * (direct_light(x, n) + smooth_cache(x, n, CACHE_ARRIVING)) : smooth_cache(x, n, CACHE_LEAVING));
	}
	// No refined cell here yet (just claimed, or not refined): the neighbors' bounce light, or a shaded point would be
	// black until its cell catches up.
	vec3 bounce = f.cache.z != 0u ? smooth_cache(x, n, arriving) : vec3(0.0);
	return glow + albedo * (direct_light(x, n) + bounce);
}

)"
					R"(
// How far along l from x a ray enters the box (center c, half axes ax, ay, az) grown by p_grow; 0 from inside it. A box
// flat along one axis (a panel) takes that axis from the other two.
float emissive_entry(vec3 x, vec3 l, vec3 c, vec3 ax, vec3 ay, vec3 az, float p_grow) {
	vec3 lens = vec3(length(ax), length(ay), length(az));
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
	bool seen[3];
	vec3 f_c[3];
	vec3 f_u[3];
	vec3 f_v[3];
	vec3 f_n[3];
	emissive_faces(x, i, seen, f_c, f_u, f_v, f_n);
	// Each face's solid angle from x: exact up close, area over distance squared far off (where they agree, and the
	// exact one runs out of float precision).
	float f_w[3];
	bool f_exact[3];
	float w_total = 0.0;
	bool alone = int(seen[0]) + int(seen[1]) + int(seen[2]) == 1; // one face: no need to weigh it
	for (int a = 0; a < 3; a++) {
		f_w[a] = 0.0;
		f_exact[a] = false;
		if (!seen[a]) {
			continue;
		}
		float lu = length(f_u[a]);
		float lv = length(f_v[a]);
		vec3 to = f_c[a] - x;
		float d2 = dot(to, to);
		if (d2 > 64.0 * 4.0 * (lu * lu + lv * lv)) {
			f_w[a] = 4.0 * lu * lv * dot(x - f_c[a], f_n[a]) / (d2 * sqrt(d2));
		} else if (alone) {
			f_w[a] = 1.0;
			f_exact[a] = true;
		} else {
			vec3 unused;
			f_w[a] = max(rect_sample(x, f_c[a] - f_u[a] - f_v[a], f_u[a] / lu, 2.0 * lu, f_v[a] / lv, 2.0 * lv, vec2(0.5), unused), 0.0);
			f_exact[a] = true;
		}
		w_total += f_w[a];
	}
	if (w_total <= 0.0) {
		return vec3(0.0);
	}
	// The face whose share of the solid angle holds xi.x, and xi.x spread over it again.
	int a = 0;
	float r = xi.x * w_total;
	while (a < 2 && (f_w[a] <= 0.0 || r >= f_w[a])) {
		r -= f_w[a];
		a++;
	}
	if (f_w[a] <= 0.0) {
		return vec3(0.0);
	}
	float p_face = f_w[a] / w_total;
	xi.x = clamp(r / max(f_w[a], 1e-12), 0.0, 1.0);
	vec3 u = f_u[a];
	vec3 v = f_v[a];
	float lu = length(u);
	float lv = length(v);
	vec3 point;
	// Light over the pdf of picking this point's direction (per solid angle), apart from the cosine at x.
	float weight;
	if (f_exact[a]) {
		weight = rect_sample(x, f_c[a] - u - v, u / lu, 2.0 * lu, v / lv, 2.0 * lv, xi, point);
	} else {
		point = f_c[a] + u * (2.0 * xi.x - 1.0) + v * (2.0 * xi.y - 1.0);
	}
	vec3 to = point - x;
	float d2 = max(dot(to, to), 1e-8);
	float dist = sqrt(d2);
	vec3 l = to / dist;
	float cos_x = dot(n, l);
	float cos_e = dot(f_n[a], -l);
	if (cos_x <= 0.0 || cos_e <= 0.0) {
		return vec3(0.0);
	}
	if (!f_exact[a]) {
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

// Whether something lies between x and the point on emissive p_index. The shadow ray stops where it enters the emissive's
// box (a little grown): collision is often coarser than what is drawn, and a lamp mounted on a wall or ceiling sits partly
// inside it. That collision would hide part of the lamp from its own sample points, a different part each frame (a
// flicker); a real occluder lies outside the box.
bool emissive_blocked(vec3 x, vec3 n, vec3 l, float dist, int p_index) {
	float reach = min(dist - 0.05, emissive_entry(x, l, f.emit_center[p_index].xyz, f.emit_x[p_index].xyz, f.emit_y[p_index].xyz, f.emit_z[p_index].xyz, 0.05) - 0.01);
	// Traced from the emissive's side: the start may lie inside a shape (the floor where a character stands in it), which
	// a ray leaving it doesn't see.
	vec3 o = x + n * 0.03;
	return reach > 0.0 && blocked(o + l * reach, -l, reach);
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

// Shared by the trace and the spatial reuse passes, spliced in at @RESTIR@.
const char *RESTIR = R"(
// A reservoir: one bounce hit standing for many rays (resampled importance sampling). Its weight is chosen so that the
// hit's light, times the cosine at the texel / pi, times the weight, averages to what all those rays would have given.
struct Reservoir {
	vec3 pos;
	vec3 nrm;
	vec3 light;
	float w_sum;
	float m;
	float target; // what the kept hit is worth to this texel: its brightness times the cosine
};

uint rng_state;
float rng() {
	rng_state = hash_u(rng_state);
	return float(rng_state >> 8) / 16777216.0;
}

float hit_target(vec3 x, vec3 n, vec3 pos, vec3 light) {
	vec3 d = pos - x;
	float len = length(d);
	if (len < 1e-4) {
		return 0.0;
	}
	return dot(light, vec3(0.2126, 0.7152, 0.0722)) * max(dot(n, d / len), 0.0);
}

void res_add(inout Reservoir r, vec3 pos, vec3 nrm, vec3 light, float target, float w, float m) {
	r.w_sum += w;
	r.m += m;
	if (w > 0.0 && rng() * r.w_sum < w) {
		r.pos = pos;
		r.nrm = nrm;
		r.light = light;
		r.target = target;
	}
}


// The reconnection's Jacobian: a hit taken from a texel at q to one at x sees its light spread by distance and angle.
float reconnect_jacobian(vec3 hit, vec3 hit_n, vec3 q, vec3 x) {
	vec3 to_q = q - hit;
	vec3 to_x = x - hit;
	return (abs(dot(hit_n, normalize(to_x))) / max(abs(dot(hit_n, normalize(to_q))), 1e-3)) * (dot(to_q, to_q) / max(dot(to_x, to_x), 1e-4));
}

// Nothing in the collision shapes between x and a kept hit. Traced from the hit: x may lie inside a shape (the floor
// where a character stands in it), which a ray leaving it doesn't see.
bool visible(vec3 x, vec3 pos) {
	vec3 d = x - pos;
	float len = length(d);
	return len <= 0.1 || !blocked(pos + d / len * 0.05, d / len, len - 0.05);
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
layout(set = 0, binding = 22) uniform sampler2D prev_unlit; // last frame's pixels not to read: unlit or glossy (1), emissive (0.5); the resolve writes them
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

// A pixel seen nearly edge on: where Godot's lights shine on it, their shading brightens toward grazing (Burley diffuse,
// the specular's Fresnel), which a ray arriving from elsewhere doesn't see (see godot_lit).
bool screen_edge_on(vec2 sp) {
	vec3 to_eye = -normalize(view_from_linear(floor(sp), 1.0, f.proj_info));
	return dot(texelFetch(normal_tex, ivec2(sp), 0).xyz * 2.0 - 1.0, to_eye) < 0.5;
}

// Last frame's image showed no unlit or glossy pixel around pp, nor an emissive at it unless the hit is on one
// (p_on_emissive): one that moved away from where this frame's pixel is still shows there, and a highlight next to the
// pixel read is thousands of times a wall's light. A read for the surface beside an emissive lands on it a pixel off
// when the camera moves: its glow isn't that surface's light.
bool prev_lit(vec2 pp, bool p_on_emissive) {
	ivec2 base = ivec2(floor(pp - 0.5));
	for (int k = 0; k < 4; k++) {
		ivec2 q = clamp(base + ivec2(k & 1, k >> 1), ivec2(0), f.sizes.xy - 1);
		if (texelFetch(prev_unlit, q, 0).r > 0.75) {
			return false;
		}
	}
	return p_on_emissive || texelFetch(prev_unlit, clamp(ivec2(pp), ivec2(0), f.sizes.xy - 1), 0).r < 0.25;
}
)";

// Rays to the bright list's cells, weighed against cosine-weighted ones (after @BRIGHT@ and an rng()).
const char *BRIGHT_SAMPLE = R"(
// Within this of its aim (cosine), a texel's aimed rays go (PASS_TRACE).
const float AIM_COS = 0.97;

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

// A ray's weight against a cosine-weighted one's: the cosine, aimed (aim_share of them, evenly within the cone about
// the aim: code, octahedral, packed) and bright-list rays' densities toward its hit h combined (the balance heuristic).
// 0 for a bright-list ray (bright_slot >= 0) that hit something else than its cell. Worked out where the hit is added,
// not carried through the tracing (registers).
float ray_weight(vec3 x, vec3 dir, vec3 n, uint code, float aim_share, float bright_share, vec3 h, vec3 hn, int bright_slot) {
	float c = dot(dir, n);
	if (c <= 0.0) {
		return 0.0;
	}
	float density = (1.0 - aim_share - bright_share) * c / 3.14159265;
	if (aim_share > 0.0 && dot(dir, oct_decode(unpackSnorm2x16(code))) >= AIM_COS) {
		density += aim_share / (6.2831853 * (1.0 - AIM_COS));
	}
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

const char *SHADERS[18] = {
	// PASS_TRACE: a few rays per texel from the surface, cosine-weighted about its normal, marched against the depth
	// buffer; a hit takes the light that point had on last frame's image. Stores the hits' light / rays (so,
	// premultiplied) and the fraction of rays that hit: misses are left to Godot's own ambient light.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2D color_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D dst;
// The bounce reservoirs (ReSTIR GI, trace size): the hit a texel keeps, as a: its position (xyz) and weight (w), b: the
// light leaving it (rgb) and how many rays it stands for (a), c: its normal (w: the texel's own, packed; negative when the
// texel just came into view). Read: last frame's; written: this frame's rays and that, for the spatial pass and the next
// frame (the spatial pass's picks don't carry over: passed on, one lucky hit spread into a patch that lasted).
layout(set = 0, binding = 8) uniform sampler2D prev_res_a;
layout(set = 0, binding = 12) uniform sampler2D prev_res_b;
layout(set = 0, binding = 14) uniform sampler2D prev_res_c;
layout(set = 0, binding = 15) uniform sampler2D prev_depth_tex; // the history's linear depth (trace size)
layout(rgba32f, set = 0, binding = 17) uniform restrict writeonly image2D res_a;
layout(rgba32f, set = 0, binding = 18) uniform restrict writeonly image2D res_b;
layout(rgba32f, set = 0, binding = 19) uniform restrict writeonly image2D res_c;
layout(rgba16f, set = 0, binding = 20) uniform restrict writeonly image2D rays_out; // the rays' plain mean light, mean inverse hit distance
layout(set = 0, binding = 21) uniform sampler2D velocity_tex;
// The kept hit's light here, traced again (in the GI buffer's units): x how much it changed where the ray now finds
// something else, y where it finds the same point (signed: that point's light is read off last frame's image, whose
// flicker cancels out over neighbors), z the larger of then and now. PASS_RETRACE (this shader with RETRACE) writes it
// before the trace.
#ifdef RETRACE
layout(rgba32f, set = 0, binding = 23) uniform restrict writeonly image2D light_change;
#else
layout(set = 0, binding = 24) uniform sampler2D change_tex;
#endif
layout(set = 0, binding = 25) uniform sampler2D aim_tex; // last frame's spatial picks (PASS_RESTIR_SPATIAL's aim)
layout(push_constant, std430) uniform Params {
	ivec4 reuse; // x: last frame's reservoirs are valid, y: history_length, z: velocity_tex is valid
}
pc;
// The ray view: for the texel at f.debug_ray.xy, each ray's start (w: how it ended, as DebugRayKind), end and light,
// three vec4 a ray, then the ray count (12: x).
layout(std430, set = 0, binding = 13) restrict writeonly buffer DebugRays {
	vec4 v[];
}
debug_rays;
// The stats view (PXTGI3D debug_view 3, f.debug_ray.w): counters summed over the frame, read back after the resolve.
layout(std430, set = 0, binding = 16) restrict buffer Stats {
	uint s[];
}
stats;

#define SCREEN_VELOCITY (pc.reuse.z != 0)
@SCREEN@
@WORLD@

@RESTIR@
@BRIGHT@
@BRIGHT_SAMPLE@
// A kept hit's light, read again from the latest image if it's in view (so a reused hit follows the light changing),
// as it was otherwise (off screen, or hidden: as the collision shapes lit it). Not valid when the screen sees past it:
// what was hit has moved away.
// Whether last frame showed the same surface at its pixel pp (pd: the depth expected there): where something just came
// into view, last frame's image holds what hid it. Loose: the history's depth is per texel, and a floor seen at a
// grazing angle changes depth a lot within one; what hid a surface is mostly well in front of it.
bool was_there(vec2 pp, float pd) {
	ivec2 tp = clamp(ivec2(pp * vec2(f.sizes.zw) / vec2(f.sizes.xy)), ivec2(0), f.sizes.zw - 1);
	float was = texelFetch(prev_depth_tex, tp, 0).r;
	return was > 0.0 && abs(was - pd) < 0.25 * pd + 0.1;
}

vec3 refreshed(vec3 pos, vec3 nrm, vec3 light, int emissives, out bool valid) {
	valid = true;
	vec3 v = (f.world_to_view * vec4(pos, 1.0)).xyz;
	// Facing away from the camera: the screen shows another surface there.
	if (v.z > -f.clip.x || dot(mat3(f.world_to_view) * nrm, v) >= 0.0) {
		return light;
	}
	vec2 q = pixel_from_view(v, f.proj_info);
	if (!on_screen(q)) {
		return light;
	}
	float d = texelFetch(depth_tex, ivec2(q), 0).r;
	float tolerance = 0.03 * -v.z + 0.02;
	if (d <= 0.0 || linear_depth(d, f.clip.x, f.clip.y) + v.z > tolerance) {
		valid = false;
		return light;
	}
	if (abs(linear_depth(d, f.clip.x, f.clip.y) + v.z) > tolerance || screen_not_diffuse(q) || (screen_edge_on(q) && godot_lit(pos, nrm))) {
		return light;
	}
	float pd;
	vec2 pp = screen_prev(q, v, pd);
	int e = emissives > 0 ? emissive_at(pos) : -1;
	if (!on_screen(pp) || !was_there(pp, pd) || !prev_lit(pp, e >= 0)) {
		return light;
	}
	vec3 seen = texelFetch(color_tex, ivec2(pp), 0).rgb;
	if (emissives > 0) {
		// The pixel shows an emissive the hit isn't on (one close in front of it): its glow isn't this hit's light.
		if (e < 0 && emissive_at((f.view_to_world * vec4(view_from_pixel(floor(q), d, f.proj_info, f.clip.x, f.clip.y), 1.0)).xyz) >= 0) {
			return light;
		}
		if (e >= 0 && e < f.shadow_lights.w) {
			seen = max(seen - f.emit_color[e].rgb, vec3(0.0));
		}
	}
	return seen;
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.zw))) {
		return;
	}
	ivec2 fp = frame_pixel(px, f.sizes.zw);
	float depth = texelFetch(depth_tex, fp, 0).r;
	bool debug_texel = f.debug_ray.z != 0 && px == f.debug_ray.xy;
	if (debug_texel) {
		debug_rays.v[12] = vec4(0.0);
	}
#ifdef RETRACE
	imageStore(light_change, px, vec4(0.0));
	if (depth <= 0.0) {
		return;
	}
#else
	imageStore(res_a, px, vec4(0.0));
	imageStore(res_b, px, vec4(0.0));
	imageStore(res_c, px, vec4(0.0));
	imageStore(rays_out, px, vec4(0.0));
	if (depth <= 0.0) {
		imageStore(dst, px, vec4(0.0));
		return;
	}
#endif
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	if (probe_overrides((f.view_to_world * vec4(p, 1.0)).xyz, 1)) {
#ifndef RETRACE
		imageStore(dst, px, vec4(0.0));
#endif
		return;
	}
	vec3 n = normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0);
	vec3 t = normalize(cross(n, abs(n.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(n, t);
	// Each dimension of a ray's sample (its direction's two angles, the march's jitter) starts from a hashed offset per
	// texel and steps along an R2 sequence by frame and ray: a texel's directions cover the hemisphere evenly over time,
	// and neighbors' are unrelated (a regular pattern brightened and darkened whole regions together).
	uint texel_hash = hash_u(uint(px.x) | (uint(px.y) << 16u));
	vec3 noise = vec3(float(hash_u(texel_hash ^ 0x68e31da4u) & 0xffffu), float(hash_u(texel_hash ^ 0xb5297a4du) & 0xffffu), float(hash_u(texel_hash ^ 0x1b56c4e9u) & 0xffffu)) / 65536.0;
	int emissives = int(f.reflect.z);

	const int RAYS = clamp(int(f.cache.w), 1, 128);
	const int STEPS = 24;
	vec3 light = vec3(0.0);
	float hits = 0.0;
	float inv_dist = 0.0; // the rays' 1 / hit distance, summed: how near what lights the texel is
	vec3 origin = ray_start(p, n);
	// The march can't tell a surface from the one it starts on any closer than this: nearer, the shapes decide.
	float near = 0.02 + 0.002 * -p.z;
	vec3 world_origin = (f.view_to_world * vec4(origin, 1.0)).xyz;
	vec3 world_n = normalize(mat3(f.view_to_world) * n);
	int own = emissives > 0 ? emissive_at(world_origin) : -1; // the emissive this texel lies on
	rng_state = hash_u(uint(px.x) | (uint(px.y) << 16u)) ^ hash_u(uint(f.misc.x) + 0x632be5abu);
	// The frame the light sources change, no march (it reads last frame's image): the shapes' hits take the cells' light,
	// which the cache pass has just started over.
	stale_image = light_restart();
	// Where this surface was last frame, in the reservoirs: none (just come into view) and it takes 4 times the rays
	// this once, so it starts close to right rather than as a blotch.
	bool seen_before = false;
	ivec2 tp = ivec2(0);
	if (pc.reuse.x != 0) {
		float expected;
		vec2 pp = prev_pixel(p, expected);
		if (on_screen(pp)) {
			tp = clamp(ivec2(pp * vec2(f.sizes.zw) / vec2(f.sizes.xy)), ivec2(0), f.sizes.zw - 1);
			seen_before = on_history_plane(tp, texelFetch(prev_depth_tex, tp, 0).r, (f.view_to_world * vec4(p, 1.0)).xyz, normalize(mat3(f.view_to_world) * n));
		}
	}
#ifdef RETRACE
	// The hit this surface kept last frame, its direction traced again: what it finds now (the same point, something come
	// in front of it, or, the point gone, what's behind it) against what it found, as last frame's reservoir weighed it.
	// Light gained shows as well as light lost.
	if (seen_before && pc.reuse.y > 0 && int(f.misc.w) == 0 && f.counts.x > 0) {
		vec4 a4 = texelFetch(prev_res_a, tp, 0);
		vec4 b4 = texelFetch(prev_res_b, tp, 0);
		vec4 c4 = texelFetch(prev_res_c, tp, 0);
		if (a4.w > 0.0 && b4.a > 0.0 && abs(c4.w) >= 1.0 && dot(unpack_normal(abs(c4.w)), world_n) > 0.9 && dot(c4.xyz, world_origin - a4.xyz) > 0.0) {
			bool there;
			vec3 now_light = refreshed(a4.xyz, c4.xyz, b4.rgb, int(f.reflect.z), there);
			vec3 to = a4.xyz - world_origin;
			float len = length(to);
			vec3 dir = to / max(len, 1e-4);
			float t = f.ambient.w;
			vec3 wn;
			int hit = trace_from(world_origin, dir, t, wn, own);
			// Something come in front of it, or the point gone: the ray passes where it was (a mover's side the camera
			// doesn't see).
			float tol = 0.05 + 0.02 * len;
			bool moved = (hit >= 0 && t < len - tol) || !there;
			moved = moved || (len < f.ambient.w - tol && (hit < 0 || t > len + tol));
			if (moved) {
				now_light = hit >= 0 ? world_light(world_origin + dir * t, wn, hit, depth_tex, color_tex, true, false, false) : vec3(0.0);
			}
			const vec3 LUM = vec3(0.2126, 0.7152, 0.0722);
			float scale = max(dot(world_n, dir), 0.0) * a4.w / 3.14159265;
			float then = dot(b4.rgb, LUM) * scale;
			float now = dot(now_light, LUM) * scale;
			// Up to a share of its light, a difference is more likely the light's own noise (read off a noisy image, from
			// where the camera is now) than a change.
			const float NOISE = 0.25;
			float change = max(abs(now - then) - NOISE * max(now, then), 0.0);
			// w: still there, in view (the trace's reuse of it).
			imageStore(light_change, px, vec4(moved ? abs(now - then) : 0.0, moved ? 0.0 : sign(now - then) * change, max(now, then), moved ? 0.0 : 1.0));
		}
	}
	return;
#endif
	const int rays_now = seen_before || int(f.misc.w) != 0 ? RAYS : min(4 * RAYS, max(RAYS, 16));
	// Where most of this surface's light came from last frame (its spatial pick): one ray in four aims at it, within a
	// cone; the rest go cosine-weighted. Each ray is weighed by the two ways' densities combined (the balance
	// heuristic), so the light found is as before, but a small bright source, seldom found by the cosine rays and then
	// worth a lot (a bright spot), is found every frame and worth little each time.
	uint aim_code = 0u; // its direction (world space, octahedral), packed
	int aimed = 0;
	if (seen_before && int(f.misc.w) == 0) {
		vec4 a = texelFetch(aim_tex, tp, 0);
		vec3 to = a.xyz - world_origin;
		if (a.w > 0.0 && dot(to, world_n) > 0.05 * length(to) && dot(to, to) > 0.01) {
			aim_code = packSnorm2x16(oct_encode(normalize(to)));
			aimed = rays_now / 4;
		}
	}
	float aim_share = float(aimed) / float(rays_now);
	// And one in four to a cell of the bright list (a source: lit directly, or glowing), when it lists any.
	int brights = bright.count > 0u && bright.total > 0.0 && f.cache.z != 0u && int(f.misc.w) == 0 ? rays_now / 4 : 0;
	float bright_share = float(brights) / float(rays_now);
	// This frame's rays, as one reservoir: a ray is worth its hit's brightness over its direction's density.
	Reservoir fresh = Reservoir(vec3(0.0), vec3(0.0), vec3(0.0), 0.0, 0.0, 0.0);
	for (int r = 0; r < rays_now; r++) {
		float index = f.misc.x * float(RAYS) + float(r);
		float u = fract(noise.x + index * 0.7548776662);
		float phi = 6.2831853 * fract(noise.y + index * 0.5698402910);
		vec3 dir = normalize(t * (sqrt(u) * cos(phi)) + b * (sqrt(u) * sin(phi)) + n * sqrt(max(0.0, 1.0 - u)));
		if (r % 4 == 3 && r / 4 < aimed) {
			vec3 aim = mat3(f.world_to_view) * oct_decode(unpackSnorm2x16(aim_code));
			float ca = 1.0 - u * (1.0 - AIM_COS);
			float sa = sqrt(max(0.0, 1.0 - ca * ca));
			vec3 aim_t = normalize(cross(aim, abs(aim.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
			dir = normalize(aim_t * (sa * cos(phi)) + cross(aim, aim_t) * (sa * sin(phi)) + aim * ca);
			if (dot(dir, n) <= 0.0) {
				continue; // below the horizon: found nothing
			}
		}
		int bright_slot = -1; // a bright-list ray: the cell it has to hit
		if (r % 4 == 2 && r / 4 < brights) {
			vec3 to;
			if (!bright_sample(world_origin, to, bright_slot) || dot(to, world_n) <= 0.0) {
				continue; // found nothing
			}
			dir = mat3(f.world_to_view) * to;
		}
		float jitter = fract(noise.z + index * 0.6180339887);
		bool found = false;
		float last = 0.0;
		vec3 world_dir = mat3(f.view_to_world) * dir;
		// The debug texel's first rays, written where they end (nothing carried through the tracing): lost until known otherwise.
		if (debug_texel && r < 4) {
			debug_rays.v[r * 3] = vec4(world_origin, 3.0);
			debug_rays.v[r * 3 + 1] = vec4(world_origin + world_dir * f.ambient.w, 0.0);
			debug_rays.v[r * 3 + 2] = vec4(0.0);
		}
		// Debug mode 3: only the collision shapes' light, to see what the world trace adds.
		for (int s = 0; s < (int(f.misc.w) >= 3 || stale_image ? 0 : STEPS); s++) {
			float along = f.misc.y * pow((float(s) + jitter) / float(STEPS), 2.0);
			float in_front = last;
			last = along;
			// How far this step went: a surface thinner than that could be stepped over.
			float stride = f.misc.y * 2.0 * (float(s) + jitter + 1.0) / float(STEPS * STEPS);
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
			// Gone behind what the screen shows: past a thin pole or into a solid wall, the screen can't tell which, so
			// the collision shapes take it from here.
			if (behind >= max(0.1 + 0.02 * surface, 1.5 * stride)) {
				break;
			}
			if (behind > 0.0) {
				// The surface the ray reached, and its light on last frame's image.
				float hit_along = refine_hit(depth_tex, origin, dir, in_front, along);
				if (hit_along < near) {
					break;
				}
				vec2 hp = clamp(pixel_from_view(origin + dir * hit_along, f.proj_info), vec2(0.0), vec2(f.sizes.xy) - 1.0);
				// A ray reaching a surface from behind went into what's behind it (the far side of a wall): the screen
				// doesn't show what it hit, so leave it to the collision shapes.
				if (dot(texelFetch(normal_tex, ivec2(hp), 0).xyz * 2.0 - 1.0, dir) > 0.0) {
					break;
				}
				// A short hit may be on what hides the real one: under a character's rounded bottom, the floor's ray goes
				// into its underside, which the screen doesn't show, and took the lit side above it instead (the floor
				// and that side then lit each other, a glow at the contact). Something of the shapes in the way: theirs.
				if (hit_along < 0.15 && f.counts.x > 0 && blocked(world_origin, world_dir, hit_along)) {
					break;
				}
				if (screen_not_diffuse(hp)) {
					break;
				}
				float hd = texelFetch(depth_tex, ivec2(hp), 0).r;
				vec3 hit_v = view_from_pixel(floor(hp), hd > 0.0 ? hd : sd, f.proj_info, f.clip.x, f.clip.y);
				vec3 hit_pos = (f.view_to_world * vec4(hit_v, 1.0)).xyz;
				vec3 hit_n = normalize(mat3(f.view_to_world) * (texelFetch(normal_tex, ivec2(hp), 0).xyz * 2.0 - 1.0));
				if (screen_edge_on(hp) && godot_lit(hit_pos, hit_n)) {
					break;
				}
				float pd;
				vec2 pp = screen_prev(hp, hit_v, pd);
				int e = emissives > 0 ? emissive_at(hit_pos) : -1;
				if ((e >= 0 && e == own) || (on_screen(pp) && (!was_there(pp, pd) || !prev_lit(pp, e >= 0)))) {
					break;
				}
				if (on_screen(pp)) {
					vec3 seen = texelFetch(color_tex, ivec2(pp), 0).rgb;
					if (emissives > 0) {
						if (e >= 0 && e < f.shadow_lights.w) {
							seen = max(seen - f.emit_color[e].rgb, vec3(0.0));
						}
					}
					float weight = ray_weight(world_origin, world_dir, world_n, aim_code, aim_share, bright_share, hit_pos, hit_n, bright_slot);
					light += seen * weight;
					hits += weight;
					inv_dist += weight / max(hit_along, 0.05);
					found = true;
					vec3 hit_light = seen;
					res_add(fresh, hit_pos, hit_n, hit_light, hit_target(world_origin, world_n, hit_pos, hit_light), 3.14159265 * weight * dot(hit_light, vec3(0.2126, 0.7152, 0.0722)), 0.0);
					if (debug_texel && r < 4) {
						debug_rays.v[r * 3] = vec4(world_origin, 0.0);
						debug_rays.v[r * 3 + 1] = vec4((f.view_to_world * vec4(origin + dir * along, 1.0)).xyz, 0.0);
						debug_rays.v[r * 3 + 2] = vec4(seen, 0.0);
					}
				}
				break;
			}
		}
		if (!found && f.counts.x > 0) {
			// Off the screen, or past what it shows: the collision shapes.
			float t = f.ambient.w;
			vec3 wn;
			int hit = trace_from(world_origin, world_dir, t, wn, own);
			if (hit >= 0) {
				vec3 hit_pos = world_origin + world_dir * t;
				float weight = ray_weight(world_origin, world_dir, world_n, aim_code, aim_share, bright_share, hit_pos, wn, bright_slot);
				vec3 seen = weight > 0.0 ? world_light(hit_pos, wn, hit, depth_tex, color_tex, true, false, false) : vec3(0.0);
				light += seen * weight;
				hits += weight;
				inv_dist += weight / max(t, 0.05);
				found = true;
				res_add(fresh, hit_pos, wn, seen, hit_target(world_origin, world_n, hit_pos, seen), 3.14159265 * weight * dot(seen, vec3(0.2126, 0.7152, 0.0722)), 0.0);
				if (debug_texel && r < 4) {
					debug_rays.v[r * 3] = vec4(world_origin, 1.0);
					debug_rays.v[r * 3 + 1] = vec4(world_origin + world_dir * t, 0.0);
					debug_rays.v[r * 3 + 2] = vec4(seen, 0.0);
				}
			}
		}
		if (debug_texel && r < 4 && !found && (f.counts.x == 0 || escapes(world_origin, world_dir, f.ambient.w))) {
			debug_rays.v[r * 3] = vec4(world_origin, 2.0);
			debug_rays.v[r * 3 + 2] = vec4(background_light(world_dir), 0.0);
		}
	}
	if (debug_texel) {
		debug_rays.v[12] = vec4(float(min(rays_now, 4)), 0.0, 0.0, 0.0);
	}
	vec4 result = vec4(light, hits) / float(rays_now);
	fresh.m = float(rays_now);
	// Reuse (ReSTIR GI), over time: the hit this surface kept last frame competes with this frame's rays, weighed by what
	// it's worth here (its light read again if it's in view). Then the spatial pass lets neighbors' compete too. In a
	// dim corner, where a few rays in many find the light, a texel keeps the ones that did, instead of a different few
	// each frame (a crawl, after the filter). Not with no history (history_length 0), nor when the light sources change:
	// the hit kept holds the old light.
	Reservoir res = fresh;
	if (seen_before && pc.reuse.y > 0 && int(f.misc.w) == 0 && !light_restart()) {
		vec4 a4 = texelFetch(prev_res_a, tp, 0);
		vec4 b4 = texelFetch(prev_res_b, tp, 0);
		vec4 c4 = texelFetch(prev_res_c, tp, 0);
		bool valid = a4.w > 0.0 && b4.a > 0.0 && abs(c4.w) >= 1.0 && dot(unpack_normal(abs(c4.w)), world_n) > 0.9 && dot(c4.xyz, world_origin - a4.xyz) > 0.0;
		vec3 hit_light = vec3(0.0);
		if (valid) {
			hit_light = refreshed(a4.xyz, c4.xyz, b4.rgb, emissives, valid);
		}
		// Something come in front of it, or it gone (PASS_RETRACE traced it again).
		if (valid && f.counts.x > 0) {
#ifdef RETRACE
			valid = visible(world_origin, a4.xyz);
#else
			valid = texelFetch(change_tex, px, 0).w > 0.5;
#endif
		}
		if (valid) {
			float target = hit_target(world_origin, world_n, a4.xyz, hit_light);
			// At most 4 frames of rays: it still follows changes, and a kept hit (and its tint) doesn't linger. Fewer
			// where the light changed around here, as for the history (PASS_TEMPORAL).
			float m = min(b4.a, 4.0 * float(RAYS));
#ifndef RETRACE
			m = min(m, float(RAYS) * (history_allowed(change_tex, depth_tex, px, depth) - 1.0));
#endif
			res_add(res, a4.xyz, c4.xyz, hit_light, target, target * a4.w * m, m);
		}
	}
	float weight = res.target > 0.0 ? res.w_sum / (res.m * res.target) : 0.0;
	imageStore(res_a, px, vec4(res.pos, weight));
	imageStore(res_b, px, vec4(res.light, res.m));
	imageStore(res_c, px, vec4(res.nrm, seen_before ? pack_normal(world_n) : -pack_normal(world_n)));
	imageStore(rays_out, px, vec4(result.rgb, inv_dist / float(rays_now)));
	result.rgb = vec3(0.0); // the spatial pass adds the bounce light
	if (f.debug_ray.w != 0) {
		atomicAdd(stats.s[0], uint(rays_now));
		atomicAdd(stats.s[1], uint(hits + 0.5));
	}
	// One bad sample would otherwise live on in the accumulation forever.
	if (f.debug_ray.w != 0 && (any(isnan(result)) || any(isinf(result)))) {
		atomicAdd(stats.s[2], 1u);
	}
	imageStore(dst, px, any(isnan(result)) || any(isinf(result)) ? vec4(0.0) : result);
}
)",
	// PASS_TEMPORAL: this frame's rays blended into what the same surface accumulated before, found by reprojecting
	// it onto last frame; a different depth there (something moved in front, or it was off screen) starts over.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 history; // x: there is history, y: history_length, z: velocity_tex is valid
}
pc;
layout(set = 0, binding = 0) uniform sampler2D trace_tex;
layout(set = 0, binding = 1) uniform sampler2D prev_accum;
layout(set = 0, binding = 2) uniform sampler2D prev_depth_tex;
layout(set = 0, binding = 3) uniform sampler2D depth_tex;
layout(rgba32f, set = 0, binding = 4) uniform restrict writeonly image2D accum;
layout(rg32f, set = 0, binding = 5) uniform restrict writeonly image2D accum_depth;
layout(set = 0, binding = 6) uniform sampler2D prev_info;
layout(set = 0, binding = 10) uniform sampler2D normal_tex;
layout(set = 0, binding = 11) uniform sampler2D rays_tex; // a: the rays' mean inverse hit distance
layout(rgba32f, set = 0, binding = 7) uniform restrict writeonly image2D info; // x: frames of history, y: mean inverse hit distance
// The long history: as accum, over up to 32 frames (or history_length, if more), cut short where the light changed.
layout(set = 0, binding = 8) uniform sampler2D prev_slow;
layout(rgba32f, set = 0, binding = 12) uniform restrict writeonly image2D slow;
layout(set = 0, binding = 14) uniform sampler2D velocity_tex;
layout(set = 0, binding = 15) uniform sampler2D change_tex; // PASS_RETRACE's light_change
// The stats view (PXTGI3D debug_view 3, f.debug_ray.w): counters summed over the frame, read back after the resolve.
layout(std430, set = 0, binding = 16) restrict buffer Stats {
	uint s[];
}
stats;

float luminance(vec3 c) {
	return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.zw))) {
		return;
	}
	ivec2 fp = frame_pixel(px, f.sizes.zw);
	float depth = texelFetch(depth_tex, fp, 0).r;
	if (depth <= 0.0) {
		imageStore(accum, px, vec4(0.0));
		imageStore(slow, px, vec4(0.0));
		imageStore(accum_depth, px, vec4(0.0));
		imageStore(info, px, vec4(0.0));
		return;
	}
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	vec3 world_n = normalize(mat3(f.view_to_world) * (texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0));
	vec3 world_p = (f.view_to_world * vec4(p, 1.0)).xyz;
	vec4 now = texelFetch(trace_tex, px, 0);
	vec4 result = now;
	vec4 slow_result = now;
	float stat_was_a = -1.0; // the history's hit fraction before this frame's blend (-1: none)
	float frames = 1.0;
	float allowed = history_allowed(change_tex, depth_tex, px, depth);
	float inv_dist = texelFetch(rays_tex, px, 0).a;
	if (pc.history.x != 0) {
		float expected;
		vec2 pp = prev_pixel(p, expected);
		if (pc.history.z != 0) {
			pp = vec2(fp) + 0.5 + texelFetch(velocity_tex, fp, 0).xy * vec2(f.sizes.xy); // moving objects too
		}
		if (on_screen(pp)) {
			// Where the texel was in the history: its own center, moved as far as its point moved on screen (in history
			// texels), so a still texel reads exactly itself.
			vec2 uv = (vec2(px) + 0.5 + (pp - vec2(fp) - 0.5) * vec2(f.sizes.zw) / vec2(f.sizes.xy)) / vec2(f.sizes.zw);
			// The four history texels around it, each only if it held this surface (the same depth, facing the same
			// way): filtered as one, a texel at an edge took its neighbor's light across it (a lit floor's onto its
			// unlit side, smeared further each frame the camera moved).
			vec2 tc = uv * vec2(f.sizes.zw) - 0.5;
			ivec2 base = ivec2(floor(tc));
			vec2 fr = tc - vec2(base);
			vec4 was_light = vec4(0.0);
			vec4 was_slow = vec4(0.0);
			vec2 was_info = vec2(0.0);
			float taken = 0.0;
			for (int k = 0; k < 4; k++) {
				ivec2 o = ivec2(k & 1, k >> 1);
				ivec2 t = base + o;
				if (any(lessThan(t, ivec2(0))) || any(greaterThanEqual(t, f.sizes.zw))) {
					continue;
				}
				vec2 dn = texelFetch(prev_depth_tex, t, 0).rg;
				if (dn.y < 1.0 || dot(unpack_normal(dn.y), world_n) < 0.9 || !on_history_plane(t, dn.x, world_p, world_n)) {
					continue;
				}
				float w = (o.x == 1 ? fr.x : 1.0 - fr.x) * (o.y == 1 ? fr.y : 1.0 - fr.y);
				was_light += texelFetch(prev_accum, t, 0) * w;
				was_slow += texelFetch(prev_slow, t, 0) * w;
				was_info += texelFetch(prev_info, t, 0).rg * w;
				taken += w;
			}
			if (taken > 0.05) {
				was_light /= taken;
				was_slow /= taken;
				was_info /= taken;
				if (!any(isnan(was_light)) && !any(isnan(was_slow)) && !any(isnan(was_info))) {
					// A surface just uncovered takes its first frames at full weight, then settles to the last
					// history_length frames (the long history: all of them, up to 32). As does every surface when the
					// light sources change.
					frames = min((light_restart() ? 0.0 : was_info.x) + 1.0, float(max(pc.history.y, 32)));
					frames = min(frames, allowed);
					float alpha = max(1.0 / frames, 1.0 / float(max(pc.history.y, 2)));
					stat_was_a = was_light.a;
					result = mix(was_light, now, alpha);
					// For a while after the light sources change, as quick to follow as the short one.
					slow_result = f.reflect.w < 60.0 ? result : mix(was_slow, now, 1.0 / frames);
					inv_dist = mix(was_info.y, inv_dist, 1.0 / frames);
				}
			}
		}
	}
	if (f.debug_ray.w != 0) {
		atomicAdd(stats.s[3], 1u);
		atomicAdd(stats.s[4], uint(clamp(now.a, 0.0, 1.0) * 10000.0 + 0.5));
		atomicAdd(stats.s[5], uint(clamp(result.a, 0.0, 1.0) * 10000.0 + 0.5));
		if (stat_was_a >= 0.0) {
			atomicAdd(stats.s[6], 1u);
			atomicAdd(stats.s[7], uint(clamp(stat_was_a, 0.0, 1.0) * 10000.0 + 0.5));
		}
		atomicAdd(stats.s[8], uint(clamp(luminance(now.rgb), 0.0, 4.0) * 10000.0 + 0.5));
		atomicAdd(stats.s[9], uint(clamp(luminance(result.rgb), 0.0, 4.0) * 10000.0 + 0.5));
		if (now.a < 0.999) {
			atomicAdd(stats.s[10], 1u);
		}
		if (result.a < 0.999) {
			atomicAdd(stats.s[11], 1u);
		}
	}
	imageStore(accum, px, result);
	imageStore(slow, px, slow_result);
	imageStore(accum_depth, px, vec4(-p.z, pack_normal(world_n), 0.0, 0.0));
	imageStore(info, px, vec4(frames, inv_dist, 0.0, 0.0));
}
)",
	// PASS_ATROUS: one pass of an edge-aware a-trous filter (3x3 taps, spaced by the pass's step) over neighbors on the
	// same surface (the same plane, facing the same way), within a reach set by how far what lights the texel is: a
	// fraction of its rays' harmonic mean hit distance, as an irradiance cache sizes a record's reach. Light from far away
	// changes slowly along a surface and is shared widely; a near wall's or a contact's isn't. A pair shares only within
	// the shorter of their reaches, so a contact's shade doesn't spread onto the open floor around it, and the wide passes
	// stop at a step in brightness (an emissive's shadow), which the first two have already cleaned of noise. PT's pixels
	// too (their guide from PASS_CAP); one without light yet takes its neighbors', even with the filter off.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 step; // x: the tap spacing
}
pc;
layout(set = 0, binding = 0) uniform sampler2D light_in;
layout(set = 0, binding = 2) uniform sampler2D guide_tex; // depth (0: no surface), view-space normal (octahedral), reach
layout(rgba16f, set = 0, binding = 4) uniform restrict writeonly image2D light_out;

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.zw))) {
		return;
	}
	vec4 c = texelFetch(light_in, px, 0);
	vec4 g = texelFetch(guide_tex, px, 0);
	float z = g.x;
	bool none = g.w < 0.0; // a PT pixel without light yet
	float reach = abs(g.w);
	float texel = abs(f.proj_info.x) * z * float(f.sizes.x) / float(f.sizes.z);
	// This pass's taps are all beyond the reach.
	if (z <= 0.0 || (!none && float(pc.step.x) * texel > 2.5 * reach)) {
		imageStore(light_out, px, c);
		return;
	}
	vec3 pos = view_from_linear(vec2(frame_pixel(px, f.sizes.zw)), z, f.proj_info);
	vec3 n = oct_decode(g.yz);
	float plane_tolerance = 0.02 + 0.01 * z;
	float lum = dot(c.rgb, vec3(0.2126, 0.7152, 0.0722));
	vec4 sum = none ? vec4(0.0) : c * 0.25;
	float weights = none ? 0.0 : 0.25;
	for (int k = 0; k < 9; k++) {
		ivec2 o = ivec2(k % 3 - 1, k / 3 - 1);
		ivec2 q = px + o * pc.step.x;
		if (k == 4 || any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, f.sizes.zw))) {
			continue;
		}
		vec4 gq = texelFetch(guide_tex, q, 0);
		if (gq.x <= 0.0 || gq.w < 0.0) {
			continue;
		}
		vec3 d = view_from_linear(vec2(frame_pixel(q, f.sizes.zw)), gq.x, f.proj_info) - pos;
		float r = min(reach, gq.w);
		float w = (o.x == 0 || o.y == 0 ? 0.125 : 0.0625) * exp(-abs(dot(n, d)) / plane_tolerance - (none ? 0.0 : dot(d, d) / (2.0 * r * r)));
		w *= pow(max(dot(n, oct_decode(gq.yz)), 0.0), 32.0);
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
		vec4 cq = texelFetch(light_in, q, 0);
		if (pc.step.x >= 4 && !none) {
			float lq = dot(cq.rgb, vec3(0.2126, 0.7152, 0.0722));
			float rd = abs(lq - lum) / max(max(lq, lum), 1e-4);
			w *= exp(-rd * rd * 8.0);
		}
		sum += cq * w;
		weights += w;
	}
	imageStore(light_out, px, weights > 0.0 ? sum / weights : c);
}
)",
	// PASS_REFLECT: one reflection ray per texel at half size, the view mirrored about a normal drawn from the surface's
	// roughness (GGX), so a mirror's rays stay together and a rough surface's spread. Marched against the depth buffer,
	// then (traced mode) the collision shapes; stores the light found and whether anything was. Surfaces rougher than
	// the cutoff, and rays that find nothing, are left to Godot's own reflection (probes, sky).
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 size;
}
pc;
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2D color_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D dst;
layout(set = 0, binding = 12) uniform sampler2DArray probe_atlas;

#define PROBE_SOURCES
bool probe_source(vec3 x, vec3 n, int hit, out vec3 seen);
// Whether this texel's ray may take its colour from a probe's capture: always on mirror-like surfaces, never past
// a roughness of 0.25 (a blurred reflection doesn't show the texture, and the line-of-sight ray costs), picked at
// random in between so the change is a blend rather than an edge.
bool probe_texture = false;
// Whether this texel's off-screen hits are lit at the point (a mirror's), or take the radiance cache's light (glossy).
bool mirror_hit = false;

@WORLD@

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
		bool hidden = blocked(x + n * 0.02, to / dist, dist - 0.05);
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
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, pc.size.xy))) {
		return;
	}
	ivec2 fp = frame_pixel(px, pc.size.xy);
	float depth = texelFetch(depth_tex, fp, 0).r;
	vec4 nr = texelFetch(normal_tex, fp, 0);
	float rough = decode_roughness(nr.w);
	if (depth <= 0.0 || int(f.reflect.x) == 0 || rough > f.reflect.y) {
		imageStore(dst, px, vec4(0.0));
		return;
	}
	vec3 n = normalize(nr.xyz * 2.0 - 1.0);
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	if (probe_overrides((f.view_to_world * vec4(p, 1.0)).xyz, 2)) {
		imageStore(dst, px, vec4(0.0));
		return;
	}
	vec3 v = normalize(p);

	// A microfacet normal from the GGX distribution, low-discrepancy over frames.
	vec2 xi = vec2(fract(ign(vec2(px)) + f.misc.x * 0.7548776662), fract(ign(vec2(px) + vec2(47.0, 17.0)) + f.misc.x * 0.5698402910));
	float a2 = rough * rough * rough * rough;
	float cos_t = sqrt((1.0 - xi.x) / (1.0 + (a2 - 1.0) * xi.x));
	float sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
	float phi = 6.2831853 * xi.y;
	vec3 t = normalize(cross(n, abs(n.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(n, t);
	vec3 h = normalize(t * (sin_t * cos(phi)) + b * (sin_t * sin(phi)) + n * cos_t);
	vec3 dir = reflect(v, h);
	if (dot(dir, n) <= 0.0) {
		dir = reflect(v, n);
	}

	vec3 origin = p + n * (0.02 + 0.002 * -p.z);
	const int STEPS = 32;
	float reach = 3.0 * f.misc.y;
	float jitter = fract(ign(vec2(px) + vec2(13.0, 101.0)) + f.misc.x * 0.6180339887);
	probe_texture = fract(ign(vec2(px) + vec2(71.0, 29.0)) + f.misc.x * 0.3819660113) < 1.0 - smoothstep(0.15, 0.25, rough);
	mirror_hit = rough < 0.06;
	vec3 light = vec3(0.0);
	bool found = false;
	float last = 0.0;
	for (int s = 0; s < STEPS; s++) {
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
				found = true;
			}
			break;
		}
	}
	if (!found && int(f.reflect.x) >= 2 && f.counts.x > 0) {
		vec3 world_origin = (f.view_to_world * vec4(origin, 1.0)).xyz;
		vec3 world_dir = mat3(f.view_to_world) * dir;
		float far = 60.0;
		vec3 wn;
		int hit = trace_world(world_origin, world_dir, far, wn);
		if (hit >= 0) {
			light = world_light(world_origin + world_dir * far, wn, hit, depth_tex, color_tex, true, true, true);
			found = true;
		}
	}
	vec4 result = found ? vec4(light, 1.0) : vec4(0.0);
	imageStore(dst, px, any(isnan(result)) || any(isinf(result)) ? vec4(0.0) : result);
}
)",
	// PASS_REFLECT_TEMPORAL: the reflection rays blended into what the same surface accumulated before (reprojected by
	// the surface, as the diffuse light is): a mirror keeps only a short history, so its reflection follows the camera,
	// a rough surface a longer one.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 size; // xy: the reflection texture, z: there is history, w: velocity_tex is valid
}
pc;
layout(set = 0, binding = 0) uniform sampler2D trace_tex;
layout(set = 0, binding = 1) uniform sampler2D prev_accum;
layout(set = 0, binding = 2) uniform sampler2D prev_depth_tex;
layout(set = 0, binding = 3) uniform sampler2D depth_tex;
layout(set = 0, binding = 4) uniform sampler2D normal_tex;
layout(rgba32f, set = 0, binding = 5) uniform restrict writeonly image2D accum;
layout(r32f, set = 0, binding = 6) uniform restrict writeonly image2D accum_depth;
layout(set = 0, binding = 14) uniform sampler2D velocity_tex;

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, pc.size.xy))) {
		return;
	}
	ivec2 fp = frame_pixel(px, pc.size.xy);
	float depth = texelFetch(depth_tex, fp, 0).r;
	if (depth <= 0.0) {
		imageStore(accum, px, vec4(0.0));
		imageStore(accum_depth, px, vec4(0.0));
		return;
	}
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	float rough = clamp(decode_roughness(texelFetch(normal_tex, fp, 0).w), 0.0, 1.0);
	vec4 now = texelFetch(trace_tex, px, 0);
	vec4 result = now;
	if (pc.size.z != 0) {
		float expected;
		vec2 pp = prev_pixel(p, expected);
		if (pc.size.w != 0) {
			pp = vec2(fp) + 0.5 + texelFetch(velocity_tex, fp, 0).xy * vec2(f.sizes.xy);
		}
		if (on_screen(pp)) {
			// As in the diffuse history: the texel's own center, moved by its point's motion.
			vec2 uv = (vec2(px) + 0.5 + (pp - vec2(fp) - 0.5) * vec2(pc.size.xy) / vec2(f.sizes.xy)) / vec2(pc.size.xy);
			float was = texture(prev_depth_tex, uv).r;
			vec4 was_light = texture(prev_accum, uv);
			if (abs(was - expected) < 0.05 * expected && !any(isnan(was_light))) {
				// The history is reprojected by the surface, but a reflection moves across it as the camera moves: it's
				// clamped to what this frame's rays around the texel found, as TAA does, tightly on a mirror (its rays
				// barely vary), looser on rougher surfaces, whose rays are noisy.
				vec4 mean = vec4(0.0);
				vec4 sq = vec4(0.0);
				for (int y = -1; y <= 1; y++) {
					for (int x = -1; x <= 1; x++) {
						vec4 c = texelFetch(trace_tex, clamp(px + ivec2(x, y), ivec2(0), pc.size.xy - 1), 0);
						mean += c;
						sq += c * c;
					}
				}
				mean /= 9.0;
				vec4 sigma = sqrt(max(sq / 9.0 - mean * mean, vec4(0.0)));
				float gamma = mix(1.25, 3.0, min(rough * 4.0, 1.0));
				was_light = clamp(was_light, mean - gamma * sigma, mean + gamma * sigma);
				// Blended with each side weighted down by its brightness (as tone mapped), so a lone bright ray (a
				// light, a glint) doesn't flare the accumulated reflection for frames.
				float take = mix(0.45, 0.06, min(sqrt(rough * 2.5), 1.0));
				float w_was = (1.0 - take) / (1.0 + dot(was_light.rgb, vec3(0.2126, 0.7152, 0.0722)));
				float w_now = take / (1.0 + dot(now.rgb, vec3(0.2126, 0.7152, 0.0722)));
				result = (was_light * w_was + now * w_now) / (w_was + w_now);
			}
		}
	}
	imageStore(accum, px, result);
	imageStore(accum_depth, px, vec4(-p.z));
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
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2D color_tex;
layout(set = 0, binding = 21) uniform sampler2D velocity_tex;
layout(push_constant, std430) uniform Params {
	ivec4 screen; // x: velocity_tex is valid, y: fast path tracing (its pixels sample the emissives)
}
pc;
#define SCREEN_VELOCITY (pc.screen.x != 0)
@SCREEN@
@WORLD@
@BRIGHT@

void main() {
	// Every cell takes a ray each frame.
	uint slot = gl_GlobalInvocationID.y * 512u + gl_GlobalInvocationID.x;
	if (slot > f.cache.y || (cache_keys.k[slot] & 1u) == 0u) {
		return;
	}
	Cell cell = cells.c[slot];
	if (f.cache.x - floatBitsToUint(cell.pos.w) > 600u) {
		cache_keys.k[slot] = CACHE_FREED;
		return;
	}
	vec3 n = normalize(cell.normal.xyz);
	vec3 origin = cell.pos.xyz + n * 0.03;
	// Inside an emissive (a lamp shown or moved where the cell was made): its rays would start in the lamp, and its samples
	// of the lamp all but touch it, each as bright as a sample may be.
	for (int i = 0; i < int(f.reflect.z); i++) {
		vec3 d = origin - f.emit_center[i].xyz;
		vec3 ax = f.emit_x[i].xyz;
		vec3 ay = f.emit_y[i].xyz;
		vec3 az = f.emit_z[i].xyz;
		if (abs(dot(d, ax)) < dot(ax, ax) && abs(dot(d, ay)) < dot(ay, ay) && abs(dot(d, az)) < dot(az, az)) {
			cache_keys.k[slot] = CACHE_FREED;
			return;
		}
	}
	vec3 t = normalize(cross(n, abs(n.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(n, t);
	float jitter = float(hash_u(slot) & 0xffffu) / 65536.0;
	float u = fract(jitter + float(f.cache.x) * 0.7548776662);
	float phi = 6.2831853 * fract(float(hash_u(slot ^ 0x5bd1e995u) & 0xffffu) / 65536.0 + float(f.cache.x) * 0.5698402910);
	vec3 dir = normalize(t * (sqrt(u) * cos(phi)) + b * (sqrt(u) * sin(phi)) + n * sqrt(max(0.0, 1.0 - u)));

	vec3 arriving = vec3(0.0);
	float far = f.ambient.w;
	vec3 wn;
	int emissives = int(f.reflect.z);
	// The frame the light sources change, what it hits holds the old light (last frame's image, the cells).
	stale_image = stale_cells = light_restart();
	// PT's cells sample the emissives as its pixels do (the ray leaves their glow out), and keep their light and the sky's
	// apart from the bounce.
	bool pt = pc.screen.y != 0;
	glow_sampled = pt;
	int hit = trace_world(origin, dir, far, wn);
	vec3 sources_now = vec3(0.0);
	if (hit >= 0) {
		arriving = world_light(origin + dir * far, wn, hit, depth_tex, color_tex, false, false, false);
	} else if (escapes(origin, dir, f.ambient.w)) {
		if (pt) {
			sources_now = background_light(dir);
		} else {
			arriving = background_light(dir);
		}
	}
	// The emissives lit as lights (PT's: all of them), sampled directly: the cell's ray leaves their glow out.
	int sampled = pt ? emissives : f.shadow_lights.w;
	if (sampled > 0) {
		uint h = hash_u(slot ^ 0x27d4eb2du);
		vec2 xi = vec2(fract(float(h & 0xffffu) / 65536.0 + float(f.cache.x) * 0.7548776662), fract(float(h >> 16u) / 65536.0 + float(f.cache.x) * 0.5698402910));
		float pick = fract(float(hash_u(slot ^ 0x165667b1u) & 0xffffu) / 65536.0 + float(f.cache.x) * 0.6180339887);
		vec3 e = sample_emissive(cell.pos.xyz, n, xi, pick, sampled);
		if (pt) {
			sources_now += e;
		} else {
			arriving += e;
		}
	}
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
	if (any(isnan(incoming))) {
		incoming = vec3(0.0);
	}
	vec3 sources = mix(cell.sources.rgb, sources_now, 1.0 / samples);
	if (any(isnan(sources))) {
		sources = vec3(0.0);
	}
	cells.c[slot].sources = vec4(sources, 0.0);
	cells.c[slot].normal.w = samples;
	vec3 leaving = cell.albedo.rgb * (direct_light(cell.pos.xyz, n) + sources + incoming);
	// Its glow, set when it was made, read again when the light sources change: a lamp switched on goes on the bright
	// list that frame, one switched off comes off it.
	if (light_restart()) {
		cell.outgoing.w = cell_glow(cell.pos.xyz, n);
	}
	cells.c[slot].outgoing = vec4(leaving, cell.outgoing.w);
	// A source (lit directly, or glowing: more light leaving than arriving) goes on the bright list, by power: its
	// luminance times its area in the cell. incoming.w: its place there + 1.
	float listed = 0.0;
	// Not an emissive's glow where PT's pixels sample the emissives: the bright list's rays would find it left out.
	float shine = dot(leaving, vec3(0.2126, 0.7152, 0.0722)) + (pc.screen.y != 0 && cell.outgoing.w > 0.0 && emissive_at(cell.pos.xyz) >= 0 ? 0.0 : cell.outgoing.w);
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
		float power = shine * size * size * cover / max(max(abs(n.x), abs(n.y)), abs(n.z));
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
	cells.c[slot].incoming = vec4(incoming, listed);
}
)",
	// PASS_RESOLVE: up to Godot's GI buffer size, each pixel taking the accumulated texels around it that lie on the
	// same surface (close in depth, facing the same way). Written as Godot's ambient buffer: rgb the light the hits
	// saw, alpha the fraction that hit, which the surface shader mixes over its own ambient light, then multiplies by
	// the albedo. The reflection buffer is left to Godot (alpha 0).
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 out_size;
}
pc;
layout(set = 0, binding = 0) uniform sampler2D accum_tex;
layout(set = 0, binding = 1) uniform sampler2D accum_depth_tex;
layout(set = 0, binding = 2) uniform sampler2D depth_tex;
layout(set = 0, binding = 3) uniform sampler2D normal_tex;
layout(set = 0, binding = 6) uniform sampler2D color_tex;
layout(rgba16f, set = 0, binding = 4) uniform restrict writeonly image2D ambient_buffer;
layout(rgba16f, set = 0, binding = 5) uniform restrict writeonly image2D reflection_buffer;
layout(set = 0, binding = 7) uniform sampler2D reflect_tex;
layout(set = 0, binding = 8) uniform sampler2D reflect_depth_tex;
layout(r8, set = 0, binding = 10) uniform restrict writeonly image2D unlit_out; // for next frame's trace: unlit or glossy (1), emissive (0.5)
// The stats view (PXTGI3D debug_view 3, f.debug_ray.w): counters summed over the frame, read back after the resolve.
layout(std430, set = 0, binding = 16) restrict buffer Stats {
	uint s[];
}
stats;
layout(set = 0, binding = 12) uniform sampler2DArray probe_atlas;
layout(set = 0, binding = 13) uniform sampler2DArray shadow_mask; // the traced shadows (f.shadow_lights)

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

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, pc.out_size.xy))) {
		return;
	}
	ivec2 fp = frame_pixel(px, pc.out_size.xy);
	float depth = texelFetch(depth_tex, fp, 0).r;
	float nw = texelFetch(normal_tex, fp, 0).w;
	if (depth <= 0.0) {
		imageStore(unlit_out, fp, vec4(0.0));
		imageStore(ambient_buffer, px, vec4(0.0));
		imageStore(reflection_buffer, px, vec4(0.0));
		return;
	}
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	// An emissive's pixels: half (only a read landing on one is refused).
	bool glow_pixel = emissive_at((f.view_to_world * vec4(p, 1.0)).xyz) >= 0;
	imageStore(unlit_out, fp, vec4(unlit_pixel(nw) || decode_roughness(nw) < 0.35 ? 1.0 : (glow_pixel ? 0.5 : 0.0)));
	vec4 nr = texelFetch(normal_tex, fp, 0);
	vec3 n = normalize(nr.xyz * 2.0 - 1.0);
	float d = -p.z;
	// The emissives lit as lights: their shadows here, read early (used last).
	vec4 emissive_shadow = vec4(0.0);
	for (int i = 0; i < min(f.shadow_lights.w, 4); i++) {
		emissive_shadow[i] = texelFetch(shadow_mask, ivec3(fp, i), 0).r;
	}

	// Reflections: the half-size reflection texels on the same surface around this pixel, blurred more the rougher the
	// surface; alpha is how many of their rays found something, the rest left to Godot's reflection (probes, sky).
	vec4 reflection = vec4(0.0);
	float rough = clamp(decode_roughness(nr.w), 0.0, 1.0);
	// Only surfaces smooth enough to have taken reflection rays gather them.
	if (int(f.reflect.x) != 0 && rough <= f.reflect.y) {
		vec2 rc = (vec2(fp) + 0.5) * vec2(pc.out_size.zw) / vec2(f.sizes.xy) - 0.5;
		ivec2 rb = ivec2(floor(rc));
		float spread = 0.35 + 4.0 * sqrt(rough);
		vec4 rsum = vec4(0.0);
		float rweights = 0.0;
		for (int y = -1; y <= 2; y++) {
			for (int x = -1; x <= 2; x++) {
				ivec2 t = clamp(rb + ivec2(x, y), ivec2(0), pc.out_size.zw - 1);
				float tz = texelFetch(reflect_depth_tex, t, 0).r;
				if (tz <= 0.0) {
					continue;
				}
				vec3 tn = normalize(texelFetch(normal_tex, frame_pixel(t, pc.out_size.zw), 0).xyz * 2.0 - 1.0);
				vec2 o = vec2(t) - rc;
				float w = exp(-dot(o, o) / (2.0 * spread * spread)) * exp(-abs(tz - d) / (0.03 * d + 0.01)) * pow(max(dot(tn, n), 0.0), 32.0);
				// Weighted down by brightness too: a lone bright texel among dim ones is a glint, not the surface.
				vec4 rt = texelFetch(reflect_tex, t, 0);
				w /= 1.0 + dot(rt.rgb, vec3(0.2126, 0.7152, 0.0722));
				rsum += rt * w;
				rweights += w;
			}
		}
		if (rweights > 1e-4) {
			vec4 r = rsum / rweights;
			// Faded out over the last quarter of the cutoff, so neighboring roughnesses on either side of it don't
			// switch between two different reflections.
			float fade = smoothstep(0.0, 1.0, (f.reflect.y - rough) / max(0.25 * f.reflect.y, 1e-3));
			reflection = vec4(r.a > 1e-3 ? r.rgb / r.a : vec3(0.0), r.a * fade);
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
			}
		}
	}
	imageStore(reflection_buffer, px, reflection);

	int debug = int(f.misc.w);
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

	vec2 tc = (vec2(fp) + 0.5) * vec2(f.sizes.zw) / vec2(f.sizes.xy) - 0.5;
	ivec2 base = ivec2(floor(tc));
	vec4 sum = vec4(0.0);
	float weights = 0.0;
	for (int y = -1; y <= 2; y++) {
		for (int x = -1; x <= 2; x++) {
			ivec2 t = clamp(base + ivec2(x, y), ivec2(0), f.sizes.zw - 1);
			float tz = texelFetch(accum_depth_tex, t, 0).r;
			if (tz <= 0.0) {
				continue;
			}
			vec3 tn = normalize(texelFetch(normal_tex, frame_pixel(t, f.sizes.zw), 0).xyz * 2.0 - 1.0);
			vec2 o = vec2(t) - tc;
			float w = exp(-dot(o, o) * 0.5) * exp(-abs(tz - d) / (0.03 * d + 0.01)) * pow(max(dot(tn, n), 0.0), 8.0);
			sum += texelFetch(accum_tex, t, 0) * w;
			weights += w;
		}
	}
	if (weights <= 1e-4) {
		// A sliver of a surface (a face seen edge on) that no texel shares: the texels around at a similar depth,
		// whichever way they face, rather than none (which left the sliver black).
		for (int y = -1; y <= 2; y++) {
			for (int x = -1; x <= 2; x++) {
				ivec2 t = clamp(base + ivec2(x, y), ivec2(0), f.sizes.zw - 1);
				float tz = texelFetch(accum_depth_tex, t, 0).r;
				if (tz <= 0.0) {
					continue;
				}
				vec2 o = vec2(t) - tc;
				float w = exp(-dot(o, o) * 0.5) * exp(-abs(tz - d) / (0.1 * d + 0.05));
				sum += texelFetch(accum_tex, t, 0) * w;
				weights += w;
			}
		}
	}
	vec4 gi = weights > 1e-4 ? sum / weights : vec4(0.0);
	if (debug == 4) {
		imageStore(ambient_buffer, px, vec4(vec3(gi.a), 1.0));
		return;
	}
	// Fast Path Tracing's other emissives: their exact light here, times the share of it the shared layer finds reaching.
	float reaching = f.nee.x >= 0.0 ? texelFetch(shadow_mask, ivec3(fp, int(f.nee.x)), 0).r : 0.0;
	if (reaching > 0.0) {
		vec3 xw = (f.view_to_world * vec4(p + n * (0.001 + 0.0003 * d), 1.0)).xyz;
		vec3 nw = normalize(mat3(f.view_to_world) * n);
		for (int i = int(f.shadow_lights.w); i < int(f.reflect.z); i++) {
			gi.rgb += emissive_light_exact(xw, nw, i) * reaching;
		}
	}
	// The emissives lit as lights: their exact light here, times their shadow at this pixel.
	if (max(max(emissive_shadow.x, emissive_shadow.y), max(emissive_shadow.z, emissive_shadow.w)) > 0.0) {
		vec3 xw = (f.view_to_world * vec4(p + n * (0.001 + 0.0003 * d), 1.0)).xyz;
		vec3 nw = normalize(mat3(f.view_to_world) * n);
		for (int i = 0; i < min(f.shadow_lights.w, 4); i++) {
			if (emissive_shadow[i] > 0.0) {
				gi.rgb += emissive_light_exact(xw, nw, i) * emissive_shadow[i];
			}
		}
	}
	// rgb is premultiplied by the fraction of rays that hit (alpha), so the surface shader's mix with its own ambient
	// light gives ambient * (1 - alpha) + rgb; light from the emissive samples alone (no ray hit) keeps a small alpha,
	// enough that rgb stays within half floats.
	float alpha = gi.a;
	if (max(gi.r, max(gi.g, gi.b)) > 0.0) {
		alpha = max(alpha, max(1e-3, max(gi.r, max(gi.g, gi.b)) * f.misc.z / 30000.0));
	}
	vec3 light = alpha > 0.0 ? gi.rgb / alpha : vec3(0.0);
	if (f.debug_ray.w != 0) {
		atomicAdd(stats.s[12], 1u);
		atomicAdd(stats.s[13], uint(clamp(alpha, 0.0, 1.0) * 1000.0 + 0.5));
		if (alpha < 0.999) {
			atomicAdd(stats.s[14], 1u);
		}
	}
	imageStore(ambient_buffer, px, vec4(light * f.misc.z, alpha));
}
)",
	// PASS_REFLECT_FILTER: one pass of an edge-avoiding a-trous filter over the accumulated reflections (5x5 taps, spaced
	// by the pass's step): a glossy surface's one-ray-a-texel reflection averaged with its neighbors on the same surface
	// (the same plane, facing the same way, about as rough), over a reach growing with its roughness; a mirror's left as
	// it is. The history itself stays unfiltered: this only feeds the resolve.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	ivec4 step; // x: the tap spacing, zw: the reflection texture's size
}
pc;
layout(set = 0, binding = 0) uniform sampler2D light_in;
layout(set = 0, binding = 1) uniform sampler2D reflect_depth_tex;
layout(set = 0, binding = 2) uniform sampler2D normal_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D light_out;

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	ivec2 size = pc.step.zw;
	if (any(greaterThanEqual(px, size))) {
		return;
	}
	vec4 c = texelFetch(light_in, px, 0);
	float z = texelFetch(reflect_depth_tex, px, 0).r;
	vec2 fpc = vec2(frame_pixel(px, size));
	vec4 nr = texelFetch(normal_tex, ivec2(fpc), 0);
	float rough = clamp(decode_roughness(nr.w), 0.0, 1.0);
	// The reach in texels a roughness spreads a reflection over: none for a mirror.
	float reach = 16.0 * rough;
	// Nothing to do for a mirror, nor past the roughness cutoff (no traced reflection there).
	if (z <= 0.0 || reach < 0.3 || rough > f.reflect.y) {
		imageStore(light_out, px, c);
		return;
	}
	vec3 pos = view_from_linear(fpc, z, f.proj_info);
	vec3 n = normalize(nr.xyz * 2.0 - 1.0);
	const float k[3] = float[](0.375, 0.25, 0.0625);
	vec4 sum = vec4(0.0);
	float weights = 0.0;
	for (int y = -2; y <= 2; y++) {
		for (int x = -2; x <= 2; x++) {
			ivec2 q = px + ivec2(x, y) * pc.step.x;
			if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) {
				continue;
			}
			float zq = texelFetch(reflect_depth_tex, q, 0).r;
			if (zq <= 0.0) {
				continue;
			}
			vec2 fq = vec2(frame_pixel(q, size));
			vec4 nrq = texelFetch(normal_tex, ivec2(fq), 0);
			vec3 nq = normalize(nrq.xyz * 2.0 - 1.0);
			float rq = clamp(decode_roughness(nrq.w), 0.0, 1.0);
			float d2 = float(x * x + y * y) * float(pc.step.x * pc.step.x);
			float plane = abs(dot(n, view_from_linear(fq, zq, f.proj_info) - pos));
			float w = k[abs(x)] * k[abs(y)];
			w *= exp(-d2 / (2.0 * reach * reach));
			w *= exp(-plane / (0.02 + 0.01 * z));
			// Facing about the same way: a normal map's bumps are one surface (their reflections vary, and that's
			// what averages out), a corner isn't.
			w *= pow(max(dot(n, nq), 0.0), 8.0);
			w *= exp(-abs(rq - rough) / 0.05);
			sum += texelFetch(light_in, q, 0) * w;
			weights += w;
		}
	}
	imageStore(light_out, px, weights > 1e-6 ? sum / weights : c);
}
)",
	// PASS_RESTIR_SPATIAL: each texel's reservoir and those of a few around it on the same surface (this frame's, after the
	// trace pass's reuse over time) compete; the one kept gives the texel's bounce light.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
@WORLD@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict image2D trace_img; // + the bounce light
layout(set = 0, binding = 8) uniform sampler2D in_res_a;
layout(set = 0, binding = 12) uniform sampler2D in_res_b;
layout(set = 0, binding = 14) uniform sampler2D in_res_c;
layout(set = 0, binding = 15) uniform sampler2D rays_tex;
layout(rgba32f, set = 0, binding = 17) uniform restrict writeonly image2D aim_img; // the hit picked (w: 1), for next frame's trace
@RESTIR@

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.zw))) {
		return;
	}
	ivec2 fp = frame_pixel(px, f.sizes.zw);
	float depth = texelFetch(depth_tex, fp, 0).r;
	imageStore(aim_img, px, vec4(0.0));
	if (depth <= 0.0) {
		return;
	}
	vec3 rays = texelFetch(rays_tex, px, 0).rgb;
	vec4 own_a = texelFetch(in_res_a, px, 0);
	vec4 own_b = texelFetch(in_res_b, px, 0);
	if (int(f.misc.w) != 0) {
		// The debug modes: the plain rays.
		imageStore(trace_img, px, imageLoad(trace_img, px) + vec4(rays, 0.0));
		return;
	}
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	vec3 n = normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0);
	vec3 x = (f.view_to_world * vec4(ray_start(p, n), 1.0)).xyz;
	vec3 xn = normalize(mat3(f.view_to_world) * n);
	rng_state = hash_u(uint(px.x) | (uint(px.y) << 16u)) ^ hash_u(uint(f.misc.x) + 0x9e3779b9u);

	Reservoir res = Reservoir(vec3(0.0), vec3(0.0), vec3(0.0), 0.0, 0.0, 0.0);
	if (own_b.a > 0.0) {
		// Its own kept hit may be hidden too: a screen ray that slipped through a wall (seen from far, a wall is thinner
		// than the depth test's allowance). Checked against the collision shapes, as the neighbors' are below.
		bool seen = own_a.w <= 0.0 || f.counts.x == 0 || visible(x, own_a.xyz);
		float target = seen ? hit_target(x, xn, own_a.xyz, own_b.rgb) : 0.0;
		res_add(res, own_a.xyz, texelFetch(in_res_c, px, 0).xyz, own_b.rgb, target, target * own_a.w * own_b.a, own_b.a);
	}
	// Just come into view: twice the neighbors, from further, to start close to right.
	bool new_texel = texelFetch(in_res_c, px, 0).w < 0.0;
	int taps = new_texel ? 8 : 4;
	float reach = new_texel ? 12.0 : 8.0;
	for (int k = 0; k < taps; k++) {
		// Neighbors 2 to reach texels away, on the same surface (facing and plane alike).
		float a = 6.2831853 * rng();
		ivec2 q = px + ivec2(round(vec2(cos(a), sin(a)) * (2.0 + (reach - 2.0) * rng())));
		if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, f.sizes.zw))) {
			continue;
		}
		ivec2 q_fp = frame_pixel(q, f.sizes.zw);
		float q_depth = texelFetch(depth_tex, q_fp, 0).r;
		if (q_depth <= 0.0) {
			continue;
		}
		vec3 q_v = view_from_pixel(vec2(q_fp), q_depth, f.proj_info, f.clip.x, f.clip.y);
		vec3 q_n = normalize(texelFetch(normal_tex, q_fp, 0).xyz * 2.0 - 1.0);
		if (dot(q_n, n) < 0.9 || abs(dot(q_v - p, n)) > 0.05 * -p.z) {
			continue;
		}
		vec4 a4 = texelFetch(in_res_a, q, 0);
		vec4 b4 = texelFetch(in_res_b, q, 0);
		if (a4.w <= 0.0 || b4.a <= 0.0) {
			continue;
		}
		vec3 hit_n = texelFetch(in_res_c, q, 0).xyz;
		// Seen from behind here: what lit its other side (a wall's inside, from outside it) doesn't reach this texel.
		if (dot(hit_n, x - a4.xyz) <= 0.0) {
			continue;
		}
		vec3 q_w = (f.view_to_world * vec4(ray_start(q_v, q_n), 1.0)).xyz;
		// Its weight was per solid angle at q: here the hit covers jac times as much.
		float jac = reconnect_jacobian(a4.xyz, hit_n, q_w, x);
		// Seen from too different a distance or angle (a hit near a corner, from across it): skipped, as a rare huge
		// weight is a bright texel. The rest bounded, at some bias.
		if (jac > 10.0 || jac < 0.1) {
			continue;
		}
		jac = clamp(jac, 1.0 / 3.0, 3.0);
		float target = hit_target(x, xn, a4.xyz, b4.rgb);
		// Hidden from this texel (past an edge, behind a pole): its rays count, its light doesn't.
		if (f.counts.x > 0 && !visible(x, a4.xyz)) {
			res.m += b4.a;
			continue;
		}
		res_add(res, a4.xyz, hit_n, b4.rgb, target, target * a4.w * jac * b4.a, b4.a);
	}
	float weight = res.target > 0.0 ? res.w_sum / (res.m * res.target) : 0.0;
	vec3 bounce = vec3(0.0);
	if (res.target > 0.0) {
		bounce = res.light * max(dot(xn, normalize(res.pos - x)), 0.0) / 3.14159265 * weight;
	}
	imageStore(trace_img, px, imageLoad(trace_img, px) + vec4(bounce, 0.0));
	if (res.target > 0.0) {
		imageStore(aim_img, px, vec4(res.pos, 1.0));
	}
}
)",
	// PASS_REFERENCE (PXTGI3D path_traced_reference): the GI buffer path traced against the collision shapes alone (no
	// screen rays, cache, reuse or filter), summed over frames while nothing changes. A ground truth to hold the rest
	// against, true where the shapes are the scene.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D ambient_buffer;
layout(rgba32f, set = 0, binding = 8) uniform restrict image2D sum_img; // rgb: light (premultiplied, as the trace's), a: first rays that hit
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
	float lit = min(dot(n, f.sun_direction.xyz) + f.light_size[4].x, 1.0);
	if (lit > 0.0 && f.sun_direction.w > 0.5 && lit_from(x + f.sun_direction.xyz * scene_exit(x, f.sun_direction.xyz), x)) {
		light += f.sun_color.rgb * lit;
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

// One path from x: the light it brings back (nothing when the first ray misses: Godot's ambient light takes those) and
// whether that first ray hit.
vec4 path(vec3 x, vec3 n) {
	vec3 light = emissive_light(x, n);
	vec3 weight = vec3(1.0);
	float first_hit = 0.0;
	int own = int(f.reflect.z) > 0 ? emissive_at(x) : -1;
	for (int bounce = 0; bounce < 16; bounce++) {
		vec3 dir = cosine_dir(n);
		float t = 1e4;
		vec3 hn;
		int hit = trace_from(x, dir, t, hn, bounce == 0 ? own : -1);
		if (hit < 0) {
			if (bounce > 0 && escapes(x, dir, 1e4)) {
				light += weight * background_light(dir);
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
		vec3 albedo = triangle.x > 0.5 ? triangle - 1.0 : prims.p[hit].albedo.rgb;
		if (prims.p[hit].emission.rgb != vec3(0.0) && in_glow(hit, y) && !sampled_emissive(hit)) {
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
	ivec2 fp = frame_pixel(px, pc.ref.zw);
	float depth = texelFetch(depth_tex, fp, 0).r;
	if (depth <= 0.0) {
		imageStore(sum_img, px, vec4(0.0));
		imageStore(ambient_buffer, px, vec4(0.0));
		return;
	}
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	vec3 n = normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0);
	vec3 x = (f.view_to_world * vec4(ray_start(p, n), 1.0)).xyz;
	vec3 xn = normalize(mat3(f.view_to_world) * n);
	rng_state = hash_u(uint(px.x) | (uint(px.y) << 16u)) ^ hash_u(uint(pc.ref.x) * 0x9e3779b9u + 1u);
	vec4 sum = pc.ref.x > 0 ? imageLoad(sum_img, px) : vec4(0.0);
	for (int i = 0; i < pc.ref.y; i++) {
		sum += path(x, xn);
	}
	imageStore(sum_img, px, sum);
	if (int(f.misc.w) == 7 && f.shadow_lights.x > 0) {
		return; // the shadow passes show the mask
	}
	// As the resolve writes it: the light per ray that hit, and the share that hit.
	vec4 gi = sum / float(max(pc.ref.x + pc.ref.y, 1));
	float alpha = gi.a;
	if (alpha < 1e-3 && max(gi.r, max(gi.g, gi.b)) > 0.0) {
		alpha = 1e-3;
	}
	imageStore(ambient_buffer, px, vec4(alpha > 0.0 ? gi.rgb / alpha * f.misc.z : vec3(0.0), alpha));
}
)",
	// PASS_SHADOW: per pixel and light, whether the light reaches the surface (1) or not (0), as a shadow map would
	// say; Godot's light shading reads it in place of one. A light with a size gets one ray to a random point on it,
	// which PASS_SHADOW_FILTER averages into its penumbra.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
// The lights with a size: x 0 lit, or how far away it's blocked; y the sample's weight (0: none, the surface faces away
// from the point picked: that light reaches it at no angle, shadow or not).
layout(rg16f, set = 0, binding = 2) uniform restrict writeonly image2DArray raw_img;
layout(r8, set = 0, binding = 3) uniform restrict writeonly image2DArray mask_img;
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D ambient_buffer; // the Shadow Mask debug view's
layout(push_constant, std430) uniform Params {
	ivec4 out_size; // xy: the GI buffer's size
}
pc;
#define INSIDE_SHAPE
@WORLD@

// How far along view direction l from view point o the depth buffer shows something in the way, within reach (-1:
// nothing): what the shapes don't have (a hand, a prop without a body), where it touches or nearly touches. Steps
// closer together near o. q: the point found behind what's seen, sp: what's seen there.
float screen_hit(vec3 o, vec3 l, float reach, out vec3 q, out vec3 sp) {
	vec2 start = pixel_from_view(o, f.proj_info);
	for (int i = 1; i <= 16; i++) {
		float s = float(i) / 16.0;
		q = o + l * (reach * s * s);
		if (-q.z < f.clip.x) {
			break;
		}
		vec2 qp = pixel_from_view(q, f.proj_info);
		if (!on_screen(qp)) {
			break;
		}
		if (distance(qp, start) < 2.0) {
			continue;
		}
		float sd = texelFetch(depth_tex, ivec2(qp), 0).r;
		if (sd <= 0.0) {
			continue;
		}
		float surface = linear_depth(sd, f.clip.x, f.clip.y);
		float behind = -q.z - surface;
		if (behind > 0.01 + 0.003 * surface && behind < 0.15 + 0.01 * surface) {
			// Taken as thick where it faces the camera, thin toward its outline, as a rounded body is.
			sp = view_from_pixel(floor(qp), sd, f.proj_info, f.clip.x, f.clip.y);
			vec3 sn = normalize(texelFetch(normal_tex, ivec2(qp), 0).xyz * 2.0 - 1.0);
			if (behind < (0.15 + 0.01 * surface) * max(dot(sn, -normalize(sp)), 0.0)) {
				return reach * s * s;
			}
		}
	}
	return -1.0;
}

// A pixel's random numbers for light i this frame: its own start, stepped through a low-discrepancy sequence (R3) frame
// by frame. Not a pattern shared by the pixels around (noise shifted each frame): their points on the light then moved
// together, and a penumbra's mean over many of them flickered as one.
vec3 light_xi(ivec2 px, int i) {
	uint h = hash_u((uint(px.x) | (uint(px.y) << 16u)) ^ hash_u(uint(i) + 0x632be5abu));
	uint g = hash_u(h);
	return fract(vec3(float(h & 0xffffu), float(h >> 16u), float(g & 0xffffu)) / 65536.0 + f.misc.x * vec3(0.8191725134, 0.6710436067, 0.5497004779));
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.xy))) {
		return;
	}
	int count = f.shadow_lights.x;
	int soft = f.shadow_lights.y;
	float depth = texelFetch(depth_tex, px, 0).r;
	vec4 nr = texelFetch(normal_tex, px, 0);
	bool show = int(f.misc.w) == 7 && soft == 0; // with soft lights, the filter shows the mask
	ivec2 shown = ivec2(vec2(px) * vec2(pc.out_size.xy) / vec2(f.sizes.xy));
	// The sky, and unlit materials: no light shading reads it.
	if (depth <= 0.0 || unlit_pixel(nr.w)) {
		for (int i = 0; i < count; i++) {
			if (i < soft) {
				imageStore(raw_img, ivec3(px, i), vec4(0.0));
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
	// The rays leave from just off the surface (see hit_primitive for the shapes they start inside).
	vec3 o = p + n * (0.001 + 0.0003 * -p.z);
	vec3 x = (f.view_to_world * vec4(o, 1.0)).xyz;
	vec3 xn = normalize(mat3(f.view_to_world) * n);
	mesh_min_t = 0.005 + 0.001 * -p.z;
	for (int i = 0; i < count; i++) {
		vec4 lp = f.shadow_light_pos[i];
		vec4 ld = f.shadow_light_dir[i];
		vec3 to = lp.w <= 0.0 ? lp.xyz : lp.xyz - x;
		float dist = length(to);
		// Out of its range or cone the light gives nothing there: lit or not makes no difference.
		bool reached = lp.w <= 0.0 || (dist < lp.w && (ld.w < -1.5 || dot(-to / max(dist, 1e-4), ld.xyz) > ld.w - 0.01));
		vec3 l = to / max(dist, 1e-4);
		bool pooled = float(i) == f.nee.x; // Fast Path Tracing's emissives, all in this one layer
		bool emissive = i < f.shadow_lights.w || pooled;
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
			// where it's below the surface's horizon, as that part of the light doesn't reach it.
			mat2x3 disk = across(l) * f.shadow_light_size[i >> 2][i & 3]; // a sun's 1 m away, along to
			vec2 xi = light_xi(px, i).xy;
			vec3 picked = to;
			for (int k = 0; k < 4; k++) {
				picked = to + disk * (sqrt(xi.x) * vec2(cos(6.2831853 * xi.y), sin(6.2831853 * xi.y)));
				if (dot(xn, picked) > 0.0) {
					break;
				}
				xi = fract(xi + vec2(0.7548776662, 0.5698402910));
			}
			dist = length(picked);
			l = picked / max(dist, 1e-4);
		}
		float reach = emissive ? min(dist - 0.05, emissive_entry(x, l, f.emit_center[e].xyz, f.emit_x[e].xyz, f.emit_y[e].xyz, f.emit_z[e].xyz, 0.05) - 0.01) : (lp.w <= 0.0 ? scene_exit(x, l) : dist - 0.01);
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
			// The walk to the light, then, where the depth buffer shows something in the way, one from there to what it
			// shows (on the pixel's centre: the outline of a shape partly covering it): a shape on the way is what's seen,
			// thinner there than taken, the ray passing behind it. One call in a loop: a second would make the shader
			// heavier everywhere.
			vec3 wo = x;
			vec3 wd = l;
			float wt = reach;
			float seen = -1.0;
			while (true) {
				float t = wt;
				vec3 hn;
				bool hit = walk_world(wo, wd, t, hn, true) >= 0;
				if (seen >= 0.0) {
					if (!hit) {
						lit = 0.0;
						blocker = max(seen, 1e-3);
					}
					break;
				}
				if (hit) {
					lit = 0.0;
					blocker = t;
					break;
				}
				vec3 q;
				vec3 sp;
				seen = f.shadow_lights.z != 0 ? screen_hit(o, mat3(f.world_to_view) * l, min(reach, 0.5), q, sp) : -1.0;
				if (seen < 0.0) {
					break;
				}
				wo = (f.view_to_world * vec4(q, 1.0)).xyz;
				wt = length(sp - q);
				wd = mat3(f.view_to_world) * ((sp - q) / max(wt, 1e-5));
			}
		}
		if (i < soft) {
			// The shared layer's blocker as the width of the penumbra it casts: its emissives differ in size and distance.
			if (pooled && blocker > 0.0) {
				float size = length(vec3(length(f.emit_x[e].xyz), length(f.emit_y[e].xyz), length(f.emit_z[e].xyz)));
				blocker = 2.0 * size * blocker / max(dist - blocker, 0.05 * dist);
			}
			imageStore(raw_img, ivec3(px, i), vec4(blocker, weight, 0.0, 0.0));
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
	// as far as the blockers nearby make the penumbra wide (a blocker near the surface casts a sharp edge), then blended
	// with last frame's, kept within what this frame's samples allow.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2DArray raw_tex; // PASS_SHADOW's samples
// and their weights summed over 7x7 pixels (PASS_SHADOW_PREFILTER): the lit ones', all, times the blocker's distance,
// squared
layout(set = 0, binding = 7) uniform sampler2DArray sums_tex;
layout(set = 0, binding = 10) uniform usampler2D guide_tex; // the pixels' depth and normal (pack_guide)
layout(r8, set = 0, binding = 3) uniform restrict image2DArray mask_img;
// Last frame's shadow and the linear depth it was for; the reference's: its lit samples and its samples.
layout(set = 0, binding = 4) uniform sampler2DArray prev_history;
layout(rg16f, set = 0, binding = 5) uniform restrict writeonly image2DArray history_img;
layout(set = 0, binding = 6) uniform sampler2D velocity_tex;
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D ambient_buffer; // the Shadow Mask debug view's
layout(push_constant, std430) uniform Params {
	// x: the layers whose history is their light's (a bit each), y: velocity_tex is valid, z: the frames the reference
	// summed so far (-1: off), w: history_length
	ivec4 history;
	ivec4 out_size; // xy: the GI buffer's size, z: the reference adds this frame's samples
}
pc;

const int SEARCH = 4;
const int TAPS = 16;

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
	vec4 nr = texelFetch(normal_tex, px, 0);
	bool show = int(f.misc.w) == 7;
	ivec2 shown = ivec2(vec2(px) * vec2(pc.out_size.xy) / vec2(f.sizes.xy));
	if (depth <= 0.0 || unlit_pixel(nr.w)) {
		for (int s = 0; s < soft; s++) {
			imageStore(mask_img, ivec3(px, s), vec4(1.0));
			imageStore(history_img, ivec3(px, s), vec4(1.0, 0.0, 0.0, 0.0));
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
	float spin = 6.2831853 * fract(ign(vec2(px) + vec2(5.0, 61.0)) + f.misc.x * 0.6180339887);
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
		// How far past the surface's horizon the light's centre can be with some of it still above, or for a sun as far
		// as Godot's light shading wraps around it (1 - the cosine of its angular size), further from 60 degrees on.
		float below = sun ? max(size / sqrt(1.0 + size * size), 2.0 * size * size / (1.0 + size * size)) : min(size / max(to_light, 1e-4), 1.0);
		float result = pooled || nl > -below ? 1.0 : 0.0;
		vec2 stored = vec2(result, -p.z);
		// Facing away from all of it, or out of its reach, a surface gets none of its light whatever the shadow.
		bool reaches = pooled || (nl > -below && (sun || to_light < lp.w));
		if (reaches && pc.history.z >= 0) {
			// The reference: this pixel's own samples summed over the frames, nothing borrowed from around.
			vec2 sum = kept && pc.history.z > 0 ? texelFetch(prev_history, ivec3(px, s), 0).rg : vec2(0.0);
			if (pc.out_size.z != 0 || pc.history.z == 0 || !kept) {
				sum += vec2(own.x == 0.0 ? 1.0 : 0.0, 1.0) * own.y;
			}
			result = sum.y > 0.0 ? sum.x / sum.y : 1.0;
			stored = sum;
		} else if (reaches) {
			// Last frame's at the same surface: its four texels around pp, each only if it held this surface.
			float was = -1.0;
			if (kept && on_screen(pp)) {
				vec2 tc = pp - 0.5;
				ivec2 base = ivec2(floor(tc));
				vec2 fr = tc - vec2(base);
				// All four read before any is tested: one wait rather than four (likewise below).
				vec2 h[4];
				for (int k = 0; k < 4; k++) {
					h[k] = texelFetch(prev_history, ivec3(clamp(base + ivec2(k & 1, k >> 1), ivec2(0), f.sizes.xy - 1), s), 0).rg;
				}
				float held = 0.0;
				float taken = 0.0;
				for (int k = 0; k < 4; k++) {
					ivec2 o = ivec2(k & 1, k >> 1);
					ivec2 t = base + o;
					if (any(lessThan(t, ivec2(0))) || any(greaterThanEqual(t, f.sizes.xy)) || abs(h[k].y - expected) >= 0.05 * expected) {
						continue;
					}
					float w = (o.x == 1 ? fr.x : 1.0 - fr.x) * (o.y == 1 ? fr.y : 1.0 - fr.y);
					held += h[k].x * w;
					taken += w;
				}
				was = taken > 0.05 ? held / taken : -1.0;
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
			// Lit all around, or blocked all around, as it was last frame: no penumbra here to average.
			bool settled = (found <= 0.0 && lit > 0.0 && (was < 0.0 || was > 0.999)) || (lit <= 0.0 && found > 0.0 && was < 0.001);
			if (settled) {
				sum = found == 0.0 ? 1.0 : 0.0;
				weight = 1.0;
			} else {
				// Averaged over an eighth of the penumbra's width: wider rounds off its sharp inner edge. At least two
				// pixels each way, stretched or not: closer, the taps share them.
				radius = min(found > 0.0 ? 0.125 * (pooled ? t_sum / found : penumbra_width(t_sum / found, size, sun, to_light)) : 0.0, 32.0 * pixel);
				vec3 reach_along = along_v * max(radius * stretch, 2.0 * pixel);
				vec3 reach_side = side_v * max(radius, 2.0 * pixel);
				area = 3.14159265 * (max(radius * stretch, 2.0 * pixel) / pixel + 3.5) * (max(radius, 2.0 * pixel) / pixel + 3.5);
				// About as many taps as their 7x7 pixels fit side by side in the area, this pixel's among them: more would
				// share them.
				int tap_count = clamp(int(area / 49.0) - 1, 0, TAPS);
				for (int k0 = 0; k0 < tap_count; k0 += 4) {
					ivec2 qi[4];
					bool tap_on[4];
					uint g[4];
					vec4 q[4];
					for (int j = 0; j < 4; j++) {
						int k = k0 + j;
						float a = spin + float(k) * 2.3999632;
						float u = sqrt((float(k) + 0.5) / float(tap_count));
						vec2 qp = pixel_from_view(p + (reach_along * cos(a) + reach_side * sin(a)) * u, f.proj_info);
						tap_on[j] = k < tap_count && on_screen(qp);
						qi[j] = clamp(ivec2(qp), ivec2(0), f.sizes.xy - 1);
						g[j] = texelFetch(guide_tex, qi[j], 0).r;
						q[j] = texelFetch(sums_tex, ivec3(qi[j], s), 0);
					}
					for (int j = 0; j < 4; j++) {
						float qz = unpackHalf2x16(g[j]).x;
						vec3 qs = view_from_linear(vec2(qi[j]), qz, f.proj_info);
						// On this surface: near its plane (a curved one leaves it a little further out), facing the same way.
						if (tap_on[j] && qz > 0.0 && abs(dot(n, qs - p)) <= 0.003 * -p.z + 0.05 * length(qs - p) && dot(guide_normal(g[j]), n) >= 0.8) {
							sum += q[j].x;
							weight += q[j].y;
							weight2 += q[j].w;
							taps += 1.0;
						}
					}
				}
			}
			if (weight <= 0.0) {
				// No sample here this frame (the light at a grazing angle): last frame's stands.
				result = was >= 0.0 ? was : 1.0;
			} else {
				float now = sum / weight;
				result = now;
				if (was >= 0.0) {
					// Within what this frame's samples allow (all but certainly: a tighter bound pulls the history toward
					// their noise; all lit by chance still allows a little shadow): a shadow that moved off leaves no
					// trail where they're all lit. The taps' 7x7 pixels overlap where they're close together. That bound
					// lets it keep twice the GI's frames without lagging further behind a moving shadow.
					float samples = settled ? max(found + lit, 1.0) : weight * weight / max(weight2, 1e-6) * min(1.0, area / (49.0 * taps));
					float spread = 3.0 * sqrt((now * (1.0 - now) + 1.0 / samples) / samples);
					result = mix(clamp(was, now - spread, now + spread), now, 1.0 / float(max(2 * pc.history.w, 1)));
				}
			}
			stored = vec2(result, -p.z);
		}
		imageStore(mask_img, ivec3(px, s), vec4(result));
		imageStore(history_img, ivec3(px, s), vec4(stored, 0.0, 0.0));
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
	// PASS_GUIDE: the long history made to follow the short one where the light changed: around the texel (on the same
	// surface) their means differ by more than the short one's noise explains, and it moves by the difference. While the
	// light holds, the long one averages on; when it changes, the short one leaves it behind within its frames and drags
	// it along. Also stores the spatial filter's guide: the texel's depth, view-space normal and reach.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(push_constant, std430) uniform Params {
	vec4 reach; // x: the filter's reach per meter of hit distance, y: 1 with a history
}
pc;
layout(set = 0, binding = 0) uniform sampler2D fast_tex;
layout(set = 0, binding = 1) uniform sampler2D slow_tex; // the long history as PASS_TEMPORAL left it
layout(set = 0, binding = 2) uniform sampler2D accum_depth_tex;
layout(set = 0, binding = 6) uniform sampler2D info_tex; // x: frames of history, y: mean inverse hit distance
layout(rgba32f, set = 0, binding = 4) uniform restrict writeonly image2D slow_img;
layout(rgba16f, set = 0, binding = 5) uniform restrict writeonly image2D guide_img;

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.zw))) {
		return;
	}
	vec2 zn = texelFetch(accum_depth_tex, px, 0).rg;
	vec4 own = texelFetch(slow_tex, px, 0);
	if (zn.x <= 0.0 || zn.y < 1.0) {
		imageStore(guide_img, px, vec4(0.0));
		imageStore(slow_img, px, own);
		return;
	}
	vec3 n = unpack_normal(zn.y);
	// A young history (just uncovered) is noisier: it borrows from further. More rays leave less noise: the reach
	// shrinks with its square root (set for 4 rays).
	vec2 info = texelFetch(info_tex, px, 0).rg;
	float reach = pc.reach.x * min(1.0 / max(info.y, 0.02), 50.0) * (info.x < 4.0 ? 1.5 : 1.0) * min(1.0, sqrt(4.0 / clamp(f.cache.w, 1.0, 128.0)));
	imageStore(guide_img, px, vec4(zn.x, oct_encode(mat3(f.world_to_view) * n), reach));
	// No history (history_length 0): nothing to follow.
	if (pc.reach.y == 0.0) {
		imageStore(slow_img, px, own);
		return;
	}
	const float K = 3.0; // standard errors of the short one's mean
	vec4 fast_sum = vec4(0.0);
	vec4 fast_squares = vec4(0.0);
	vec4 slow_sum = vec4(0.0);
	float count = 0.0;
	for (int k = 0; k < 25; k++) {
		ivec2 q = px + ivec2(k % 5 - 2, k / 5 - 2);
		if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, f.sizes.zw))) {
			continue;
		}
		vec2 zq = texelFetch(accum_depth_tex, q, 0).rg;
		if (zq.x <= 0.0 || zq.y < 1.0 || abs(zq.x - zn.x) >= 0.05 * zn.x || dot(unpack_normal(zq.y), n) < 0.9) {
			continue;
		}
		vec4 c = texelFetch(fast_tex, q, 0);
		fast_sum += c;
		fast_squares += c * c;
		slow_sum += texelFetch(slow_tex, q, 0);
		count += 1.0;
	}
	vec4 fast_mean = fast_sum / count;
	vec4 spread = sqrt(max(fast_squares / count - fast_mean * fast_mean, vec4(0.0)));
	vec4 noise = K * spread / sqrt(count);
	noise = max(noise, 0.05 * fast_mean);
	vec4 gap = fast_mean - slow_sum / count;
	vec4 followed = clamp(own, fast_mean - noise, fast_mean + noise);
	// And no further from its neighbors than their own spread: a lone bright texel, which the long history would hold.
	followed = clamp(followed, fast_mean - 2.0 * spread, fast_mean + 2.0 * spread);
	imageStore(slow_img, px, max(followed, vec4(0.0)));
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

const int G = 16; // the group's side (wider shares more of the 3 pixels around)
const int SIDE = G + 6; // its pixels and 3 around
const int LOADS = (SIDE * SIDE + G * G - 1) / (G * G); // the pixels each thread reads

shared float s_z[SIDE][SIDE]; // linear depth (0: no lit surface: the sky, unlit)
shared uint s_n[SIDE][SIDE]; // view-space normal, 10 bits an axis
shared uint s_raw[SIDE][SIDE]; // this light's sample (half floats)
shared vec4 s_row[SIDE][G]; // and summed along the row
// Bit k: pixels k and k + 1 lie on one surface; along the rows, then down the G middle columns.
shared uint s_joined[SIDE + G];

uint pack_unit(vec3 n) {
	uvec3 q = uvec3(round(clamp(n * 0.5 + 0.5, 0.0, 1.0) * 1023.0));
	return q.x | (q.y << 10u) | (q.z << 20u);
}

vec3 unpack_unit(uint v) {
	return vec3(uvec3(v, v >> 10u, v >> 20u) & 1023u) / 511.5 - 1.0;
}

// Whether the pixel at l + step lies on the surface at l (as the filter's taps must): near its plane, facing the same way.
bool joined(ivec2 l, ivec2 step) {
	ivec2 o = l + step;
	float z = s_z[l.y][l.x];
	float zo = s_z[o.y][o.x];
	if (z <= 0.0 || zo <= 0.0) {
		return false;
	}
	vec3 n = unpack_unit(s_n[l.y][l.x]);
	vec2 at = vec2(ivec2(gl_WorkGroupID.xy) * G - 3 + l);
	vec3 d = view_from_linear(at + vec2(step), zo, f.proj_info) - view_from_linear(at, z, f.proj_info);
	return abs(dot(n, d)) <= 0.003 * z + 0.05 * (abs(f.proj_info.x) * z + abs(zo - z)) && dot(unpack_unit(s_n[o.y][o.x]), n) >= 0.8;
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
	barrier();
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
	uint row_same[2];
	for (int e = 0; e < 2; e++) {
		int k = li + G * G * e;
		row_same[e] = k < SIDE * G ? run(s_joined[k / G], k % G + 3) : 0u;
	}
	ivec2 lp = ivec2(gl_LocalInvocationID.xy) + 3;
	uint col_same = run(s_joined[SIDE + lp.x - 3], lp.y);
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (all(lessThan(px, f.sizes.xy))) {
		imageStore(guide_img, px, uvec4(pack_guide(s_z[lp.y][lp.x], unpack_unit(s_n[lp.y][lp.x]))));
	}
	for (int s = 0; s < soft; s++) {
		barrier();
		for (int e = 0; e < LOADS; e++) {
			int k = li + G * G * e;
			if (k < SIDE * SIDE) {
				s_raw[k / SIDE][k % SIDE] = packHalf2x16(r[e]);
			}
		}
		barrier();
		// The next light's, read while this one's are summed.
		if (s + 1 < soft) {
			for (int e = 0; e < LOADS; e++) {
				r[e] = texelFetch(raw_tex, ivec3(at[e], s + 1), 0).rg;
			}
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
	// PASS_PT_TRACE (gi_mode 1, fast path tracing): a pixel of each tile of update_fraction pixels, path traced from its
	// surface with rays_per_texel rays against the collision shapes (the tile's pixels take turns, one a frame). A hit's
	// light is read as the trace pass's world hits read it (last frame's image where it shows, else the radiance cache).
	// A ray in four, by chance, goes to a cell of the bright list. The rays leave the emissives' glow out: their direct
	// light is the traced shadows' (PASS_SHADOW's shared layer). A hit off screen closer than its cell is across traces
	// its own direct light, taking only the bounce from the cells. nee_out's alpha: how near what the rays hit is, for the
	// filter's reach.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2D color_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D light_out; // premultiplied, the share that hit
layout(r8, set = 0, binding = 18) uniform restrict writeonly image2D age_out; // as PASS_PT_HOLD's
layout(rgba16f, set = 0, binding = 19) uniform restrict writeonly image2D nee_out; // as PASS_PT_HOLD's
layout(set = 0, binding = 21) uniform sampler2D velocity_tex;
layout(push_constant, std430) uniform Params {
	ivec4 pt; // x: the view's frame count, y: update_fraction, z: velocity_tex is valid, w: there is history
	ivec4 tile; // xy: the tile's size, zw: the pixel in each tile traced this frame
}
pc;
#define SCREEN_VELOCITY (pc.pt.z != 0)
#define SHORT_HITS
#define CELLS_FOLLOW_HITS
@SCREEN@
@WORLD@
@BRIGHT@

uint rng_state;
float rng() {
	rng_state = hash_u(rng_state);
	return float(rng_state >> 8) / 16777216.0;
}

@BRIGHT_SAMPLE@

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy) * pc.tile.xy + pc.tile.zw;
	if (any(greaterThanEqual(px, f.sizes.zw))) {
		return;
	}
	ivec2 fp = frame_pixel(px, f.sizes.zw);
	float depth = texelFetch(depth_tex, fp, 0).r;
	vec4 light = vec4(0.0);
	bool glow = false;
	float inv_dist = 0.0; // the rays' mean 1 / hit distance (a miss: 0), for the filter's reach
	if (depth > 0.0) {
		vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
		vec3 n = normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0);
		vec3 xn = normalize(mat3(f.view_to_world) * n);
		vec3 x = (f.view_to_world * vec4(ray_start(p, n), 1.0)).xyz;
		if (f.counts.x > 0 && !probe_overrides((f.view_to_world * vec4(p, 1.0)).xyz, 1)) {
			// The frame the light sources change, every pixel traces (the held ones hold the old light), with the
			// tile's share of the rays, and reads nothing from last frame's image.
			stale_image = light_restart();
			glow_sampled = true;
			const int RAYS = clamp(int(f.cache.w) / (light_restart() ? max(pc.pt.y, 1) : 1), 1, 128);
			int own = int(f.reflect.z) > 0 ? emissive_at(x) : -1; // the emissive this pixel lies on
			mat2x3 tb = across(xn);
			// The cosine rays' two angles step along an R2 sequence by the pixel's turn and ray, from an offset per pixel:
			// in each 4x4 block, a cell each of the 4x4 grid over the angles (jittered, the block's grid shifted), so at
			// every step the block's rays cover the hemisphere evenly, as do each 2x2 of it and the pixels a frame traces.
			const uint CELL[16] = uint[](0u, 6u, 7u, 1u, 9u, 15u, 14u, 8u, 10u, 12u, 13u, 11u, 3u, 5u, 4u, 2u);
			uint pixel_hash = hash_u(uint(px.x) | (uint(px.y) << 16u));
			uint block_hash = hash_u(uint(px.x >> 2) | (uint(px.y >> 2) << 16u) | 0x80008000u);
			uint cell = CELL[(px.y & 3) * 4 + (px.x & 3)];
			vec2 jitter = vec2(float(hash_u(pixel_hash ^ 0x68e31da4u) & 0xffffu), float(hash_u(pixel_hash ^ 0xb5297a4du) & 0xffffu)) / 65536.0;
			vec2 shift = vec2(float(block_hash & 0xffffu), float(block_hash >> 16u)) / 65536.0;
			vec2 noise = fract(shift + (vec2(float(cell & 3u), float(cell >> 2u)) + jitter) * 0.25);
			rng_state = pixel_hash ^ hash_u(uint(pc.pt.x) + 0x632be5abu);
			float bright_share = bright.count > 0u && bright.total > 0.0 && f.cache.z != 0u ? 0.25 : 0.0;
			uint turn = uint(pc.pt.x / max(pc.pt.y, 1)) % 4096u;
			uint bright_phase = (pixel_hash >> 8u) & 3u; // which of the pixel's rays go to the bright list: every fourth
			float shorts = 0.0;
			vec3 short_pos = vec3(0.0);
			vec3 short_n = vec3(0.0);
			vec3 short_weight = vec3(0.0);
			for (int r = 0; r < RAYS; r++) {
				float index = float(turn) * float(RAYS) + float(r);
				float u = fract(noise.x + index * 0.7548776662);
				float phi = 6.2831853 * fract(noise.y + index * 0.5698402910);
				vec3 dir = normalize(tb[0] * (sqrt(u) * cos(phi)) + tb[1] * (sqrt(u) * sin(phi)) + xn * sqrt(max(0.0, 1.0 - u)));
				int bright_slot = -1;
				if (bright_share > 0.0 && (bright_phase + turn * uint(RAYS) + uint(r)) % 4u == 0u && (!bright_sample(x, dir, bright_slot) || dot(dir, xn) <= 0.0)) {
					continue; // found nothing
				}
				float t = f.ambient.w;
				vec3 hn;
				int hit = trace_from(x, dir, t, hn, own);
				if (hit < 0) {
					continue; // Godot's ambient light takes the misses' share
				}
				vec3 h = x + dir * t;
				inv_dist += 1.0 / max(t, 0.05);
				float w = ray_weight(x, dir, xn, 0u, 0.0, bright_share, h, hn, bright_slot);
				if (w > 0.0) {
					short_hit = t < 0.25 * float(1u << cache_level(h));
					short_lit = false;
					vec3 seen = world_light(h, hn, hit, depth_tex, color_tex, true, false, false);
					glow = glow || (hit_glow && seen != vec3(0.0));
					if (short_lit) {
						// One of them, by chance, takes the emissives' and the sky's light below for all.
						shorts += 1.0;
						if (rng() * shorts < 1.0) {
							short_pos = h;
							short_n = hn;
							short_weight = short_albedo * w;
						}
					}
					light += vec4(seen * w, w);
				}
			}
			light /= float(RAYS);
			inv_dist /= float(RAYS);
			// For a short hit, as a bounce: the emissives' light (all of them, lit as lights too: no shading of Godot's
			// there) and the sky's, a ray each. One shadow ray site: a second would grow the pass past what it can afford.
			int emissives = int(f.reflect.z);
			for (int k = 1; k < (shorts > 0.0 ? 3 : 1); k++) {
				vec3 at = short_pos;
				vec3 an = short_n;
				vec3 o;
				vec3 d;
				float reach;
				vec3 carried;
				if (k == 1) {
					if (emissives <= 0) {
						continue;
					}
					int i;
					vec3 l;
					float dist;
					carried = emissive_candidate(at, an, vec2(rng(), rng()), rng(), 0, emissives, i, l, dist);
					if (dist <= 0.0) {
						continue;
					}
					// As emissive_blocked.
					reach = min(dist - 0.05, emissive_entry(at, l, f.emit_center[i].xyz, f.emit_x[i].xyz, f.emit_y[i].xyz, f.emit_z[i].xyz, 0.05) - 0.01);
					o = at + an * 0.03 + l * reach;
					d = -l;
				} else {
					mat2x3 sb = across(an);
					float u = rng();
					float phi = 6.2831853 * rng();
					d = normalize(sb[0] * (sqrt(u) * cos(phi)) + sb[1] * (sqrt(u) * sin(phi)) + an * sqrt(max(0.0, 1.0 - u)));
					o = at + an * 0.02;
					reach = scene_exit(o, d);
					if (reach > f.ambient.w) {
						continue;
					}
					carried = background_light(d);
					// From the sky's side, as the emissives'.
					o += d * reach;
					d = -d;
				}
				if (reach > 0.0 && !blocked(o, d, reach)) {
					light.rgb += (k == 1 ? emissive_clamped(carried) : carried) * short_weight * (shorts / float(RAYS));
				}
			}
			if (any(isnan(light)) || any(isinf(light))) {
				light = vec4(0.0);
			}
		}
	}
	imageStore(light_out, px, light);
	imageStore(nee_out, px, vec4(0.0, 0.0, 0.0, inv_dist));
	imageStore(age_out, px, vec4(glow ? 128.0 / 255.0 : 0.0));
}
)",
	// PASS_CAP: each texel's light at most CAP_TIMES the median of its 8 neighbors on its surface (or a quarter of their
	// mean, if more): a texel whose rays found a small bright spot can't flash out of what's around it, also where most
	// around found little and a few found a lot (whose spread would let it through), while ordinary noise passes. Also
	// PT's pixels, by their light per hit, except those whose rays saw an emitter's glow; and their guide for the spatial
	// filter (PASS_ATROUS) written.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(set = 0, binding = 2) uniform sampler2D light_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D light_out;
layout(set = 0, binding = 4) uniform sampler2D age_tex; // PT's (pc.cap.x != 0): 128 and up, the light took an emitter's glow
layout(set = 0, binding = 5) uniform sampler2D nee_tex; // PT's: a, the rays' mean 1 / hit distance
layout(rgba16f, set = 0, binding = 6) uniform restrict writeonly image2D guide_out; // PT's: as PASS_GUIDE's
layout(push_constant, std430) uniform Params {
	ivec4 cap; // x: PT's pixels (age_tex is theirs), y: PT's filter reach per meter of hit distance, in thousandths
}
pc;

const vec3 LUM = vec3(0.2126, 0.7152, 0.0722);

// What a texel's light is compared by. PT's: what its rays brought back per hit (-1: none hit), so a pixel whose few
// hits are all its light (most of its rays left the scene) isn't taken for a bright spot.
float brightness(vec4 c) {
	if (pc.cap.x == 0) {
		return dot(c.rgb, LUM);
	}
	return c.a > 1e-3 ? dot(c.rgb, LUM) / c.a : -1.0;
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, f.sizes.zw))) {
		return;
	}
	vec4 light = texelFetch(light_tex, px, 0);
	ivec2 fp = frame_pixel(px, f.sizes.zw);
	float depth = texelFetch(depth_tex, fp, 0).r;
	// An emitter seen straight is light, however few of the pixels around saw it (a penumbra); only a bounce is capped.
	float age = pc.cap.x != 0 ? round(texelFetch(age_tex, px, 0).r * 255.0) : 0.0;
	bool test = depth > 0.0 && (age < 128.0 || age >= 255.0);
	if (test && pc.cap.x != 0) {
		// PT's full-size pixels: most aren't above three times the mean around, and skip the surface tests.
		float around = 0.0;
		float lit = 0.0;
		for (int k = 0; k < 9; k++) {
			float y = k == 4 ? -1.0 : brightness(texelFetch(light_tex, clamp(px + ivec2(k % 3 - 1, k / 3 - 1), ivec2(0), f.sizes.zw - 1), 0));
			around += max(y, 0.0);
			lit += y >= 0.0 ? 1.0 : 0.0;
		}
		test = brightness(light) > 3.0 * around / max(lit, 1.0);
	}
	if (test) {
		// PT's pixels are single samples, wider apart than ReSTIR's reused texels: a looser cap keeps their light.
		const float CAP_TIMES = pc.cap.x != 0 ? 8.0 : 4.0;
		vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
		vec3 n = normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0);
		float tolerance = 0.02 + 0.01 * -p.z;
		float around[8]; // the neighbors' luminance, sorted as they come
		int count = 0;
		float sum = 0.0;
		float sum2 = 0.0;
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
			vec3 qn = normalize(texelFetch(normal_tex, qp, 0).xyz * 2.0 - 1.0);
			float y = brightness(texelFetch(light_tex, q, 0));
			if (abs(dot(n, qv - p)) < tolerance && dot(n, qn) > 0.9 && y >= 0.0) {
				int at = count;
				while (at > 0 && around[at - 1] > y) {
					around[at] = around[at - 1];
					at--;
				}
				around[at] = y;
				count++;
				sum += y;
				sum2 += y * y;
			}
		}
		if (count >= 3) {
			float cap = CAP_TIMES * max(around[(count - 1) / 2], 0.25 * sum / float(count));
			float own = brightness(light);
			if (own > cap) {
				light.rgb *= cap / own;
			}
		}
	}
	if (pc.cap.x != 0) {
		vec4 nee = texelFetch(nee_tex, px, 0);
		// The filter's guide, as PASS_GUIDE's; a pixel without light yet has reach -1 (-0 when the reach is 0 wouldn't
		// read as negative).
		vec3 gp = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
		vec3 gn = normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0);
		float reach = float(pc.cap.y) / 1000.0 * min(1.0 / max(nee.a, 0.02), 50.0);
		imageStore(guide_out, px, depth > 0.0 ? vec4(-gp.z, oct_encode(gn), age >= 255.0 ? -1.0 : reach) : vec4(0.0));
	}
	imageStore(light_out, px, light);
}
)",
	// PASS_PT_HOLD (gi_mode 1): each pixel not traced this frame keeps the light of a recent trace, from where its surface
	// was last frame (a moving body's by the motion vectors), under update_fraction frames old; with none (a surface just
	// uncovered), it has none and the spatial filter fills it from around.
	R"(
#[compute]
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
@COMMON@
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D normal_tex;
layout(rgba16f, set = 0, binding = 3) uniform restrict writeonly image2D light_out;
layout(rg32f, set = 0, binding = 4) uniform restrict writeonly image2D surface_out; // linear depth (0: none), normal (packed)
layout(r8, set = 0, binding = 5) uniform restrict writeonly image2D age_out; // frames since traced / 255 (1: no light), +128 with an emitter's glow
layout(rgba16f, set = 0, binding = 6) uniform restrict writeonly image2D nee_out; // a: the rays' mean 1 / hit distance
layout(set = 0, binding = 7) uniform sampler2D prev_light;
layout(set = 0, binding = 11) uniform sampler2D prev_nee;
layout(set = 0, binding = 8) uniform sampler2D prev_surface;
layout(set = 0, binding = 10) uniform sampler2D prev_age;
layout(set = 0, binding = 12) uniform sampler2D velocity_tex;
layout(push_constant, std430) uniform Params {
	ivec4 pt; // as PASS_PT_TRACE's
	ivec4 tile;
}
pc;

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
		if (!traced) {
			imageStore(light_out, px, vec4(0.0));
			imageStore(nee_out, px, vec4(0.0));
			imageStore(age_out, px, vec4(1.0));
		}
		return;
	}
	vec3 p = view_from_pixel(vec2(fp), depth, f.proj_info, f.clip.x, f.clip.y);
	vec3 n = normalize(texelFetch(normal_tex, fp, 0).xyz * 2.0 - 1.0);
	vec3 surface = (f.view_to_world * vec4(p, 1.0)).xyz;
	vec3 xn = normalize(mat3(f.view_to_world) * n);
	imageStore(surface_out, px, vec4(-p.z, pack_normal(xn), 0.0, 0.0));
	if (traced) {
		return;
	}
	vec4 light = vec4(0.0);
	vec4 nee = vec4(0.0);
	float age = 255.0;
	float glow = 0.0;
	if (pc.pt.w != 0) {
		float expected;
		vec2 pp = prev_pixel(p, expected);
		if (pc.pt.z != 0) {
			pp = vec2(fp) + 0.5 + texelFetch(velocity_tex, fp, 0).xy * vec2(f.sizes.xy); // moving bodies too
		}
		if (on_screen(pp)) {
			// The nearest of the four pixels around where it was that held this surface and a light young enough to keep.
			// One of the four was traced last frame: the nearest alone, carried a pixel a frame by the motion, can miss its
			// tile's turn every frame and age out (half the pixels, moving an odd number of rows a frame).
			vec2 tc = vec2(px) + (pp - vec2(fp) - 0.5) * vec2(f.sizes.zw) / vec2(f.sizes.xy);
			ivec2 base = ivec2(floor(tc));
			vec2 fr = tc - vec2(base);
			float nearest = -1.0;
			for (int k = 0; k < 4; k++) {
				ivec2 o = ivec2(k & 1, k >> 1);
				ivec2 t = base + o;
				float w = (o.x == 1 ? fr.x : 1.0 - fr.x) * (o.y == 1 ? fr.y : 1.0 - fr.y);
				if (w <= nearest || any(lessThan(t, ivec2(0))) || any(greaterThanEqual(t, f.sizes.zw))) {
					continue;
				}
				float was = round(texelFetch(prev_age, t, 0).r * 255.0);
				vec2 dn = texelFetch(prev_surface, t, 0).rg;
				if (was >= 255.0 || mod(was, 128.0) + 1.0 >= float(max(pc.pt.y, 1)) || dn.y < 1.0 || dot(unpack_normal(dn.y), xn) < 0.9 || !on_history_plane(t, dn.x, surface, xn)) {
					continue;
				}
				nearest = w;
				light = texelFetch(prev_light, t, 0);
				nee = texelFetch(prev_nee, t, 0);
				glow = was >= 128.0 ? 128.0 : 0.0;
				age = was - glow + 1.0;
			}
		}
	}
	imageStore(light_out, px, light);
	imageStore(nee_out, px, nee);
	imageStore(age_out, px, vec4((age + glow) / 255.0));
}
)"
};

const char *PASS_NAMES[19] = { "trace", "temporal", "atrous", "reflect", "reflect temporal", "cache", "resolve", "reflect filter", "restir spatial", "reference", "shadow", "shadow filter", "guide", "shadow prefilter", "bright", "pt trace", "cap", "pt hold", "retrace" };

struct FrameData {
	float view_to_world[16];
	float world_to_view[16];
	float world_to_prev_view[16];
	float proj_info[4];
	float prev_proj_info[4];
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
	int32_t debug_ray[4];
	float shadow_light_pos[8][4];
	float shadow_light_dir[8][4];
	float shadow_light_size[2][4];
	int32_t shadow_lights[4];
	float light_size[5][4];
	float mover_lo[8][4];
	float mover_hi[8][4];
	int32_t movers[4];
	float nee[4];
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

void projection_info(const Projection &p_projection, const Size2i &p_size, float *r_info) {
	r_info[0] = -2.0f / (p_size.x * p_projection.columns[0][0]);
	r_info[1] = -2.0f / (p_size.y * p_projection.columns[1][1]);
	r_info[2] = (1.0f - p_projection.columns[2][0]) / p_projection.columns[0][0];
	r_info[3] = (1.0f + p_projection.columns[2][1]) / p_projection.columns[1][1];
}

} // namespace

void PhysXGIEffect::set_settings(const ObjectID &p_node, const Snapshot &p_snapshot) {
	MutexLock lock(mutex);
	settings[p_node] = p_snapshot;
}

uint64_t PhysXGIEffect::get_debug_rays(LocalVector<DebugRay> &r_rays) {
	MutexLock lock(mutex);
	r_rays = debug_rays;
	return debug_ray_serial;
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

void PhysXGIEffect::_read_debug_rays(RenderingDevice *p_rd, const Transform3D &p_cam) {
	const Vector<uint8_t> bytes = p_rd->buffer_get_data(debug_buffer);
	if (bytes.size() < 13 * 4 * (int)sizeof(float)) {
		return;
	}
	const float *v = reinterpret_cast<const float *>(bytes.ptr());
	const int count = CLAMP(int(v[12 * 4]), 0, 4);
	MutexLock lock(mutex);
	debug_rays.clear();
	for (int i = 0; i < count; i++) {
		const float *r = v + i * 12;
		DebugRay ray;
		ray.from = Vector3(r[0], r[1], r[2]);
		ray.kind = int(r[3] + 0.5f);
		ray.to = Vector3(r[4], r[5], r[6]);
		ray.light = Color(r[8], r[9], r[10]);
		debug_rays.push_back(ray);
	}
	debug_ray_serial++;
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
	PhysXCompositorEffects::uninstall(p_world, get_shared());
}

void PhysXGIEffect::install(World3D *p_world, Camera3D *p_camera) {
	ERR_FAIL_NULL(p_world);
	ERR_FAIL_COND(!worlds.has(p_world->get_instance_id()));
	PhysXCompositorEffects::install(p_world, p_camera, get_shared(), PhysXCompositorEffects::ORDER_GI);
}

Ref<PhysXGIEffect> PhysXGIEffect::get_shared() {
	if (shared_effect.is_null()) {
		shared_effect.instantiate();
	}
	return shared_effect;
}

void PhysXGIEffect::free_shared() {
	shared_effect.unref();
}

PhysXGIEffect::PhysXGIEffect() {
	set_effect_callback_type(EFFECT_CALLBACK_TYPE_PRE_OPAQUE);
	set_needs_normal_roughness(true);
	set_needs_motion_vectors(true);
	RenderingServer::get_singleton()->compositor_effect_set_callback(get_rid(), RSE::COMPOSITOR_EFFECT_CALLBACK_TYPE_PRE_OPAQUE, callable_mp(this, &PhysXGIEffect::_render));
}

PhysXGIEffect::~PhysXGIEffect() {
	// Freed on the render thread, wherever the last reference goes.
	godot_physx_run_on_render_thread([this]() {
		RenderingDevice *rd = RenderingServer::get_singleton() ? RenderingServer::get_singleton()->get_rendering_device() : nullptr;
		if (rd == nullptr) {
			return;
		}
		for (int i = 0; i < PASS_COUNT; i++) {
			for (RID r : { pipelines[i], shaders[i], mesh_walk_pipelines[i], mesh_walk_shaders[i] }) {
				if (r.is_valid()) {
					rd->free_rid(r);
				}
			}
		}
		for (RID r : { linear_sampler, mip_sampler, nearest_sampler, data_buffer, primitive_buffer, node_buffer, cache_keys, cache_cells, bright_cells, geometry_buffer, debug_buffer, stats_buffer }) {
			if (r.is_valid()) {
				rd->free_rid(r);
			}
		}
	});
}

bool PhysXGIEffect::_ensure(RenderingDevice *p_rd) {
	if (shaders[PASS_RESOLVE].is_valid()) {
		return true;
	}
	if (failed) {
		return false;
	}
	failed = true;
	for (int i = 0; i < PASS_COUNT; i++) {
		// The tracing passes twice: walking the shapes alone, and the shapes and the meshes in one loop.
		const bool traces = i == PASS_TRACE || i == PASS_RETRACE || i == PASS_REFLECT || i == PASS_CACHE || i == PASS_RESTIR_SPATIAL || i == PASS_REFERENCE || i == PASS_SHADOW || i == PASS_PT_TRACE;
		for (int variant = 0; variant < (traces ? 2 : 1); variant++) {
			Ref<RDShaderFile> file;
			file.instantiate();
			// The sky's radiance map is an array (a layer per roughness) or one texture (a mip per roughness), as the
			// project sets it for Godot's own shaders.
			String defines = RendererSceneRenderRD::get_singleton()->is_using_radiance_octmap_array() ? "#define SKY_OCTMAP_ARRAY\n" : "";
			if (variant == 1) {
				defines += "#define MESH_WALK\n";
			}
			// PASS_RETRACE: the trace shader, only re-tracing the hits kept last frame.
			if (i == PASS_RETRACE) {
				defines += "#define RETRACE\n";
			}
			const String source = String(SHADERS[i == PASS_RETRACE ? PASS_TRACE : i]).replace("@WORLD@", WORLD).replace("@COMMON@", defines + COMMON).replace("@RESTIR@", RESTIR).replace("@BRIGHT@", BRIGHT).replace("@BRIGHT_SAMPLE@", BRIGHT_SAMPLE).replace("@SCREEN@", SCREEN);
			ERR_FAIL_COND_V_MSG(file->parse_versions_from_text(source) != OK, false, vformat("PhysXGI: %s shader failed to parse.", PASS_NAMES[i]));
			Ref<RDShaderSPIRV> spirv = file->get_spirv();
			ERR_FAIL_COND_V(spirv.is_null(), false);
			const String err = spirv->get_stage_compile_error(RD::SHADER_STAGE_COMPUTE);
			ERR_FAIL_COND_V_MSG(!err.is_empty(), false, vformat("PhysXGI: %s shader: %s", PASS_NAMES[i], err));
			RID &shader = variant == 1 ? mesh_walk_shaders[i] : shaders[i];
			RID &pipeline = variant == 1 ? mesh_walk_pipelines[i] : pipelines[i];
			shader = p_rd->shader_create_from_spirv(file->get_spirv_stages());
			ERR_FAIL_COND_V(!shader.is_valid(), false);
			pipeline = p_rd->compute_pipeline_create(shader);
			ERR_FAIL_COND_V(!pipeline.is_valid(), false);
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
	state.mip_filter = RD::SAMPLER_FILTER_NEAREST;
	state.mag_filter = RD::SAMPLER_FILTER_NEAREST;
	state.min_filter = RD::SAMPLER_FILTER_NEAREST;
	nearest_sampler = p_rd->sampler_create(state);
	data_buffer = p_rd->uniform_buffer_create(sizeof(FrameData));
	{
		Vector<uint8_t> zeros;
		zeros.resize(CACHE_SLOTS * sizeof(uint32_t));
		zeros.fill(0);
		cache_keys = p_rd->storage_buffer_create(zeros.size(), zeros);
		cache_cells = p_rd->storage_buffer_create(CACHE_SLOTS * 7 * 4 * sizeof(float));
		Vector<uint8_t> list;
		list.resize(4 * sizeof(uint32_t) + BRIGHT_MAX * 12 * sizeof(float));
		list.fill(0);
		bright_cells = p_rd->storage_buffer_create(list.size(), list);
	}
	if (debug_buffer.is_null()) {
		Vector<uint8_t> zeros;
		zeros.resize(13 * 4 * sizeof(float));
		zeros.fill(0);
		debug_buffer = p_rd->storage_buffer_create(zeros.size(), zeros);
	}
	if (stats_buffer.is_null()) {
		Vector<uint8_t> zeros;
		zeros.resize(STAT_COUNT * sizeof(uint32_t));
		zeros.fill(0);
		stats_buffer = p_rd->storage_buffer_create(zeros.size(), zeros);
	}
	failed = false;
	return true;
}

void PhysXGIView::free_data() {
	RenderingDevice *rd = RenderingDevice::get_singleton();
	if (rd == nullptr) {
		return;
	}
	for (RID *r : { &trace, &accum[0], &accum[1], &accum_depth[0], &accum_depth[1], &reservoir[0][0], &reservoir[0][1], &reservoir[1][0], &reservoir[1][1], &reservoir[2][0], &reservoir[2][1], &trace_rays, &light_change, &aim, &slow_raw, &accum_info[0], &accum_info[1], &slow[0], &slow[1], &filtered[0], &filtered[1], &guide, &reflect_trace, &reflect_accum[0], &reflect_accum[1], &reflect_depth[0], &reflect_depth[1], &reflect_filtered[0], &reflect_filtered[1], &unlit[0], &unlit[1], &reference_sum, &shadow_raw, &shadow_sums, &shadow_guide, &shadow_history[0], &shadow_history[1], &pt_age[0], &pt_age[1], &pt_nee[0], &pt_nee[1] }) {
		if (r->is_valid()) {
			rd->free_rid(*r);
			*r = RID();
		}
	}
	targets_for = Size2i();
	have_history = false;
	reference_samples = 0;
	shadow_layers = 0;
	shadow_layer_lights.clear();
}

void PhysXGIView::ensure(RenderingDevice *p_rd, const Size2i &p_frame, int p_texel_size, int p_gi_mode) {
	if (p_frame == targets_for && p_texel_size == texel_for && p_gi_mode == mode_for && filtered[0].is_valid()) {
		return;
	}
	free_data();
	targets_for = p_frame;
	texel_for = p_texel_size;
	mode_for = p_gi_mode;
	trace_size = Size2i(MAX(p_frame.x / p_texel_size, 1), MAX(p_frame.y / p_texel_size, 1));
	const bool pt = p_gi_mode == 1;
	RD::TextureFormat tf;
	tf.format = RD::DATA_FORMAT_R16G16B16A16_SFLOAT;
	// Copy-to, so they can be cleared below.
	tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
	tf.width = trace_size.x;
	tf.height = trace_size.y;
	for (int i = 0; i < 2; i++) {
		filtered[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	guide = p_rd->texture_create(tf, RD::TextureView());
	if (pt) {
		// Fast path tracing: each pixel's last traced light (accum), how old it is, and its surface (accum_depth).
		for (int i = 0; i < 2; i++) {
			accum[i] = p_rd->texture_create(tf, RD::TextureView());
			pt_nee[i] = p_rd->texture_create(tf, RD::TextureView());
		}
		tf.format = RD::DATA_FORMAT_R8_UNORM;
		for (int i = 0; i < 2; i++) {
			pt_age[i] = p_rd->texture_create(tf, RD::TextureView());
		}
	} else {
		trace = p_rd->texture_create(tf, RD::TextureView());
		trace_rays = p_rd->texture_create(tf, RD::TextureView());
		// The histories in full floats: each frame moves them by a twentieth of the way to the new rays, and in half floats a
		// step smaller than the format's spacing is lost (the store rounds it away). Near a hit fraction of 1, where the
		// spacing is 1/2048, a history stopped about 1% short of what its rays showed and never got there: the sky's share
		// of every surface that once saw it stayed (a room whose window shut kept glowing, a tunnel walked into from a sunlit
		// room kept the room's light).
		tf.format = RD::DATA_FORMAT_R32G32B32A32_SFLOAT;
		for (int i = 0; i < 2; i++) {
			accum[i] = p_rd->texture_create(tf, RD::TextureView());
			slow[i] = p_rd->texture_create(tf, RD::TextureView());
			accum_info[i] = p_rd->texture_create(tf, RD::TextureView());
			for (int j = 0; j < 3; j++) {
				reservoir[j][i] = p_rd->texture_create(tf, RD::TextureView());
			}
		}
		light_change = p_rd->texture_create(tf, RD::TextureView());
		aim = p_rd->texture_create(tf, RD::TextureView());
		slow_raw = p_rd->texture_create(tf, RD::TextureView());
	}
	// The history's depth, and its normal (packed): what a texel reads back must be the same surface.
	tf.format = RD::DATA_FORMAT_R32G32_SFLOAT;
	for (int i = 0; i < 2; i++) {
		accum_depth[i] = p_rd->texture_create(tf, RD::TextureView());
	}

	reflect_size = Size2i(MAX(p_frame.x / 2, 1), MAX(p_frame.y / 2, 1));
	tf.width = reflect_size.x;
	tf.height = reflect_size.y;
	tf.format = RD::DATA_FORMAT_R32_SFLOAT;
	for (int i = 0; i < 2; i++) {
		reflect_depth[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	tf.format = RD::DATA_FORMAT_R16G16B16A16_SFLOAT;
	reflect_trace = p_rd->texture_create(tf, RD::TextureView());
	for (int i = 0; i < 2; i++) {
		reflect_filtered[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	tf.format = RD::DATA_FORMAT_R32G32B32A32_SFLOAT; // a history: full floats, as above
	for (int i = 0; i < 2; i++) {
		reflect_accum[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	tf.format = RD::DATA_FORMAT_R8_UNORM;
	tf.width = p_frame.x;
	tf.height = p_frame.y;
	for (int i = 0; i < 2; i++) {
		unlit[i] = p_rd->texture_create(tf, RD::TextureView());
	}
	// A new texture's memory isn't cleared on every driver (Vulkan hands back what was there, D3D12 mostly zeros): start
	// them all black, so nothing a pass reads before it's been written (a neighbor, the other history) is garbage.
	for (const RID &r : { trace, accum[0], accum[1], accum_depth[0], accum_depth[1], reservoir[0][0], reservoir[0][1], reservoir[1][0], reservoir[1][1], reservoir[2][0], reservoir[2][1], trace_rays, light_change, aim, slow_raw, accum_info[0], accum_info[1], slow[0], slow[1], filtered[0], filtered[1], guide, reflect_trace, reflect_accum[0], reflect_accum[1], reflect_depth[0], reflect_depth[1], reflect_filtered[0], reflect_filtered[1], unlit[0], unlit[1], pt_age[0], pt_age[1], pt_nee[0], pt_nee[1] }) {
		if (r.is_valid()) {
			p_rd->texture_clear(r, Color(0, 0, 0, 0), 0, 1, 0, 1);
		}
	}
}

void PhysXGIEffect::_dispatch(RenderingDevice *p_rd, int p_pass, const Vector<RD::Uniform> &p_uniforms, const Size2i &p_size, const void *p_push, uint32_t p_push_size) {
	Vector<RD::Uniform> uniforms = p_uniforms;
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 9, data_buffer));
	const bool walk_meshes = mesh_walk && mesh_walk_pipelines[p_pass].is_valid();
	const RID set = p_rd->uniform_set_create(uniforms, walk_meshes ? mesh_walk_shaders[p_pass] : shaders[p_pass], 0);
	ERR_FAIL_COND(!set.is_valid());
	// GPU timestamps per pass (the visual profiler shows them).
	p_rd->capture_timestamp(String("PXTGI ") + PASS_NAMES[p_pass]);
	const RD::ComputeListID list = p_rd->compute_list_begin();
	p_rd->compute_list_bind_compute_pipeline(list, walk_meshes ? mesh_walk_pipelines[p_pass] : pipelines[p_pass]);
	p_rd->compute_list_bind_uniform_set(list, set, 0);
	if (p_push_size > 0) {
		p_rd->compute_list_set_push_constant(list, p_push, p_push_size);
	}
	p_rd->compute_list_dispatch(list, (p_size.x + 7) / 8, (p_size.y + 7) / 8, 1);
	p_rd->compute_list_end();
	p_rd->free_rid(set);
}

void PhysXGIEffect::_render(int p_callback_type, const RenderData *p_render_data) {
	Snapshot s;
	{
		MutexLock lock(mutex);
		if (settings.is_empty()) {
			return;
		}
		s = settings.begin()->value;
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
	// Godot's GI step makes the GI buffers on its first run after the render buffers are (re)made, which is after this:
	// left to it, they'd be made on a frame this didn't write them, and its own step is the do-nothing hook, so the
	// surfaces would read a new texture never written (on Vulkan whatever its memory held: a frame of colored noise each
	// time the viewport is resized). Made here instead, as Godot makes them, and written below; its step then keeps them.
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
	v.ensure(rd, size, s.gi_mode == 1 ? 1 : s.texel_size, s.gi_mode); // fast path tracing traces pixels
	// A camera cut (PXTGI3D::reset_history): this view starts over, and once for all views, the cache too if asked.
	if (v.history_serial != s.history_serial) {
		v.history_serial = s.history_serial;
		v.have_history = false;
	}
	// Switching modes: one's history means nothing to the other.
	if (v.gi_mode_for != s.gi_mode) {
		v.gi_mode_for = s.gi_mode;
		v.have_history = false;
	}
	if (history_serial != s.history_serial) {
		history_serial = s.history_serial;
		if (s.cache_reset && cache_keys.is_valid()) {
			rd->buffer_clear(cache_keys, 0, CACHE_SLOTS * sizeof(uint32_t));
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
	// jitter) applied, which the depth linearisation below doesn't expect.
	const RenderSceneDataRD *scene_rd = Object::cast_to<RenderSceneDataRD>(scene);
	ERR_FAIL_NULL(scene_rd);
	const Projection projection = scene_rd->cam_projection;
	if (v.have_history && (cam_transform != v.prev_cam_transform || projection != v.prev_projection)) {
		unsettle();
	}
	if (!v.have_history) {
		v.prev_cam_transform = cam_transform;
		v.prev_projection = projection;
	}
	FrameData data = {};
	RendererRD::MaterialStorage::store_transform(cam_transform, data.view_to_world);
	RendererRD::MaterialStorage::store_transform(cam_transform.affine_inverse(), data.world_to_view);
	RendererRD::MaterialStorage::store_transform(v.prev_cam_transform.affine_inverse(), data.world_to_prev_view);
	projection_info(projection, size, data.proj_info);
	projection_info(v.prev_projection, size, data.prev_proj_info);
	data.clip[0] = projection.get_z_near();
	data.clip[1] = projection.get_z_far();
	data.clip[2] = v.prev_projection.get_z_near();
	data.clip[3] = v.prev_projection.get_z_far();
	data.sizes[0] = size.x;
	data.sizes[1] = size.y;
	data.sizes[2] = v.trace_size.x;
	data.sizes[3] = v.trace_size.y;
	data.misc[0] = (float)(frame++ % 4096);
	data.misc[1] = s.max_distance;
	data.misc[2] = s.intensity;
	data.misc[3] = (float)s.debug;
	data.sun_direction[0] = s.sun_direction.x;
	data.sun_direction[1] = s.sun_direction.y;
	data.sun_direction[2] = s.sun_direction.z;
	data.sun_direction[3] = s.sun_color.get_luminance() > 0.0f ? 1.0f : 0.0f;
	// The camera's exposure, which Godot scales its lights and emission by (as the frame the screen rays read is).
	const float exposure = p_render_data->get_camera_attributes().is_valid() ? RSG::camera_attributes->camera_attributes_get_exposure_normalization_factor(p_render_data->get_camera_attributes()) : 1.0f;
	data.sun_color[0] = s.sun_color.r * exposure;
	data.sun_color[1] = s.sun_color.g * exposure;
	data.sun_color[2] = s.sun_color.b * exposure;
	data.sun_color[3] = exposure;
	// The ambient light every surface patch gets (the environment's ambient colour, when that's its source), and what a
	// ray that leaves the scene sees: the sky, or the background colour (as Godot draws them, exposure and nits included).
	RID sky_map;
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
	data.counts[1] = s.node_count;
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
	}
	data.light_size[4][0] = s.sun_wrap;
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
	}
	data.probes[0] = s.probe_count;
	if (s.debug_view == 3) {
		data.debug_ray[3] = 1;
		rd->buffer_clear(stats_buffer, 0, STAT_COUNT * sizeof(uint32_t));
	}
	if (s.debug_view == 1) {
		data.debug_ray[0] = CLAMP(int(s.debug_point.x * v.trace_size.x), 0, v.trace_size.x - 1);
		data.debug_ray[1] = CLAMP(int(s.debug_point.y * v.trace_size.y), 0, v.trace_size.y - 1);
		data.debug_ray[2] = 1;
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
	// Fast Path Tracing: the other emissives' direct light, sampled by every pixel each frame in a layer they share and
	// filtered as a soft light's; the resolve adds their exact light times it. The filter takes the light to be the
	// brightest of them (its size and place).
	data.nee[0] = -1.0f;
	if (s.gi_mode == 1 && s.emissive_count > emissive_lights) {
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
			return light_storage->light_get_type(base) == RSE::LIGHT_DIRECTIONAL ? Math::tan(Math::deg_to_rad(MIN(size, 90.0f)) * 0.5f) : size;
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
		data.shadow_lights[2] = s.contact_shadows ? 1 : 0;
		data.shadow_lights[3] = emissive_lights;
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
	if (s.node_count > node_capacity || node_buffer.is_null()) {
		if (node_buffer.is_valid()) {
			rd->free_rid(node_buffer);
		}
		node_capacity = MAX(s.node_count, 128);
		node_buffer = rd->storage_buffer_create(node_capacity * NODE_FLOATS * sizeof(float));
		primitives_uploaded = UINT64_MAX;
	}
	if ((send_primitives || primitives_uploaded == UINT64_MAX) && s.node_count > 0) {
		rd->buffer_update(node_buffer, 0, s.node_count * NODE_FLOATS * sizeof(float), s.nodes.ptr());
	}
	if (primitives_uploaded == UINT64_MAX) {
		primitives_uploaded = s.primitives_version;
	}
	// The geometry, and after it the traced meshes' part: the whole buffer made again when the geometry changes (or
	// the traced part's size does), else only the traced part rewritten when it changes (every frame they move).
	if (s.geometry_version != geometry_uploaded || geometry_buffer.is_null() || s.geometry.size() != geometry_static_floats || s.dynamic_geometry.size() != geometry_dynamic_floats) {
		if (geometry_buffer.is_valid()) {
			rd->free_rid(geometry_buffer);
		}
		Vector<uint8_t> bytes;
		bytes.resize(MAX(s.geometry.size() + s.dynamic_geometry.size(), 4) * sizeof(float));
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
	} else if (s.dynamic_version != dynamic_uploaded && s.dynamic_geometry.size() > 0) {
		rd->buffer_update(geometry_buffer, s.geometry.size() * sizeof(float), s.dynamic_geometry.size() * sizeof(float), s.dynamic_geometry.ptr());
		dynamic_uploaded = s.dynamic_version;
	}

	auto sampled = [&](int p_binding, const RID &p_sampler, const RID &p_texture) {
		return RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, p_binding, Vector<RID>({ p_sampler, p_texture }));
	};
	const int prev = v.current;
	v.current = 1 - v.current;

	if (s.multi_bounce && s.primitive_count > 0) {
		const int32_t screen[4] = { velocity.is_valid() ? 1 : 0, s.gi_mode == 1 ? 1 : 0, 0, 0 };
		_dispatch(rd, PASS_CACHE, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, node_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 26, bright_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), sampled(21, nearest_sampler, velocity.is_valid() ? velocity : depth), sampled(22, nearest_sampler, v.unlit[prev]) }, Size2i(CACHE_ROW, CACHE_SLOTS / CACHE_ROW), screen, sizeof(screen));
	}
	// The bright list summed (empty without the cache pass).
	_dispatch(rd, PASS_BRIGHT, { RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 26, bright_cells) }, Size2i(1, 1), nullptr, 0);
	RID light_in;
	if (s.gi_mode == 1) {
		// Fast path tracing: a pixel of each tile traced (PASS_PT_TRACE), the others keeping their last trace's light
		// (PASS_PT_HOLD, first), then the spatial filter.
		v.pt_frame = (v.pt_frame + 1) % (1 << 20);
		int32_t pt[8] = { (int32_t)v.pt_frame, s.update_fraction, velocity.is_valid() ? 1 : 0, v.have_history ? 1 : 0, 1, 1, 0, 0 };
		pt_tile(s.update_fraction, v.pt_frame, pt + 4);
		pt[1] = pt[4] * pt[5]; // the fraction the tiles have
		if (s.light_change_age == 0) {
			// The light sources changed: every pixel traced this frame (PASS_PT_TRACE takes pt[1]'s share of the rays).
			pt[4] = pt[5] = 1;
			pt[6] = pt[7] = 0;
		}
		_dispatch(rd, PASS_PT_HOLD, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.accum[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, v.accum_depth[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, v.pt_age[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 6, v.pt_nee[v.current]), sampled(7, nearest_sampler, v.accum[prev]), sampled(8, nearest_sampler, v.accum_depth[prev]), sampled(10, nearest_sampler, v.pt_age[prev]), sampled(11, nearest_sampler, v.pt_nee[prev]), sampled(12, nearest_sampler, velocity.is_valid() ? velocity : depth) }, v.trace_size, pt, sizeof(pt));
		_dispatch(rd, PASS_PT_TRACE, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.accum[v.current]), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, node_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 18, v.pt_age[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 19, v.pt_nee[v.current]), sampled(21, nearest_sampler, velocity.is_valid() ? velocity : depth), sampled(22, nearest_sampler, v.unlit[prev]), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 26, bright_cells) }, Size2i((v.trace_size.x + pt[4] - 1) / pt[4], (v.trace_size.y + pt[5] - 1) / pt[5]), pt, sizeof(pt));
		// A pixel whose rays found a small bright spot can't stand out of its neighbors (as ReSTIR's texels).
		// y: the filter's reach per meter of hit distance, as ReSTIR's.
		const int32_t cap[4] = { 1, (int32_t)Math::round(250.0f * s.filter_width), 0, 0 };
		_dispatch(rd, PASS_CAP, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, nearest_sampler, v.accum[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.filtered[1]), sampled(4, nearest_sampler, v.pt_age[v.current]), sampled(5, nearest_sampler, v.pt_nee[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 6, v.guide) }, v.trace_size, cap, sizeof(cap));
		// The spatial filter: four passes, the taps 1 to 8 pixels apart (a fifth smooths little more and blurs contacts).
		// Off, one still fills the pixels without light.
		light_in = v.filtered[1];
		for (int i = 0; i < (s.filter_width > 0.0f ? 4 : 1); i++) {
			const int32_t step[4] = { 1 << i, 0, 0, 0 };
			_dispatch(rd, PASS_ATROUS, { sampled(0, nearest_sampler, light_in), sampled(2, nearest_sampler, v.guide), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, v.filtered[i & 1]) }, v.trace_size, step, sizeof(step));
			light_in = v.filtered[i & 1];
		}
	} else {
		const int32_t reuse[4] = { v.have_history ? 1 : 0, s.history_length, velocity.is_valid() ? 1 : 0, 0 };
		_dispatch(rd, PASS_RETRACE, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.trace), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, node_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 13, debug_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 16, stats_buffer), sampled(8, nearest_sampler, v.reservoir[0][prev]), sampled(12, nearest_sampler, v.reservoir[1][prev]), sampled(14, nearest_sampler, v.reservoir[2][prev]), sampled(15, nearest_sampler, v.accum_depth[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 17, v.reservoir[0][v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 18, v.reservoir[1][v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 19, v.reservoir[2][v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 20, v.trace_rays), sampled(21, nearest_sampler, velocity.is_valid() ? velocity : depth), sampled(22, nearest_sampler, v.unlit[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 23, v.light_change), sampled(25, nearest_sampler, v.aim), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 26, bright_cells) }, v.trace_size, reuse, sizeof(reuse));
		_dispatch(rd, PASS_TRACE, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.trace), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, node_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 13, debug_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 16, stats_buffer), sampled(8, nearest_sampler, v.reservoir[0][prev]), sampled(12, nearest_sampler, v.reservoir[1][prev]), sampled(14, nearest_sampler, v.reservoir[2][prev]), sampled(15, nearest_sampler, v.accum_depth[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 17, v.reservoir[0][v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 18, v.reservoir[1][v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 19, v.reservoir[2][v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 20, v.trace_rays), sampled(21, nearest_sampler, velocity.is_valid() ? velocity : depth), sampled(22, nearest_sampler, v.unlit[prev]), sampled(24, nearest_sampler, v.light_change), sampled(25, nearest_sampler, v.aim), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 26, bright_cells) }, v.trace_size, reuse, sizeof(reuse));
		_dispatch(rd, PASS_RESTIR_SPATIAL, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.trace), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, node_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), sampled(8, nearest_sampler, v.reservoir[0][v.current]), sampled(12, nearest_sampler, v.reservoir[1][v.current]), sampled(14, nearest_sampler, v.reservoir[2][v.current]), sampled(15, nearest_sampler, v.trace_rays), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 17, v.aim) }, v.trace_size, nullptr, 0);
		const int32_t history[4] = { v.have_history && s.history_length > 0 ? 1 : 0, s.history_length, velocity.is_valid() ? 1 : 0, 0 };
		const int32_t cap[4] = { 0, 0, 0, 0 };
		_dispatch(rd, PASS_CAP, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, nearest_sampler, v.trace), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.filtered[1]), sampled(4, nearest_sampler, depth), sampled(5, nearest_sampler, depth), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 6, v.guide) }, v.trace_size, cap, sizeof(cap));
		_dispatch(rd, PASS_TEMPORAL, { sampled(0, nearest_sampler, v.filtered[1]), sampled(1, linear_sampler, v.accum[prev]), sampled(2, nearest_sampler, v.accum_depth[prev]), sampled(3, nearest_sampler, depth), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, v.accum[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, v.accum_depth[v.current]), sampled(6, nearest_sampler, v.accum_info[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 7, v.accum_info[v.current]), sampled(8, nearest_sampler, v.slow[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 12, v.slow_raw), sampled(14, nearest_sampler, velocity.is_valid() ? velocity : depth), sampled(10, nearest_sampler, normal), sampled(11, nearest_sampler, v.trace_rays), sampled(15, nearest_sampler, v.light_change), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 16, stats_buffer) }, v.trace_size, history, sizeof(history));
		// The spatial filter; each texel's taps stop widening at its reach, a quarter of its rays' mean hit distance by default
		// (PXTGI3D filter_width).
		const float guide_params[4] = { 0.25f * s.filter_width, v.have_history && s.history_length > 0 ? 1.0f : 0.0f, 0.0f, 0.0f };
		_dispatch(rd, PASS_GUIDE, { sampled(0, nearest_sampler, v.accum[v.current]), sampled(1, nearest_sampler, v.slow_raw), sampled(2, nearest_sampler, v.accum_depth[v.current]), sampled(6, nearest_sampler, v.accum_info[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, v.slow[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, v.guide) }, v.trace_size, guide_params, sizeof(guide_params));
		light_in = v.slow[v.current];
	}
	// The debug views: read back here (stalling for the GPU: only while one is on). The cache's cells only now and then.
	if (s.debug_view == 1) {
		_read_debug_rays(rd, cam_transform);
	} else if (s.debug_view == 2 && frame - debug_cells_read >= 15) {
		debug_cells_read = frame;
		_read_debug_cells(rd, cam_transform.origin);
	}

	if (s.gi_mode != 1 && s.filter_width > 0.0f) {
		// Five passes, the taps 1 to 16 texels apart.
		for (int i = 0; i < 5; i++) {
			const int32_t step[4] = { 1 << i, 0, 0, 0 };
			_dispatch(rd, PASS_ATROUS, { sampled(0, nearest_sampler, light_in), sampled(2, nearest_sampler, v.guide), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, v.filtered[i & 1]) }, v.trace_size, step, sizeof(step));
			light_in = v.filtered[i & 1];
		}
	}

	RID reflections = v.reflect_accum[v.current]; // what the resolve reads: the accumulated reflections, filtered
	{
		int32_t reflect_params[4] = { v.reflect_size.x, v.reflect_size.y, 0, 0 };
		_dispatch(rd, PASS_REFLECT, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.reflect_trace), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, node_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map), sampled(12, linear_sampler, probe_atlas) }, v.reflect_size, reflect_params, sizeof(reflect_params));
		reflect_params[2] = v.have_history ? 1 : 0;
		reflect_params[3] = velocity.is_valid() ? 1 : 0;
		_dispatch(rd, PASS_REFLECT_TEMPORAL, { sampled(0, nearest_sampler, v.reflect_trace), sampled(1, linear_sampler, v.reflect_accum[prev]), sampled(2, nearest_sampler, v.reflect_depth[prev]), sampled(3, nearest_sampler, depth), sampled(4, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, v.reflect_accum[v.current]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 6, v.reflect_depth[v.current]), sampled(14, nearest_sampler, velocity.is_valid() ? velocity : depth) }, v.reflect_size, reflect_params, sizeof(reflect_params));
		// Two filter passes, the taps 1 and 2 texels apart, into their own textures (the history stays unfiltered).
		for (int i = 0; i < 2; i++) {
			int32_t step[4] = { 1 << i, 0, v.reflect_size.x, v.reflect_size.y };
			_dispatch(rd, PASS_REFLECT_FILTER, { sampled(0, nearest_sampler, reflections), sampled(1, nearest_sampler, v.reflect_depth[v.current]), sampled(2, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.reflect_filtered[i]) }, v.reflect_size, step, sizeof(step));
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
		key = hash_murmur3_one_32((s.contact_shadows ? 1 : 0) | (s.emissive_lights << 1), key); // the traced shadows' sums
		if (v.reference_sum.is_null() || v.reference_size != out_size) {
			if (v.reference_sum.is_valid()) {
				rd->free_rid(v.reference_sum);
			}
			RD::TextureFormat tf;
			tf.format = RD::DATA_FORMAT_R32G32B32A32_SFLOAT;
			tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT;
			tf.width = out_size.x;
			tf.height = out_size.y;
			v.reference_sum = rd->texture_create(tf, RD::TextureView());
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
		// The soft lights' samples and filtered history: a layer each (at least one, the trace pass binds it).
		const int soft_layers = MAX(soft_count, 1);
		if (v.shadow_raw.is_null() || v.shadow_size != size || v.shadow_layers != soft_layers) {
			for (RID *r : { &v.shadow_raw, &v.shadow_sums, &v.shadow_guide, &v.shadow_history[0], &v.shadow_history[1] }) {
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
			tf.format = RD::DATA_FORMAT_R16G16_SFLOAT;
			v.shadow_history[0] = rd->texture_create(tf, RD::TextureView());
			v.shadow_history[1] = rd->texture_create(tf, RD::TextureView());
			tf.texture_type = RD::TEXTURE_TYPE_2D;
			tf.array_layers = 1;
			tf.format = RD::DATA_FORMAT_R32_UINT;
			v.shadow_guide = rd->texture_create(tf, RD::TextureView());
			v.shadow_size = size;
			v.shadow_layers = soft_layers;
			v.shadow_layer_lights.clear();
		}
		const int32_t shown[4] = { out_size.x, out_size.y, 0, 0 };
		_dispatch(rd, PASS_SHADOW, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 2, v.shadow_raw), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, mask), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, node_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 8, ambient), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map) }, size, shown, sizeof(shown));
		if (soft_count > 0) {
			// A layer's history is its light's if it was last frame's layer for it, and summed the same way.
			if (v.shadow_reference != s.reference) {
				v.shadow_reference = s.reference;
				v.shadow_layer_lights.clear();
			}
			int32_t kept = 0;
			for (int i = 0; i < soft_count; i++) {
				if (v.have_history && i < (int)v.shadow_layer_lights.size() && v.shadow_layer_lights[i] == soft_lights[i]) {
					kept |= 1 << i;
				}
			}
			// history_length is ReSTIR's: Fast Path Tracing's shadows take the shortest history.
			const int32_t filter[8] = { kept, velocity.is_valid() ? 1 : 0, shadow_reference_frames, s.gi_mode == 1 ? 1 : MAX(s.history_length, 1), out_size.x, out_size.y, shadow_reference_adds ? 1 : 0, 0 };
			_dispatch(rd, PASS_SHADOW_PREFILTER, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, nearest_sampler, v.shadow_raw), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, v.shadow_sums), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, v.shadow_guide) }, (size + Size2i(1, 1)) / 2, nullptr, 0); // 16x16 groups
			_dispatch(rd, PASS_SHADOW_FILTER, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), sampled(2, nearest_sampler, v.shadow_raw), sampled(7, nearest_sampler, v.shadow_sums), sampled(10, nearest_sampler, v.shadow_guide), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, mask), sampled(4, nearest_sampler, v.shadow_history[prev]), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, v.shadow_history[v.current]), sampled(6, nearest_sampler, velocity.is_valid() ? velocity : depth), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 8, ambient) }, size, filter, sizeof(filter));
		}
		v.shadow_layer_lights = soft_lights;
	}

	int32_t out[4] = { out_size.x, out_size.y, v.reflect_size.x, v.reflect_size.y };
	_dispatch(rd, PASS_RESOLVE, { sampled(0, nearest_sampler, light_in), sampled(1, nearest_sampler, v.accum_depth[v.current]), sampled(2, nearest_sampler, depth), sampled(3, nearest_sampler, normal), sampled(6, linear_sampler, color), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 4, ambient), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 5, reflection), sampled(7, nearest_sampler, reflections), sampled(8, nearest_sampler, v.reflect_depth[v.current]), sampled(12, mip_sampler, probe_atlas), sampled(13, nearest_sampler, shadow_mask), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 10, v.unlit[v.current]), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 16, stats_buffer) }, out_size, out, sizeof(out));
	if (s.reference) {
		const int32_t ref[4] = { (int32_t)v.reference_samples, reference_add, out_size.x, out_size.y };
		_dispatch(rd, PASS_REFERENCE, { sampled(0, nearest_sampler, depth), sampled(1, nearest_sampler, normal), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 3, ambient), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, primitive_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, node_buffer), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, cache_keys), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, cache_cells), RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 8, v.reference_sum), RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, geometry_buffer), sampled(11, linear_sampler, sky_map) }, out_size, ref, sizeof(ref));
		v.reference_samples += reference_add;
		if (reference_add > 0) {
			unsettle(2); // the editor keeps drawing until the sum is done
		}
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
}
