/**************************************************************************/
/*  physx_gi_effect.h                                                     */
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
#include "core/math/transform_3d.h"
#include "core/os/mutex.h"
#include "core/templates/hash_map.h"
#include "core/templates/local_vector.h"
#include "scene/resources/compositor.h"
#include "servers/rendering/renderer_rd/storage_rd/render_buffer_custom_data_rd.h"
#include "servers/rendering/rendering_device.h"

#include <atomic>

class Camera3D;
class World3D;
class RenderData;

// One viewport's GI targets and history, kept on its render buffers (and freed with them): each viewport of the world
// (a minimap, a camera feed, split screen) keeps its own, rather than all of them sharing one and wiping it.
class PhysXGIView : public RenderBufferCustomDataRD {
	GDCLASS(PhysXGIView, RenderBufferCustomDataRD);

public:
	RID accum[2]; // trace size: each pixel's last traced light, ping-ponged
	RID accum_depth[2]; // trace size: the surface each pixel's light was for
	RID filtered[2]; // trace size: the edge-aware filter's passes, ping-ponged
	RID guide; // trace size: what the spatial filter compares pixels by (depth, view-space normal, reach)
	RID fill_reach; // trace size: the reach of a pixel without light, filled by the spatial filter's first pass
	RID reflect_trace; // half size: this frame's reflection rays (light, found)
	RID reflect_accum[2]; // half size: accumulated, ping-ponged
	RID reflect_guide[2]; // half size: the depth, normal and ray length of each
	RID reflect_filtered[2]; // half size: the accumulated reflections after each filter pass (for the resolve only)
	RID reflect_reach; // half size: how far this frame's reflection rays went
	RID reflect_ray; // half size: that, and where to
	RID reflect_fog; // quarter size: the fog along them, and how far away their surfaces are
	RID reflect_fog_depth;
	// The same for the front layer (RB_SCOPE_FRONT_LAYER): the nearest lit see-through surface.
	RID front_reflect_trace;
	RID front_reflect_accum[2];
	RID front_reflect_guide[2];
	RID front_reflect_filtered[2];
	RID front_reflect_reach;
	RID front_reflect_ray;
	RID front_reflect_fog;
	RID front_reflect_fog_depth;
	// Mirrors at the frame's full size (PASS_MIRROR): their light and how many looks it holds, last frame's and this one's;
	// and half size, where their reflections were. The front layer's are made when there first is one.
	RID mirror[2];
	RID mirror_looks[2];
	RID mirror_way;
	RID front_mirror[2];
	RID front_mirror_looks[2];
	RID front_mirror_way;
	void ensure_mirror(RenderingDevice *p_rd, RID *r_light, RID *r_looks, RID &r_way);
	RID shown[2]; // frame size: how far off each pixel's surface was and which not to read, for the rays; ping-ponged
	RID thin_light; // frame size: the bounce light of strips too narrow for the trace's texels, averaged over the frames
	RID reference_sum; // the GI buffer's size: PXTGI3D path_traced_reference's paths summed (light, first rays that hit)
	RID reference_reflect_sum; // the reflections'
	// Frames rendered (whose turn it is to be traced), and each pixel's frames since its light (in accum) was traced;
	// ping-ponged.
	uint32_t pt_frame = 0;
	RID pt_age[2];
	RID pt_nee[2]; // a: each pixel's rays' mean 1 / hit distance, traced with it
	RID pt_older[2]; // each pixel's trace before its latest (a < 0: none), faded from; ping-ponged
	// Trace size: the direction of accum's, pt_older's and filtered's light, how it changes as the surface turns
	// (slope_axes in the shaders).
	RID pt_slope[2];
	RID pt_older_slope[2];
	RID filtered_slope[2];
	// The texels uncovered this frame, listed to be traced at once: at most one in FRESH_SHARE. Its head (the groups to
	// dispatch, how many there are) copied to fresh_head.
	static constexpr int FRESH_SHARE = 32;
	RID fresh;
	RID fresh_head;
	RID pt_spread[2]; // trace size: how unevenly the light is shared among the rays (PASS_PT_HOLD)
	RID shadow_raw; // frame size, a layer per soft light: the shadow pass's samples
	RID shadow_sums; // frame size, a layer per soft light: the samples summed over the 7x7 pixels around
	RID shadow_guide[2]; // frame size: each pixel's depth and normal, packed for the shadow filter's taps and its history
	RID shadow_history[2]; // frame size, a layer per soft light: the filtered shadow (the reference's sum), its linear depth
	// By 16x16 pixels: which kinds of samples there are, 3 bits a soft light (PASS_SHADOW_PREFILTER's s_kinds); the lists of
	// PASS_SHADOW_TILES, their head (the dispatches) copied to shadow_tiles_head.
	RID shadow_kinds;
	RID shadow_tiles;
	RID shadow_tiles_head;
	Size2i shadow_size;
	int shadow_layers = 0;
	LocalVector<uint64_t> shadow_layer_lights; // what each soft layer's history is for (as the shadow selection keys it)
	bool shadow_reference = false; // the history holds the reference's sums
	Size2i reference_size;
	uint32_t reference_samples = 0; // paths a pixel summed so far
	uint32_t reference_key = 0; // the view, shapes and lights they were for
	Size2i reflect_size;
	Size2i trace_size; // the frame's, or half or a quarter of it each way (Settings::trace_resolution)
	Size2i targets_for;
	int trace_shift = 0;
	int current = 0;
	bool have_history = false;
	bool have_reflect_history = false; // false while reflection_mode is 0: its passes don't run
	bool have_front_history = false;
	Rect2i front_region; // the reflection texels the front layer's passes covered last
	uint32_t history_serial = 0; // PXTGI3D::reset_history's count when this view last dropped its history
	Transform3D prev_cam_transform;
	Projection prev_projection;
	Vector2 prev_shift; // projection_info's p_shift
	float prev_exposure = 1.0f;
	uint32_t still_frames = 0; // since the camera last moved
	// The GI volume (PASS_VOLUME, RenderSceneBuffersRD::gi_volume): its probes' running means, and per level the
	// textures Godot reads.
	static constexpr int VOLUME_LEVELS = 3;
	static constexpr int VOLUME_SIZE[3] = { 32, 16, 32 };
	RID volume_probes;
	RID volume_pasts; // their cycles' means and sums (PASS_VOLUME's ProbePast)
	RID volume_light[VOLUME_LEVELS];
	RID volume_direction[VOLUME_LEVELS];
	RID volume_shadow[VOLUME_LEVELS];
	RID volume_reach[VOLUME_LEVELS];
	RID volume_filtered[VOLUME_LEVELS * 2]; // PASS_VOLUME_FILTER's: light, then direction (what's published)
	// The volumetric fog PXTGI provides (RenderSceneBuffersRD::provided_fog): PASS_FOG's screen texels (fog_raw, a
	// fog_scale pixel square each, and their surfaces' depth fog_depth), evened out by PASS_FOG_BLUR (fog_screen); and its
	// map, a column per FOG_MAP_SCALE pixel square (fog_map_raw, evened out by PASS_FOG_MAP_BLUR: fog_map). Screen and
	// depth by current, last frame's kept (fog_drawn) for taking its fog out of last frame's image.
	int fog_scale = 4;
	static constexpr int FOG_MAP_SCALE = 16;
	static constexpr int FOG_MAP_SLICES = 32;
	RID fog_raw;
	RID fog_screen[2];
	RID fog_depth[2];
	RID fog_map_raw;
	RID fog_map;
	Size2i fog_size;
	bool fog_drawn[2] = {};
	bool fog_by_formula = false; // last frame: a planet's fog that wasn't marched
	// The sun map PASS_FOG traces when the sun lights the fog: over a square around the camera, how far toward the sun
	// the first thing its light meets lies.
	RID sun_map;

	void ensure(RenderingDevice *p_rd, const Size2i &p_frame, int p_trace_shift);
	void ensure_volume(RenderingDevice *p_rd);
	void configure(RenderSceneBuffersRD *p_render_buffers) override {}
	void free_data() override;
	~PhysXGIView() { free_data(); }
};

// PXTGI's GPU side, computed before the opaque pass (PRE_OPAQUE) and written into Godot's per-pixel GI buffer, which
// every Forward+ surface shader multiplies by its albedo (COMPOSITOR_EFFECT_FLAG_PROVIDES_GI: Godot's own GI step
// doesn't run). The visible pixels are path traced against the collision shapes, a share of them a frame, a hit taking
// the light last frame's image showed there or else a radiance cache's; filtered along depth and normals. Plus traced
// reflections, traced shadows (the emissives' direct light among them), and the GI volume the transparent surfaces and
// the volumetric fog take (PASS_VOLUME).
class PhysXGIEffect : public CompositorEffect {
	GDCLASS(PhysXGIEffect, CompositorEffect);

public:
	// One collision shape the off-screen rays are traced against: world-to-local rows, the shape (x: 0 box, 1 sphere,
	// 2 capsule, 3 cylinder along local y, 4 convex hull, 5 triangle mesh; yzw: half extents; the radius; the radius
	// and half the height; for a hull its first plane and plane count, for a mesh its first tree node and first
	// triangle, in the geometry buffer, as int bits), its body's albedo, the light it emits, and where on it that light
	// is (a box in its local frame, min with w 1 when set, then max; unset: all of it).
	static constexpr int PRIMITIVE_FLOATS = 32;

	// A bounding volume tree over the primitives, or a mesh's over its triangles, as built, two vec4 per node: min (w: the
	// right child for an inner node, the first primitive for a leaf), max (w: 0 for an inner node, the leaf's primitive
	// count); ints stored as float bits. An inner node's left child follows it. The shaders get it packed (pack_tree).
	static constexpr int NODE_FLOATS = 8;

	struct Snapshot {
		ObjectID world; // the World3D the node is in
		Vector<float> primitives;
		int primitive_count = 0;
		uint64_t primitives_version = 0; // primitives and nodes: uploaded only when this changes
		Vector<float> nodes; // packed
		// Hull planes and mesh trees and triangles (vec4s), shared by the primitives that point into it; uploaded when
		// the version changes.
		Vector<float> geometry;
		uint64_t geometry_version = 0;
		// The traced meshes' albedo textures, a mirror's rays' (TEXTURE_SIDE square, RGBA8 with mips, sRGB): their
		// triangles' looks name them. Uploaded when their count changes: one never changes.
		static constexpr int TEXTURE_SIDE = 512;
		static constexpr int MAX_TEXTURES = 64;
		Vector<Vector<uint8_t>> mesh_textures;
		// The traced skinned meshes' trees and triangles, placed right after the geometry and rewritten every frame (only
		// this part is uploaded when only this version changes).
		Vector<float> dynamic_geometry;
		uint64_t dynamic_version = 0;
		RID sun_light;
		Vector3 sun_direction; // toward the sun, world space
		Color sun_color; // linear, times energy; black for none
		float sun_size = 0.0f; // the sine of its angular radius
		float sun_fog = 0.0f; // its volumetric fog energy (as omni_fog, spot_fog)
		// Omni lights: position and 1 / range; linear colour times energy, and the attenuation exponent.
		static constexpr int MAX_OMNIS = 8;
		int omni_count = 0;
		Vector3 omni_position[MAX_OMNIS];
		float omni_inv_range[MAX_OMNIS] = {};
		Color omni_color[MAX_OMNIS];
		float omni_attenuation[MAX_OMNIS] = {};
		float omni_size[MAX_OMNIS] = {}; // radius
		float omni_fog[MAX_OMNIS] = {};
		// Spot lights: as the omni lights, plus the direction they point, the cosine of their cone's half angle and the
		// cone's edge falloff (1 / spot attenuation, as Godot's shader takes it).
		static constexpr int MAX_SPOTS = 8;
		int spot_count = 0;
		Vector3 spot_position[MAX_SPOTS];
		float spot_inv_range[MAX_SPOTS] = {};
		Vector3 spot_direction[MAX_SPOTS];
		float spot_cos_angle[MAX_SPOTS] = {};
		Color spot_color[MAX_SPOTS];
		float spot_attenuation[MAX_SPOTS] = {};
		float spot_cone_attenuation[MAX_SPOTS] = {};
		float spot_size[MAX_SPOTS] = {};
		float spot_fog[MAX_SPOTS] = {};
		float intensity = 1.0f;
		float world_distance = 60.0f; // how far a GI ray goes against the collision shapes
		int rays_per_texel = 16;
		int update_fraction = 8; // each pixel is traced every this many frames
		int trace_resolution = 2; // the GI's pixels: 0 the frame's, 1 half as many each way, 2 a quarter
		float filter_width = 1.0f; // how far the spatial filter reaches, a multiple of its default (0: off)
		int cache_history = 32; // the samples (one a frame) a radiance cache cell averages
		// Emissive shapes sampled directly by every texel (the nearest to the camera): an oriented box each (center and
		// three half axes, world space) and the light its surface gives off.
		static constexpr int MAX_EMISSIVES = 64;
		int emissive_count = 0;
		Vector3 emissive_center[MAX_EMISSIVES];
		Vector3 emissive_axis[MAX_EMISSIVES][3];
		Color emissive_color[MAX_EMISSIVES];
		Vector3 emissive_facing[MAX_EMISSIVES]; // the way a one-sided glow faces; zero: it glows all round
		float emissive_pick[MAX_EMISSIVES]; // how often each is picked (the shares add up to 1)
		int emissive_slot[MAX_EMISSIVES]; // its shape's slot in the tree's records (-1: none)
		uint32_t emissive_id[MAX_EMISSIVES]; // which shape it is, from frame to frame
		static constexpr int MAX_EMISSIVE_LIGHTS = 4;
		int emissive_lights = 0; // the first emissives (the brightest) lit as lights: exactly, with traced shadows
		bool multi_bounce = true; // off-screen hits light from the radiance cache
		int light_change_age = 1 << 20; // frames since the light sources changed (0: this frame): the GI follows quickly for a while
		float reflection_screen_distance = 24.0f; // how far a reflection ray is searched for on screen
		int reflection_mode = 2; // 0: Godot's own, 1: screen space, 2: screen space then the collision shapes, 3: and the probes
		float reflection_cutoff = 0.5f; // rougher surfaces reflect the bounce light around them
		bool fog_traced = true; // off: the scene's shaders draw a planet's fog themselves, without shadows in it
		int fog_scale = 8; // a fog screen texel's side in pixels
		int fog_steps = 16; // the most steps a fog screen texel's ray is marched in
		bool fog_sun_map = true; // off: the fog traces the sun
		// Reflection probes that override the GI buffers inside their box (Godot's scene shader replaces them there):
		// world-to-local, the inner half extents where the override is whole, what they override (1 ambient, 2
		// reflections).
		static constexpr int MAX_PROBES = 8;
		// Traced skinned meshes' world bounds (grown a little): reflections don't take the screen's view inside them.
		static constexpr int MAX_TRACED = 8;
		int traced_count = 0;
		Vector3 traced_lo[MAX_TRACED];
		Vector3 traced_hi[MAX_TRACED];
		// Boxes around the shapes that moved lately (where they've been, grown by their size): the cache cells inside
		// average only their last few samples, so the light a body takes or gives back as it moves isn't left to fade.
		// Each one's step: the most a shape in it moved in a frame lately (a held pixel's surface may have too).
		static constexpr int MAX_MOVERS = 8;
		int mover_count = 0;
		Vector3 mover_lo[MAX_MOVERS];
		Vector3 mover_hi[MAX_MOVERS];
		float mover_step[MAX_MOVERS] = {};
		int probe_count = 0;
		Transform3D probe_to_local[MAX_PROBES];
		Vector3 probe_core[MAX_PROBES];
		int probe_overrides[MAX_PROBES] = {};
		int debug = 0; // 0: GI, 1: last frame's image at the reprojected pixel, 2: reconstruct / project round trip error
		// The shapes include triangle meshes: the tree has leaves of one shape, and the tracing passes walk it and the
		// meshes' trees in one loop.
		bool mesh_walk = false;
		// The debug views (PXTGI3D::debug_view): 0 off, 2 the radiance cache's cells around the camera, 3 the stats.
		int debug_view = 0;
		// The rays traced by the GPU's ray tracing units (ray queries) where it can: 0 none, 1 the GI's, 2 every pass's.
		// Triangle meshes only: with any other shape in the scene, all of them walk the trees.
		int hardware_rays = 0;
		// The meshes' first triangles (as their records have them) and how many; the skinned ones', each with the number
		// of its character.
		Vector<Vector2i> mesh_ranges;
		Vector<Vector3i> dynamic_mesh_ranges;
		bool measure_passes = false; // PXTGI3D measure_passes: the passes run one by one, each timed
		// Bumped by PXTGI3D::reset_history (a camera cut): every view drops its history; cache_reset also empties the
		// radiance cache.
		uint32_t history_serial = 0;
		bool cache_reset = false;
		bool reference = false; // PXTGI3D path_traced_reference: the GI buffer path traced instead
	};

	// What the cache view draws. A radiance cache cell in use: where it is and faces, the light leaving it, and how many frames since a ray used it.
	struct DebugCell {
		Vector3 position;
		Vector3 normal;
		Color light;
		uint32_t idle = 0;
	};
	// The stats view (debug_view 3): the frame's counters, as PXTGI3D::get_debug_stats lists them. The latest (serial:
	// bumped each time they're read back).
	static constexpr int STAT_COUNT = 4;
	static uint64_t get_debug_stats(uint32_t r_stats[STAT_COUNT]);
	static uint64_t get_debug_cells(LocalVector<DebugCell> &r_cells);

private:
	static Mutex mutex;
	static std::atomic<int> settle; // frames still to draw before the GI has converged (the editor draws lazily)
	static HashMap<ObjectID, Snapshot> settings; // per node
	static HashMap<ObjectID, int> worlds; // nodes per world
	static LocalVector<DebugCell> debug_cells;
	static uint64_t debug_cell_serial;
	static uint32_t debug_stats[STAT_COUNT];
	static uint64_t debug_stat_serial;

	// When a pass runs: a stage's passes all at once, after the stages before. In the filters' the chains go side by side:
	// the GI's, the reflections', the volume's and the fog's.
	enum Stage {
		STAGE_SORT, // the tiles the shadows' rays go to
		STAGE_CACHE, // the cache's rays, the shadows', the fog's sun map; the GI's held pixels
		STAGE_BRIGHT, // the bright list
		STAGE_TRACE, // the volume's, the GI's and the reflections' rays; the shadows' sums
		STAGE_FILTER, // six: the filters, and the fog's marches in the second
		STAGE_RESOLVE = STAGE_FILTER + 6,
		STAGE_REFERENCE,
		STAGE_COUNT,
	};
	enum Pass {
		PASS_ATROUS,
		PASS_REFLECT,
		PASS_REFLECT_TEMPORAL,
		PASS_CACHE,
		PASS_RESOLVE,
		PASS_REFLECT_FILTER,
		PASS_REFERENCE,
		PASS_SHADOW,
		PASS_SHADOW_FILTER,
		PASS_SHADOW_PREFILTER,
		PASS_BRIGHT,
		PASS_PT_TRACE,
		PASS_CAP,
		PASS_PT_HOLD,
		PASS_VOLUME,
		PASS_FOG,
		PASS_FOG_BLUR,
		PASS_VOLUME_FILTER,
		PASS_ALONG,
		PASS_FOG_MAP_BLUR,
		PASS_REFLECT_FOG,
		PASS_MIRROR,
		PASS_SHADOW_TILES,
		PASS_COUNT,
	};
	static constexpr uint32_t REFERENCE_PATHS = 4096; // per pixel, then the reference stops tracing
	// Traced shadows: the lights a view draws whose shadows are traced (PXTGI3D marks them), at most this many (the
	// suns, then the nearest); a layer of the mask each.
	static constexpr int MAX_TRACED_SHADOWS = 8;
	// The shaders and samplers, shared by every world's effect.
	static RID shaders[PASS_COUNT];
	static RID pipelines[PASS_COUNT];
	// The tracing passes again, built to walk the shapes and the meshes in one loop (Snapshot::mesh_walk).
	static RID mesh_walk_shaders[PASS_COUNT];
	static RID mesh_walk_pipelines[PASS_COUNT];
	// And again with ray queries (Snapshot::hardware_rays), made when first asked for.
	static RID hardware_shaders[PASS_COUNT];
	static RID hardware_pipelines[PASS_COUNT];
	static bool hardware_failed;
	static RID linear_sampler;
	static RID mip_sampler;
	static RID repeat_sampler; // as mip_sampler, repeating
	static RID nearest_sampler;
	static bool shaders_failed;

	// One effect a world, with that world's shapes and radiance cache.
	static HashMap<ObjectID, Ref<PhysXGIEffect>> effects;
	// The effect of the world PXTGI3D last left: hidden and shown again, the node goes on with its cache.
	static Ref<PhysXGIEffect> parked_effect;
	ObjectID world;
	bool mesh_walk = false; // this frame's
	int hardware_rays = 0; // this frame's
	// The ray queries' structures: a standing mesh's, by its first triangle, over a copy of its triangles; and the scene's.
	HashMap<int, RID> mesh_structures;
	// A character's: all its skinned meshes in one, fitted to each pose.
	struct SkinnedStructure {
		RID blas;
		LocalVector<Vector3i> meshes; // first triangle, how many, the record's slot
	};
	HashMap<int, SkinnedStructure> skinned_structures; // by its number in dynamic_mesh_ranges
	RID structure_slots; // the records the scene's instances stand for, a character's one after another
	int structure_slots_capacity = 0;
	RID structure_geometry; // the copies: the geometry's, and the skinned meshes' part
	RID structure_dynamic;
	uint64_t structure_geometry_version = UINT64_MAX;
	uint64_t structure_dynamic_version = UINT64_MAX;
	uint64_t structure_primitives_version = UINT64_MAX;
	Vector<float> structure_dynamic_last; // the skinned triangles they stand for
	int structure_static_floats = 0;
	int structure_dynamic_floats = 0;
	RID scene_structure;
	int scene_structure_capacity = 0;
	RID data_buffer; // the frame's matrices
	// Last frame's provided fog (screen, depth), bound for every pass at 60 and 61 (any texture when there was none).
	RID prev_fog[2];
	RID primitive_buffer;
	int primitive_capacity = 0;
	uint64_t primitives_uploaded = UINT64_MAX;
	RID geometry_buffer;
	RID mesh_textures;
	int mesh_textures_held = 0;
	uint64_t geometry_uploaded = UINT64_MAX;
	uint64_t dynamic_uploaded = UINT64_MAX;
	int geometry_static_floats = 0; // where the dynamic part starts in the buffer
	int geometry_dynamic_floats = 0;
	int tree_capacity = 0; // floats, for the shapes' tree after them

	// The radiance cache: surface patches the off-screen rays hit, hashed by position (cells growing with distance from
	// the camera) and facing; each holds the light leaving it, bounce light included, refined a ray per frame.
	static constexpr int CACHE_SLOTS = 1 << 17; // the shaders' CACHE_N
	static constexpr int CACHE_LOOKUP_SIZE = 1 << 21; // the lookup table's entries (the shaders' CACHE_LOOKUP_MASK + 1)
	// cache_keys' uints: the slots' keys and lookup entries, the freed slots' stack, its counters, the lookup table.
	static constexpr int CACHE_KEYS_SIZE = 3 * CACHE_SLOTS + 4 + CACHE_LOOKUP_SIZE;
	static constexpr int BRIGHT_MAX = 4096; // the bright list's size (the shaders' BRIGHT_MAX)
	static constexpr int CACHE_ROW = 512; // the update pass walks the slots as a CACHE_ROW wide grid
	RID cache_keys;
	RID cache_cells;
	RID bright_cells; // the cache's sources, to aim bounce rays at by power (BRIGHT in the shaders)
	uint32_t frame = 0;
	RID stats_buffer; // the stats view's counters (always bound; cleared, filled and read back only for that view)
	uint32_t debug_cells_read = 0; // the frame the cache view last read the cells back
	uint32_t history_serial = 0; // the last PXTGI3D::reset_history seen

	void _read_debug_cells(RenderingDevice *p_rd, const Vector3 &p_camera);

	static bool _ensure_shaders(RenderingDevice *p_rd);
	enum Walk {
		WALK_SHAPES,
		WALK_MESHES,
		WALK_HARDWARE,
	};
	static bool _traces(int p_pass);
	static bool _make_shader(RenderingDevice *p_rd, int p_pass, Walk p_walk, RID &r_shader, RID &r_pipeline);
	static bool _ensure_hardware_shaders(RenderingDevice *p_rd);
	// The ray queries' structures brought up to this frame's shapes; false: they can't stand for them.
	bool _update_structures(RenderingDevice *p_rd, const Snapshot &p_snapshot);
	void _free_structures(RenderingDevice *p_rd);
	bool _ensure(RenderingDevice *p_rd);
	// The frame's passes, collected by _dispatch, then run by stage. The passes of a stage run at the same time: none may
	// use what another one of them writes (the cache's cells excepted: their passes claim and read them atomically).
	struct Dispatch {
		int stage = 0;
		int pass = 0;
		const char *name = nullptr;
		Vector<RD::Uniform> uniforms;
		Size2i groups;
		RID args; // or how many a pass before wrote: this buffer's start, copied from args_from's before the stage
		RID args_from;
		uint32_t args_offset = 0; // in args
		uint8_t push[128] = {};
		uint32_t push_size = 0;
	};
	LocalVector<Dispatch> dispatches;

	void _dispatch(int p_stage, int p_pass, const Vector<RD::Uniform> &p_uniforms, const Size2i &p_size, const void *p_push, uint32_t p_push_size, const char *p_name = nullptr); // p_name: its timestamp's, the pass's unless given
	void _run_dispatches(RenderingDevice *p_rd, bool p_one_by_one); // p_one_by_one: each pass alone, with a timestamp
	void _render(int p_callback_type, const RenderData *p_render_data);

protected:
	static void _bind_methods() {}

public:
	static void set_settings(const ObjectID &p_node, const Snapshot &p_snapshot);

	// The editor only draws when something changes, but the GI converges over frames: after the camera moves or the
	// scene changes it asks for this many more frames (unsettle), which the node draws while settling() is true.
	static void unsettle(int p_frames = 90) { settle.store(p_frames); }
	static bool settling() { return settle.fetch_sub(1) > 0; }
	static void remove_settings(const ObjectID &p_node);

	static void attach_world(World3D *p_world);
	// Whether a PXTGI3D delivers GI in this world (a scene capture of it can be lit by PXTGI too).
	static bool has_world(const ObjectID &p_world) { return worlds.has(p_world); }
	static void detach_world(const ObjectID &p_world);
	static void install(World3D *p_world, Camera3D *p_camera);

	static Ref<PhysXGIEffect> get_effect(const ObjectID &p_world);
	static void free_shared();

	PhysXGIEffect();
	~PhysXGIEffect();
};
