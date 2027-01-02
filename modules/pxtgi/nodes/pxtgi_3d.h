/**************************************************************************/
/*  pxtgi_3d.h                                                            */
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

#include "physx_gi_effect.h"

#include "core/templates/hash_map.h"
#include "core/templates/hash_set.h"
#include "core/templates/local_vector.h"
#include "core/variant/typed_array.h"
#include "scene/3d/node_3d.h"
#include "scene/resources/3d/shape_3d.h"
#include "scene/resources/environment.h"
#include "scene/resources/immediate_mesh.h"

// PXTGI (experimental): the module's own per-pixel global illumination, traced on screen and then against the physics
// shapes, delivered through Forward+'s stock GI path: PhysXGIEffect writes Godot's per-pixel GI buffer before the
// opaque pass (COMPOSITOR_EFFECT_FLAG_PROVIDES_GI), and every opaque surface multiplies it by its albedo.
class CollisionShape3D;
class MeshInstance3D;

class PXTGI3D : public Node3D {
	GDCLASS(PXTGI3D, Node3D);

	// Where every node's primitives and geometry versions come from: the GPU side has one set of buffers and uploads
	// only when the version it's handed differs from the last, so two nodes (two editor tabs, one leaving the world)
	// counting each from 0 could hand it the same number for different data, and keep the other scene's buffers.
	static uint64_t versions;

	float intensity = 1.0f;
	float world_ray_distance = 60.0f;
	int debug = 0;
	static constexpr int DEBUG_GI_ONLY = 6;
	static constexpr int DEBUG_SHADOW_MASK = 7; // the traced shadows (every light's multiplied), drawn as GI Only is
	bool gi_only_drawn = false; // the viewport shows its GI buffer for the GI Only debug mode
	int debug_view = 0;
	bool measure_passes = false;
	int hardware_rays = 0;
	Vector<Vector2i> mesh_ranges; // Snapshot's
	Vector<Vector3i> dynamic_mesh_ranges;
	// The cache view's overlay (an internal child, drawn over everything).
	MeshInstance3D *debug_mesh = nullptr; // in the editor
	Ref<ImmediateMesh> debug_lines;
	RID debug_canvas_item; // in a running game: drawn on the viewport's canvas, away from exposure and glow
	uint32_t history_serial = 0;
	bool cache_reset = false;
	bool multi_bounce = true;
	bool path_traced_reference = false;
	bool traced_shadows = true;
	// The lights whose shadows this node has the renderer trace instead of mapping (their RenderingServer lights).
	HashSet<RID> traced_shadow_lights;
	int update_fraction = 8;
	int trace_resolution = 2;
	int rays_per_texel = 16;
	int emissive_lights = 0;
	float filter_width = 1.0f;
	int cache_history = 32;
	int reflection_mode = 2;
	float reflection_screen_distance = 24.0f;
	float reflection_cutoff = 0.5f;
	int fog_resolution = 8;
	bool fog_traced = true;
	int fog_steps = 16;
	bool fog_sun_map = true;
	int traced_mesh_triangles = 12000;
	float traced_mesh_full_distance = 5.0f;
	ObjectID attached_world;

	// The collision shapes found in the scene (rescanned now and then), each with its body's albedo and emission;
	// and emissive meshes outside any body, which stand in as their bounding box (mesh_proxy).
	struct ShapeEntry {
		ObjectID shape_node;
		Color albedo;
		Color emission;
		// Where on the shape the glow is (in its own frame): its mesh's glowing surface's box, a little grown. A hit
		// outside it doesn't glow (a pot's thin light strip lights only its band, not the pot). Unset: all of it.
		bool glow_region_set = false;
		AABB glow_region;
		bool may_glow = false; // glows, or may once its material's emission energy is turned up: kept among the emissives
		bool mesh_proxy = false;
		bool fixed = false; // a static body's shape (not animatable): a reflection probe's capture of it stays true
		ObjectID shape_resource; // a collision shape's Shape3D when found: another one means finding the shapes again
		// Hulls and meshes: their type (4, 5), where their geometry starts in the geometry buffer, their local bounds.
		int geometry_type = 0;
		uint64_t geometry_key = 0; // its block in geometry_blocks
		int geometry_a = 0;
		int geometry_b = 0;
		int geometry_looks = -1; // a mesh's triangles' looks (GeometryBlock), -1: none
		AABB local_bounds;
		// Where the shape sits on its body and what it is (type, extents), read from its node when last checked: the
		// shapes of a body PhysX moved are placed from the body's own pose, without the scene tree.
		bool posed = false;
		Transform3D in_body;
		float type = 0.0f;
		Vector3 extents;
		int traced = -1; // a skinned mesh traced as its triangles (its index in traced_meshes), not a collision shape
		// A mesh traced as its triangles where it stands: its levels (static_levels, 0: not one), the one traced now, and
		// the node whose "pxtgi_traced" budget it takes (itself when none).
		uint64_t mesh_levels = 0;
		int level = 0;
		ObjectID root;
		bool glow_traced = false; // a shape whose body's glowing mesh is traced: its glow is the mesh's, not its own
		// A mesh with a visibility range or parent (HLOD): left out while Godot doesn't draw it at this distance.
		bool ranged = false;
		bool range_hidden = false;
		ObjectID range_parent;
	};
	// A shown skinned mesh, traced as its triangles (unless a "pxtgi_traced" false says not to), at a level of detail
	// picked by its character's distance from the camera: skinned on the CPU into world space when its pose changes, its
	// tree built once at rest and refit to the pose. Each triangle carries its color (its surface's albedo, by its texture
	// where the material has one), so a mirror shows the character's own shape and colors.
	struct TracedLevel {
		LocalVector<Vector3> rest; // the vertices the triangles use, in the mesh's space
		LocalVector<int> bones; // influences per vertex, as many as weights: skin bind indices
		LocalVector<float> weights;
		int influences = 4;
		LocalVector<int> corners; // three per triangle, in the tree's leaf order: indices into rest
		Vector<float> nodes; // the tree at rest, as built (8 floats a node)
		Vector<float> triangles; // 12 floats a triangle: three corners, each w its color channel plus 1 (0: none)
		Vector<float> looks; // 8 floats a triangle: its textures and normals, for mirrors (triangle_looks)
	};
	// A mesh resource with its materials, read once and shared by its instances: [0] every triangle, then each of its
	// LODs (every surface at its LOD k, or its coarsest).
	struct TracedBuild {
		LocalVector<TracedLevel> levels;
	};
	HashMap<uint64_t, TracedBuild> traced_builds; // kept across rescans (building one reads the mesh)
	struct TracedMesh {
		ObjectID mesh;
		ObjectID root; // its character (traced_root): its distance picks the level
		uint64_t build = 0; // in traced_builds
		int level = 1;
		float share = 1.0f; // its triangles' share of its root's (at full detail)
		AABB bounds; // world space, this frame's
		int at = 0; // where its tree starts in dynamic_geometry (floats)
		int packed_floats = 0; // the tree's, there; its triangles follow
		uint32_t pose = 0; // its bones' poses when last skinned (0: not skinned where it's laid out)
	};
	LocalVector<TracedMesh> traced_meshes;
	uint64_t _traced_build(MeshInstance3D *p_mesh);
	HashMap<ObjectID, int> mesh_texture_layers;
	Vector<Vector<uint8_t>> mesh_textures; // PhysXGIEffect::Snapshot's
	int _mesh_texture(ObjectID p_texture, const Ref<Image> &p_image);
	bool _build_traced(MeshInstance3D *p_mesh, TracedBuild &r_build);
	enum SkinResult {
		SKIN_NOT_DRAWN,
		SKIN_SAME,
		SKIN_MOVED,
	};
	SkinResult _skin_traced(TracedMesh &r_traced, float *r_nodes, float *r_triangles);
	int _traced_level(const TracedMesh &p_traced, const Vector3 &p_eye) const;
	void _lay_out_traced();
	HashSet<ObjectID> traced_nodes; // the meshes traced since the last rescan: their flag changing means finding them again
	HashSet<ObjectID> static_nodes; // the meshes static_root took at the last rescan, likewise
	Vector<float> dynamic_geometry; // the traced meshes' trees and triangles, after the static geometry
	uint64_t dynamic_version = 0;
	// Hull planes, or a mesh's tree and triangles, built once per shape resource.
	struct GeometryBlock {
		int type = 0;
		Vector<float> planes; // hull: normal, offset
		Vector<float> nodes; // mesh: its tree, packed (indices relative to the mesh)
		Vector<float> triangles; // mesh: 12 floats a triangle (three corners, padded)
		Vector<float> looks; // a traced mesh's with textures: 8 floats a triangle (triangle_looks)
		AABB bounds;
		bool cut = false; // mesh: its body's glass is left out
	};
	HashMap<uint64_t, GeometryBlock> geometry_blocks; // by its shape's instance id, or that and the glass left out
	HashMap<uint64_t, LocalVector<int>> static_levels; // a mesh's triangles at each level, by _static_build's key (empty: none)
	static uint64_t static_level_key(uint64_t p_base, int p_level) { return hash_murmur3_one_64(uint64_t(p_level), p_base); }
	uint64_t _static_build(MeshInstance3D *p_mesh);
	HashMap<ObjectID, bool> range_shown; // each ranged node's last state, for the margins' hysteresis
	int _range_state(Node *p_node, const Vector3 &p_eye, HashMap<ObjectID, int> &r_known);
	Vector<float> geometry;
	uint64_t geometry_version = 0;
	HashMap<uint64_t, Vector3i> geometry_placed; // where each block is in geometry: ShapeEntry's geometry_a, geometry_b, geometry_looks
	LocalVector<uint64_t> glass_wholes; // the blocks, whole, of the meshes with glass

	const GeometryBlock *_geometry_for(const CollisionShape3D *p_node, uint64_t &r_key, bool p_whole = false);
	LocalVector<ShapeEntry> shapes;
	LocalVector<ObjectID> suns; // every DirectionalLight3D: the brightest one drawn on surfaces is the sun, chosen each frame
	uint32_t last_hash = 0; // what was published last: a change means the GI has to converge again
	// What gives off light (which lights and emitters, how bright; not where, as moving lamps change it every frame),
	// and how many frames ago that last changed: the GI follows quickly for a while after.
	uint32_t last_sources_hash = 0;
	int light_change_age = 0;
	LocalVector<ObjectID> omnis;
	LocalVector<ObjectID> spots;
	LocalVector<ObjectID> probes; // ReflectionProbes: where they override the GI, it isn't traced
	uint32_t shape_signature = 0; // the shapes found by the last rescan: a change means rebuilding the tree

	// The nodes the GI keeps track of (lights, reflection probes, the collision shapes of bodies, meshes outside any
	// body): found by one walk of the scene when PXTGI starts, then kept up to date from the scene tree's node_added and
	// node_removed, so finding the shapes again never walks the whole scene.
	HashSet<ObjectID> tracked;
	ObjectID tracked_root; // the node they were found under (the edited scene in the editor); none: walk again
	HashMap<ObjectID, ObjectID> viewport_worlds; // the viewports under it and their worlds: only nodes in this node's are tracked
	bool tracked_changed = true; // a tracked node came or went (or a look or shape changed): find the shapes again
	int frames_since_rescan = 0;
	// Each tracked shape's and mesh's look (albedo, emission), worked out once and then again each frame for those that
	// glow or may glow, and for a slice of the rest (all in about a second), so a changed material reaches the GI
	// without a pause.
	HashMap<ObjectID, Pair<Color, Color>> looks;
	HashMap<ObjectID, uint32_t> glass_of; // a triangle mesh shape's body's see-through surfaces (glass_signature)
	LocalVector<ObjectID> look_order;
	LocalVector<ObjectID> glow_order;
	uint32_t look_cursor = 0;
	HashMap<ObjectID, int> entry_of; // a shape node's index in shapes
	uint32_t verify_cursor = 0;

	void _track_all(Node *p_root);
	void _node_added(Node *p_node);
	void _node_removed(Node *p_node);
	Node *_scan_root() const;
	Pair<Color, Color> _look_of(Node *p_node) const;
	void _restyle_slice(LocalVector<int> &r_changed);

	// Each shape's GPU record and world bounds (in shape order), kept between frames: only what moved is rewritten,
	// and the tree is refit rather than rebuilt.
	LocalVector<float> entry_floats;
	LocalVector<AABB> entry_bounds;
	LocalVector<uint8_t> entry_valid;
	HashMap<ObjectID, LocalVector<int>> body_entries; // a physics body's shapes, by its node
	// The poses of the PhysX bodies awake in the physics steps since the last frame, by their nodes: read during
	// physics process, where the space may be read even with physics on its own thread.
	HashMap<ObjectID, Transform3D> moved_poses;
	LocalVector<int> proxy_entries; // emissive meshes outside any body: checked every frame
	// Whether the shapes include triangle meshes (found at the last rescan), and whether the tree was last built for
	// them: leaves of one shape, the meshes walked in the same loop as the shapes (Snapshot::mesh_walk).
	bool mesh_shapes = false;
	bool tree_mesh_walk = false;
	LocalVector<int> emissive_entries; // shapes that give off light: sampled directly
	// A mesh resource's surfaces' area-weighted mean normals (their length: how much of the surface faces that way),
	// for which way a flat glow faces.
	HashMap<ObjectID, Vector<Vector3>> surface_normals;
	HashSet<int> chosen_emissives; // the emissives sampled directly last frame (shape indices): a head start this one
	HashSet<int> lit_emissives; // those of them lit as lights last frame: a further head start
	struct EmissiveSurface {
		ObjectID mesh; // Unset: the shape's own box.
		AABB bounds;
	};
	HashMap<int, EmissiveSurface> emissive_surfaces;
	MeshInstance3D *_emissive_mesh(int p_index, int &r_surface) const;
	bool _emissive_frame(int p_index, Transform3D &r_to_world, AABB &r_local);
	Vector3 _emissive_facing(int p_index);
	LocalVector<float> ordered_floats; // the records in the tree's leaf order
	LocalVector<float> tree_nodes;
	LocalVector<int> leaf_order; // leaf slot -> shape
	LocalVector<int> entry_slot; // shape -> leaf slot (-1: not in the tree)
	Vector<float> published_primitives;
	Vector<float> published_nodes;
	int published_count = 0;
	uint64_t primitives_version = 0;
	int moves_since_build = 0;
	// The shapes that moved lately, each with its bounds over the last MOVER_TRAIL frames; dropped MOVER_KEEP frames
	// after it last moved.
	static constexpr int MOVER_TRAIL = 8;
	static constexpr int MOVER_KEEP = 16;
	struct Mover {
		int entry = -1;
		AABB trail[MOVER_TRAIL];
		int still = 0; // frames since it last moved
	};
	LocalVector<Mover> movers;
	uint32_t mover_frame = 0;

	void _rescan();
	bool _shape_frame(int p_index, Transform3D &r_to_world, float &r_type, Vector3 &r_extents) const;
	void _pack_entry(int p_index, const Transform3D &p_to_world, float p_type, const Vector3 &p_extents, float *r_out, AABB &r_bounds) const;
	bool _write_entry(int p_index, float *r_out, AABB &r_bounds) const;
	bool _refresh_entry(int p_index, float *r_out, AABB &r_bounds);
	bool _entry_frame(int p_index, Transform3D &r_to_world, AABB &r_local) const;
	void _update_primitives(PhysXGIEffect::Snapshot &r_snapshot, const Vector3 &p_eye);

	static void _set_traced_shadow(RID p_light, bool p_traced);
	void _update_traced_shadows();

	bool active = false; // in the world and visible: delivering the GI
	void _activate();
	void _deactivate();
	void _attach();
	void _detach();
	void _publish();
	void _draw_debug();
	void _clear_debug();

protected:
	void _notification(int p_what);
	static void _bind_methods();

public:
	PackedStringArray get_configuration_warnings() const override;

	void set_intensity(float p_value) { intensity = MAX(p_value, 0.0f); }
	float get_intensity() const { return intensity; }
	void set_world_ray_distance(float p_value) { world_ray_distance = MAX(p_value, 0.1f); }
	float get_world_ray_distance() const { return world_ray_distance; }
	void set_update_fraction(int p_value);
	int get_update_fraction() const { return update_fraction; }
	void set_trace_resolution(int p_value) { trace_resolution = CLAMP(p_value, 0, 2); }
	int get_trace_resolution() const { return trace_resolution; }
	void set_rays_per_texel(int p_value) { rays_per_texel = CLAMP(p_value, 1, 128); }
	int get_rays_per_texel() const { return rays_per_texel; }
	void set_emissive_lights(int p_value) { emissive_lights = CLAMP(p_value, 0, PhysXGIEffect::Snapshot::MAX_EMISSIVE_LIGHTS); }
	int get_emissive_lights() const { return emissive_lights; }
	void set_filter_width(float p_value) { filter_width = CLAMP(p_value, 0.0f, 8.0f); }
	float get_filter_width() const { return filter_width; }
	void set_cache_history(int p_value) { cache_history = CLAMP(p_value, 1, 256); }
	int get_cache_history() const { return cache_history; }
	void set_multi_bounce(bool p_value) { multi_bounce = p_value; }
	bool get_multi_bounce() const { return multi_bounce; }
	void set_path_traced_reference(bool p_value) { path_traced_reference = p_value; }
	bool get_path_traced_reference() const { return path_traced_reference; }
	void set_traced_shadows(bool p_value) { traced_shadows = p_value; }
	bool get_traced_shadows() const { return traced_shadows; }
	void set_reflection_mode(int p_value) {
		reflection_mode = CLAMP(p_value, 0, 3);
		update_configuration_warnings();
	}
	int get_reflection_mode() const { return reflection_mode; }
	void set_reflection_roughness_cutoff(float p_value) { reflection_cutoff = CLAMP(p_value, 0.0f, 1.0f); }
	float get_reflection_roughness_cutoff() const { return reflection_cutoff; }
	void set_reflection_screen_distance(float p_value) { reflection_screen_distance = MAX(p_value, 0.1f); }
	float get_reflection_screen_distance() const { return reflection_screen_distance; }
	void set_fog_resolution(int p_value);
	int get_fog_resolution() const { return fog_resolution; }
	void set_fog_traced(bool p_value) { fog_traced = p_value; }
	bool get_fog_traced() const { return fog_traced; }
	void set_fog_steps(int p_value) { fog_steps = CLAMP(p_value, 2, 16); }
	int get_fog_steps() const { return fog_steps; }
	void set_fog_sun_map(bool p_enabled) { fog_sun_map = p_enabled; }
	bool is_fog_sun_map_enabled() const { return fog_sun_map; }
	void set_traced_mesh_triangles(int p_value) { traced_mesh_triangles = MAX(p_value, 100); }
	int get_traced_mesh_triangles() const { return traced_mesh_triangles; }
	void set_traced_mesh_full_distance(float p_value) { traced_mesh_full_distance = MAX(p_value, 0.5f); }
	float get_traced_mesh_full_distance() const { return traced_mesh_full_distance; }
	void set_debug(int p_value) { debug = p_value; }
	int get_debug() const { return debug; }
	void set_hardware_rays(int p_value) { hardware_rays = CLAMP(p_value, 0, 2); }
	int get_hardware_rays() const { return hardware_rays; }
	void set_measure_passes(bool p_value) { measure_passes = p_value; }
	bool get_measure_passes() const { return measure_passes; }
	void set_debug_view(int p_value);
	int get_debug_view() const { return debug_view; }
	void reset_history(bool p_cache = false);
	Dictionary get_debug_stats() const;
};
