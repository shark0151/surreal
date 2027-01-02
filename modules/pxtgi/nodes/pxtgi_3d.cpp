/**************************************************************************/
/*  pxtgi_3d.cpp                                                          */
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

#include "pxtgi_3d.h"

#include "../godot_physx_render_thread.h"
#include "physx_gi_effect.h"

#include "core/config/engine.h"
#include "core/config/project_settings.h"
#include "core/io/file_access.h"
#include "core/math/convex_hull.h"
#include "core/math/geometry_3d.h"
#include "core/math/triangle_mesh.h"
#include "core/object/callable_mp.h"
#include "core/templates/hashfuncs.h"
#include "scene/3d/camera_3d.h"
#include "scene/3d/light_3d.h"
#include "scene/3d/mesh_instance_3d.h"
#include "scene/3d/physics/animatable_body_3d.h"
#include "scene/3d/physics/area_3d.h"
#include "scene/3d/physics/collision_object_3d.h"
#include "scene/3d/physics/collision_shape_3d.h"
#include "scene/3d/physics/physical_bone_3d.h"
#include "scene/3d/reflection_probe.h"
#include "scene/3d/skeleton_3d.h"
#include "scene/3d/world_environment.h"
#include "scene/main/scene_tree.h"
#include "scene/main/viewport.h"
#include "scene/main/window.h"
#include "scene/resources/3d/box_shape_3d.h"
#include "scene/resources/compressed_texture.h"
#include "scene/resources/3d/capsule_shape_3d.h"
#include "scene/resources/3d/concave_polygon_shape_3d.h"
#include "scene/resources/3d/convex_polygon_shape_3d.h"
#include "scene/resources/3d/cylinder_shape_3d.h"
#include "scene/resources/3d/height_map_shape_3d.h"
#include "scene/resources/3d/sphere_shape_3d.h"
#include "scene/resources/3d/world_3d.h"
#include "scene/resources/material.h"
#include "scene/resources/world_2d.h"

#ifdef TOOLS_ENABLED
#include "editor/scene/3d/node_3d_editor_plugin.h"
#include "editor/scene/3d/node_3d_editor_viewport.h"
#include "main/main.h"
#endif
#include "servers/rendering/renderer_rd/environment/gi.h"
#include "servers/rendering/renderer_rd/renderer_scene_render_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/light_storage.h"
#include "servers/rendering/rendering_device_binds.h"
#include "servers/rendering/rendering_server.h"

#include <algorithm>

uint64_t PXTGI3D::versions = 0;

void PXTGI3D::_attach() {
	if (attached_world.is_valid() || !is_inside_world()) {
		return;
	}
	World3D *world = get_world_3d().ptr();
	if (world == nullptr) {
		return;
	}
	PhysXGIEffect::attach_world(world);
	attached_world = world->get_instance_id();
}

// In the world and visible: deliver the GI.
void PXTGI3D::_activate() {
	if (active) {
		return;
	}
	active = true;
	_attach();
	// What's tracked is found by one walk on the first update, then kept up to date from the tree's signals.
	tracked_root = ObjectID();
	get_tree()->connect("node_added", callable_mp(this, &PXTGI3D::_node_added));
	get_tree()->connect("node_removed", callable_mp(this, &PXTGI3D::_node_removed));
	set_process_internal(true);
	set_physics_process_internal(true);
}

// Out of the world or hidden: Godot's own GI back.
void PXTGI3D::_deactivate() {
	if (!active) {
		return;
	}
	active = false;
	_update_traced_shadows();
	_clear_debug();
	set_process_internal(false);
	set_physics_process_internal(false);
	moved_poses.clear();
	get_tree()->disconnect("node_added", callable_mp(this, &PXTGI3D::_node_added));
	get_tree()->disconnect("node_removed", callable_mp(this, &PXTGI3D::_node_removed));
	tracked.clear();
	viewport_worlds.clear();
	looks.clear();
	tracked_root = ObjectID();
	_detach();
}

void PXTGI3D::_detach() {
	PhysXGIEffect::remove_settings(get_instance_id());
	if (attached_world.is_valid()) {
		PhysXGIEffect::detach_world(attached_world);
		attached_world = ObjectID();
	}
}

namespace {

// A surface that stops less of the light than this is see-through: the GI's rays pass it.
constexpr float SEE_THROUGH_OPACITY = 0.5f;

// Textures' average colors, worked out once each (forgotten whenever the GI walks the scene again, so the map
// doesn't keep growing with textures long gone).
HashMap<ObjectID, Color> texture_averages;

// An imported texture's largest mip of at most p_side pixels a side, read from its file: a 4K albedo's full image would
// be read back from the GPU and decompressed whole. Null when the file can't be read that way.
Ref<Image> texture_mip(const Ref<Texture2D> &p_texture, int p_side) {
	const Ref<CompressedTexture2D> compressed = p_texture;
	if (compressed.is_null()) {
		return Ref<Image>();
	}
	Ref<FileAccess> f = FileAccess::open(compressed->get_load_path(), FileAccess::READ);
	if (f.is_null()) {
		return Ref<Image>();
	}
	uint8_t magic[4];
	f->get_buffer(magic, 4);
	if (magic[0] != 'G' || magic[1] != 'S' || magic[2] != 'T' || magic[3] != '2') {
		return Ref<Image>();
	}
	f->seek(32); // version, size, flags, mipmap limit, reserved
	const uint32_t data_format = f->get_32();
	const int w = f->get_16();
	const int h = f->get_16();
	const int mipmaps = int(f->get_32());
	const Image::Format format = Image::Format(f->get_32());
	if (w <= 0 || h <= 0 || format >= Image::FORMAT_MAX) {
		return Ref<Image>();
	}
	int level = 0;
	while (level < mipmaps && MAX(w >> level, h >> level) > p_side) {
		level++;
	}
	Ref<Image> image;
	if (data_format == CompressedTexture2D::DATA_FORMAT_IMAGE) {
		int mw = 0;
		int mh = 0;
		const int64_t offset = Image::get_image_mipmap_offset_and_dimensions(w, h, format, level, mw, mh);
		Vector<uint8_t> data;
		data.resize(Image::get_image_data_size(mw, mh, format, false));
		f->seek(f->get_position() + offset);
		if (f->get_buffer(data.ptrw(), data.size()) != uint64_t(data.size())) {
			return Ref<Image>();
		}
		image = Image::create_from_data(mw, mh, false, format, data);
	} else if (data_format == CompressedTexture2D::DATA_FORMAT_PNG || data_format == CompressedTexture2D::DATA_FORMAT_WEBP) {
		for (int i = 0; i <= level; i++) { // each mip stored on its own, after its size
			const uint32_t size = f->get_32();
			if (i < level) {
				f->seek(f->get_position() + size);
				continue;
			}
			Vector<uint8_t> data;
			data.resize(size);
			f->get_buffer(data.ptrw(), size);
			if (data_format == CompressedTexture2D::DATA_FORMAT_PNG && Image::png_unpacker) {
				image = Image::png_unpacker(data);
			} else if (data_format == CompressedTexture2D::DATA_FORMAT_WEBP && Image::webp_unpacker) {
				image = Image::webp_unpacker(data);
			}
		}
	}
	if (image.is_valid() && image->is_compressed()) {
		image->decompress();
	}
	return image.is_valid() && !image->is_empty() && !image->is_compressed() ? image : Ref<Image>();
}

// A texture's average colour (linear), weighted by its alpha (the holes of a cut-out leaf are not its colour), and its
// average alpha.
Color texture_average(const Ref<Texture2D> &p_texture) {
	HashMap<ObjectID, Color> &known = texture_averages;
	if (const Color *c = known.getptr(p_texture->get_instance_id())) {
		return *c;
	}
	Color average(1, 1, 1);
	Ref<Image> image = texture_mip(p_texture, 64);
	if (image.is_null()) {
		image = p_texture->get_image();
		if (image.is_valid() && !image->is_empty()) {
			image = image->duplicate();
			if (image->is_compressed()) {
				image->decompress();
			}
		}
	}
	if (image.is_valid() && !image->is_empty()) {
		const int w = image->get_width();
		const int h = image->get_height();
		Color sum(0, 0, 0, 0);
		Color weighted(0, 0, 0, 0);
		for (int y = 0; y < 32; y++) {
			for (int x = 0; x < 32; x++) {
				const Color c = image->get_pixel((x * 2 + 1) * w / 64, (y * 2 + 1) * h / 64).srgb_to_linear();
				sum += c;
				weighted += Color(c.r, c.g, c.b, 1.0f) * c.a;
			}
		}
		average = sum / 1024.0f;
		if (weighted.a > 0.0f) {
			average = Color(weighted.r / weighted.a, weighted.g / weighted.a, weighted.b / weighted.a, average.a);
		}
	}
	known.insert(p_texture->get_instance_id(), average);
	return average;
}

// The metadata names, made once: a StringName from a string looks the name up in the global table each time, and the
// looks are read again a slice every frame.
const StringName &meta_traced() {
	static const StringName name = "pxtgi_traced";
	return name;
}

// The body a traced mesh is in (the nearest above it): its own shapes give way to the mesh.
const CollisionObject3D *traced_body(const MeshInstance3D *p_mesh) {
	for (const Node *node = p_mesh->get_parent(); node != nullptr; node = node->get_parent()) {
		if (const CollisionObject3D *body = Object::cast_to<CollisionObject3D>(node)) {
			return Object::cast_to<Area3D>(body) || Object::cast_to<PhysicalBone3D>(body) ? nullptr : body;
		}
	}
	return nullptr;
}

// The node a shown skinned mesh is traced for, as its character: the nearest with a "pxtgi_traced" in its metadata
// (itself or an ancestor), else its body, else its skeleton. None when that "pxtgi_traced" is false.
Node *traced_root(const MeshInstance3D *p_mesh) {
	if (p_mesh->get_mesh().is_null() || p_mesh->get_skin_reference().is_null() || !p_mesh->is_visible_in_tree()) {
		return nullptr;
	}
	for (Node *node = const_cast<MeshInstance3D *>(p_mesh); node != nullptr; node = node->get_parent()) {
		if (node->has_meta(meta_traced())) {
			return bool(node->get_meta(meta_traced())) ? node : nullptr;
		}
	}
	if (const CollisionObject3D *body = traced_body(p_mesh)) {
		return const_cast<CollisionObject3D *>(body);
	}
	MeshInstance3D *mesh = const_cast<MeshInstance3D *>(p_mesh);
	Node *skeleton = mesh->get_node_or_null(mesh->get_skeleton_path());
	return skeleton ? skeleton : mesh;
}

bool wants_traced(const MeshInstance3D *p_mesh) {
	return traced_root(p_mesh) != nullptr;
}

// A traced root's triangles up close: its "pxtgi_traced" if a number, else p_default.
int traced_budget(const Node *p_root, int p_default) {
	const Variant value = p_root->get_meta(meta_traced(), true);
	return value.get_type() == Variant::INT && int(value) > 1 ? int(value) : p_default;
}

// The node a mesh traced where it stands (not skinned) takes its "pxtgi_traced" budget from: the nearest with one,
// else itself. None when that one says false, or the mesh is skinned or kept out of GI.
Node *static_root(const MeshInstance3D *p_mesh) {
	if (p_mesh->get_mesh().is_null() || p_mesh->get_skin_reference().is_valid() || p_mesh->get_gi_mode() == GeometryInstance3D::GI_MODE_DISABLED) {
		return nullptr;
	}
	for (Node *node = const_cast<MeshInstance3D *>(p_mesh); node != nullptr; node = node->get_parent()) {
		if (node->has_meta(meta_traced())) {
			return bool(node->get_meta(meta_traced())) ? node : nullptr;
		}
	}
	return const_cast<MeshInstance3D *>(p_mesh);
}

// Whether a collision shape is covered by the given traced meshes' boxes (world space): together they span at least
// half its bounds along its two longest axes (a floor's plane mesh covers its slab). Those meshes then stand for it;
// a shape they don't cover (a car's hull, with only its driver traced) stays.
bool covered_by(const CollisionShape3D *p_shape, const LocalVector<AABB> &p_boxes) {
	const Ref<Shape3D> shape = p_shape->get_shape();
	if (shape.is_null() || shape->get_debug_mesh().is_null()) {
		return false;
	}
	const AABB bounds = p_shape->get_global_transform().xform(shape->get_debug_mesh()->get_aabb()).grow(0.01f);
	AABB spanned;
	bool any = false;
	for (const AABB &box : p_boxes) {
		const AABB part = bounds.intersection(box.grow(0.01f));
		if (part.size.x > 0.0f && part.size.y > 0.0f && part.size.z > 0.0f) {
			spanned = any ? spanned.merge(part) : part;
			any = true;
		}
	}
	if (!any) {
		return false;
	}
	const int shortest = bounds.get_shortest_axis_index();
	for (int a = 0; a < 3; a++) {
		if (a != shortest && spanned.size[a] < 0.5f * bounds.size[a]) {
			return false;
		}
	}
	return true;
}

const StringName &meta_albedo() {
	static const StringName name = "pxtgi_albedo";
	return name;
}

const StringName &meta_emission() {
	static const StringName name = "pxtgi_emission";
	return name;
}

// The light a material gives off (linear; emission times its energy, in the units Godot adds it to the frame; an
// emission texture by its average). A material Godot can't read the glow of (a ShaderMaterial) can say it with a
// "pxtgi_emission" Color in its metadata.
Color material_glow(const Ref<Material> &p_material) {
	if (p_material.is_null()) {
		return Color(0, 0, 0);
	}
	if (p_material->has_meta(meta_emission())) {
		Color glow = Color(p_material->get_meta(meta_emission())).srgb_to_linear();
		glow.a = 1.0f;
		return glow;
	}
	Ref<BaseMaterial3D> material = p_material;
	if (material.is_null() || !material->get_feature(BaseMaterial3D::FEATURE_EMISSION)) {
		return Color(0, 0, 0);
	}
	const Color base = material->get_emission().srgb_to_linear();
	Ref<Texture2D> texture = material->get_texture(BaseMaterial3D::TEXTURE_EMISSION);
	Color glow = base;
	if (texture.is_valid()) {
		const Color average = texture_average(texture);
		glow = material->get_emission_operator() == BaseMaterial3D::EMISSION_OP_ADD ? base + average : base * average;
	}
	glow.a = 1.0f;
	// With physical light units Godot also scales it by the material's intensity in nits.
	const bool physical = GLOBAL_GET_CACHED(bool, "rendering/lights_and_shadows/use_physical_light_units");
	return glow * material->get_emission_energy_multiplier() * (physical ? material->get_emission_intensity() : 1.0f);
}

// A light's colour times its strength, in the trace's units: Godot's light energy over pi (Godot scales a light by pi
// without physical light units). With them, Godot scales it by its intensity instead: lux for the sun, lumens over 4 pi
// for an omni light and over pi for a spot.
Color light_strength(const Light3D *p_light) {
	Color color = p_light->get_color().srgb_to_linear();
	float strength = p_light->get_param(Light3D::PARAM_ENERGY);
	if (GLOBAL_GET_CACHED(bool, "rendering/lights_and_shadows/use_physical_light_units")) {
		const float intensity = p_light->get_param(Light3D::PARAM_INTENSITY);
		if (Object::cast_to<DirectionalLight3D>(p_light)) {
			strength *= intensity / Math::PI;
		} else if (Object::cast_to<OmniLight3D>(p_light)) {
			strength *= intensity / (4.0f * Math::PI * Math::PI);
		} else {
			strength *= intensity / (Math::PI * Math::PI);
		}
		// Godot colors them by their temperature as well.
		color *= p_light->get_correlated_color().srgb_to_linear();
	}
	return color * strength;
}

// The material a mesh's surface is drawn with, as MeshInstance3D::get_active_material() gives it but without its error
// when the mesh has gained surfaces the MeshInstance3D hasn't caught up with yet (a mesh being reloaded in the editor).
Ref<Material> surface_material(const MeshInstance3D *p_mesh, int p_surface) {
	if (p_mesh->get_material_override().is_valid()) {
		return p_mesh->get_material_override();
	}
	if (p_surface < p_mesh->get_surface_override_material_count() && p_mesh->get_surface_override_material(p_surface).is_valid()) {
		return p_mesh->get_surface_override_material(p_surface);
	}
	const Ref<Mesh> mesh = p_mesh->get_mesh();
	return mesh.is_valid() && p_surface < mesh->get_surface_count() ? mesh->surface_get_material(p_surface) : Ref<Material>();
}

// The area of each of a mesh's surfaces, worked out once each (reading a mesh's triangles back is slow; forgotten
// whenever the GI walks the scene again, like the texture averages).
HashMap<ObjectID, Vector<float>> surface_areas;

const Vector<float> &mesh_surface_areas(const Ref<Mesh> &p_mesh) {
	if (const Vector<float> *areas = surface_areas.getptr(p_mesh->get_instance_id())) {
		if (areas->size() == p_mesh->get_surface_count()) {
			return *areas;
		}
	}
	Vector<float> areas;
	for (int s = 0; s < p_mesh->get_surface_count(); s++) {
		float area = 0.0f;
		if (p_mesh->surface_get_primitive_type(s) == Mesh::PRIMITIVE_TRIANGLES) {
			const Array arrays = p_mesh->surface_get_arrays(s);
			const PackedVector3Array vertices = arrays[Mesh::ARRAY_VERTEX];
			const PackedInt32Array indices = arrays[Mesh::ARRAY_INDEX];
			const Vector3 *v = vertices.ptr();
			const int n = vertices.size();
			if (indices.is_empty()) {
				for (int i = 0; i + 2 < n; i += 3) {
					area += (v[i + 1] - v[i]).cross(v[i + 2] - v[i]).length();
				}
			} else {
				const int *idx = indices.ptr();
				for (int i = 0; i + 2 < indices.size(); i += 3) {
					if (idx[i] < n && idx[i + 1] < n && idx[i + 2] < n) {
						area += (v[idx[i + 1]] - v[idx[i]]).cross(v[idx[i + 2]] - v[idx[i]]).length();
					}
				}
			}
		}
		areas.push_back(area * 0.5f);
	}
	return surface_areas.insert(p_mesh->get_instance_id(), areas)->value;
}

// How much of the light a surface stops: 1 unless it's drawn see-through, then its albedo's alpha (its texture's average
// included). A "pxtgi_albedo" tag's alpha says it for a material Godot can't read (a ShaderMaterial's glass). Cut-out
// surfaces (alpha scissor or hash: leaves, fences) count as solid.
float material_opacity(const Ref<Material> &p_material) {
	if (p_material.is_null()) {
		return 1.0f;
	}
	const float tag = p_material->has_meta(meta_albedo()) ? Color(p_material->get_meta(meta_albedo())).a : 1.0f;
	const Ref<BaseMaterial3D> base = p_material;
	if (base.is_null()) {
		return tag;
	}
	const BaseMaterial3D::BlendMode blend = base->get_blend_mode();
	if (blend == BaseMaterial3D::BLEND_MODE_ADD || blend == BaseMaterial3D::BLEND_MODE_SUB || blend == BaseMaterial3D::BLEND_MODE_MUL) {
		return 0.0f; // only changes what is behind it
	}
	const BaseMaterial3D::Transparency transparency = base->get_transparency();
	if (transparency != BaseMaterial3D::TRANSPARENCY_ALPHA && transparency != BaseMaterial3D::TRANSPARENCY_ALPHA_DEPTH_PRE_PASS) {
		return tag;
	}
	float opacity = tag * base->get_albedo().a;
	const Ref<Texture2D> texture = base->get_texture(BaseMaterial3D::TEXTURE_ALBEDO);
	if (opacity >= SEE_THROUGH_OPACITY && texture.is_valid()) {
		opacity *= texture_average(texture).a;
	}
	return opacity;
}

// A mesh's opacity: its surfaces' (material_opacity) averaged by their areas, so a pane in a thin frame is see-through.
float mesh_opacity(const MeshInstance3D *p_mesh) {
	const Ref<Mesh> mesh = p_mesh->get_mesh();
	const int surfaces = mesh.is_valid() ? mesh->get_surface_count() : 0;
	if (surfaces <= 1) {
		return material_opacity(surface_material(p_mesh, 0));
	}
	LocalVector<float> opacities;
	bool solid = true;
	for (int i = 0; i < surfaces; i++) {
		opacities.push_back(material_opacity(surface_material(p_mesh, i)));
		solid = solid && opacities[i] >= 1.0f;
	}
	if (solid) {
		return 1.0f; // no need of the areas
	}
	const Vector<float> &areas = mesh_surface_areas(mesh);
	float sum = 0.0f;
	float area_sum = 0.0f;
	for (int i = 0; i < surfaces; i++) {
		sum += opacities[i] * areas[i];
		area_sum += areas[i];
	}
	return area_sum > 0.0f ? sum / area_sum : 1.0f;
}

// A mesh's albedo (the colors of the surfaces Godot can read the colour of, or that say it with a "pxtgi_albedo"
// Color in their metadata, averaged by their areas: a wall's thin trim colors it only as much as it covers) and the
// light it gives off (its brightest surface: a lamp's housing and bulb are often one mesh). A "pxtgi_emission" Color
// in the MeshInstance3D's own metadata stands for the whole mesh. The albedo's alpha is the mesh's opacity.
void mesh_look(MeshInstance3D *p_mesh, Color &r_albedo, Color &r_emission) {
	r_albedo = Color(0.5, 0.5, 0.5);
	r_emission = Color(0, 0, 0);
	const Ref<Mesh> mesh = p_mesh->get_mesh();
	const int surfaces = mesh.is_valid() ? mesh->get_surface_count() : 0;
	Color albedo_sum(0, 0, 0, 0);
	float area_sum = 0.0f;
	Color first_albedo;
	bool have_albedo = false;
	for (int i = 0; i < MAX(surfaces, 1); i++) {
		const Ref<Material> material = surface_material(p_mesh, i);
		const Ref<BaseMaterial3D> base = material;
		bool known = true;
		Color albedo;
		if (material.is_valid() && material->has_meta(meta_albedo())) {
			albedo = Color(material->get_meta(meta_albedo())).srgb_to_linear();
		} else if (base.is_valid()) {
			albedo = base->get_albedo().srgb_to_linear();
			const Ref<Texture2D> texture = base->get_texture(BaseMaterial3D::TEXTURE_ALBEDO);
			if (texture.is_valid()) {
				const Color average = texture_average(texture);
				albedo = Color(albedo.r * average.r, albedo.g * average.g, albedo.b * average.b, albedo.a);
			}
		} else {
			known = false;
		}
		if (known) {
			if (!have_albedo) {
				first_albedo = albedo;
				have_albedo = true;
			}
			// A mesh of one surface needs no areas.
			const float area = surfaces > 1 ? mesh_surface_areas(mesh)[i] : 1.0f;
			albedo_sum += albedo * area;
			area_sum += area;
		}
		const Color glow = material_glow(material);
		if (glow.get_luminance() > r_emission.get_luminance()) {
			r_emission = glow;
		}
	}
	if (area_sum > 0.0f) {
		r_albedo = albedo_sum / area_sum;
	} else if (have_albedo) {
		r_albedo = first_albedo; // surfaces with no triangles to measure
	}
	r_albedo.a = mesh_opacity(p_mesh);
	if (p_mesh->has_meta(meta_emission())) {
		r_emission = Color(p_mesh->get_meta(meta_emission())).srgb_to_linear();
		r_emission.a = 1.0f;
	}
}

// Whether a mesh is drawn: a hidden marker gives no body its look.
bool is_shown_mesh(const MeshInstance3D *p_mesh) {
	return p_mesh->is_visible_in_tree() && p_mesh->get_mesh().is_valid();
}

// The first shown mesh (is_shown_mesh) among p_node's children.
MeshInstance3D *first_mesh_child(const Node *p_node) {
	for (int i = 0; i < p_node->get_child_count(); i++) {
		MeshInstance3D *mesh = Object::cast_to<MeshInstance3D>(p_node->get_child(i));
		if (mesh != nullptr && is_shown_mesh(mesh)) {
			return mesh;
		}
	}
	return nullptr;
}

// The nearest shown mesh under a body, not in another body: its own child, else one deeper in its model.
MeshInstance3D *first_mesh_under(Node *p_body) {
	LocalVector<Node *> queue;
	queue.push_back(p_body);
	for (uint32_t i = 0; i < queue.size() && i < 256; i++) {
		if (MeshInstance3D *mesh = first_mesh_child(queue[i])) {
			return mesh;
		}
		for (int j = 0; j < queue[i]->get_child_count(); j++) {
			Node *child = queue[i]->get_child(j);
			if (!Object::cast_to<CollisionObject3D>(child)) {
				queue.push_back(child);
			}
		}
	}
	return nullptr;
}

// The mesh a body belongs to: the first shown mesh under it, else the mesh it sits under (a model with its collision body
// as a child), else the first one beside it (in a group of up to 8), else none.
MeshInstance3D *body_mesh(Node *p_body) {
	MeshInstance3D *mesh = first_mesh_under(p_body);
	if (mesh == nullptr) {
		mesh = Object::cast_to<MeshInstance3D>(p_body->get_parent());
		mesh = mesh != nullptr && is_shown_mesh(mesh) ? mesh : nullptr;
	}
	// A mesh beside it only in a small group (a model node holding its mesh and its body), not among the thousands of
	// bodies a spawner keeps under one node.
	if (mesh == nullptr && p_body->get_parent() && p_body->get_parent()->get_child_count() <= 8) {
		mesh = first_mesh_child(p_body->get_parent());
	}
	return mesh;
}

// Whether body p_node has a collision shape that is traced (not a trigger volume, not hidden or disabled).
bool body_has_traced_shape(const Node *p_node) {
	if (!Object::cast_to<CollisionObject3D>(p_node) || Object::cast_to<Area3D>(p_node)) {
		return false;
	}
	for (int i = 0; i < p_node->get_child_count(); i++) {
		const CollisionShape3D *cs = Object::cast_to<CollisionShape3D>(p_node->get_child(i));
		if (cs != nullptr && !cs->is_disabled() && cs->is_visible_in_tree() && cs->get_shape().is_valid()) {
			return true;
		}
	}
	return false;
}

// Whether a mesh has its own collision: a body under it, or one beside it that takes it as its mesh (body_mesh). Its
// shapes then block the light and carry its glow, so it needs no box of its own, which would shadow by its bounds.
bool mesh_has_collision(MeshInstance3D *p_mesh) {
	for (int i = 0; i < p_mesh->get_child_count(); i++) {
		if (body_has_traced_shape(p_mesh->get_child(i))) {
			return true;
		}
	}
	Node *parent = p_mesh->get_parent();
	if (parent != nullptr && parent->get_child_count() <= 8) {
		for (int i = 0; i < parent->get_child_count(); i++) {
			Node *sibling = parent->get_child(i);
			if (sibling != p_mesh && body_has_traced_shape(sibling) && body_mesh(sibling) == p_mesh) {
				return true;
			}
		}
	}
	return false;
}

// The visible meshes at p_node and under it (not in another body).
void collect_meshes(Node *p_node, LocalVector<MeshInstance3D *> &r_meshes) {
	MeshInstance3D *mesh = Object::cast_to<MeshInstance3D>(p_node);
	if (mesh != nullptr && mesh->is_visible_in_tree() && mesh->get_mesh().is_valid()) {
		r_meshes.push_back(mesh);
	}
	for (int i = 0; i < p_node->get_child_count(); i++) {
		Node *child = p_node->get_child(i);
		if (!Object::cast_to<CollisionObject3D>(child)) {
			collect_meshes(child, r_meshes);
		}
	}
}

// Everything drawn for a body whose mesh (body_mesh) is p_mesh: the meshes under it, and the mesh it sits under, or
// those beside it in its small group.
LocalVector<MeshInstance3D *> body_meshes(Node *p_body, MeshInstance3D *p_mesh) {
	LocalVector<MeshInstance3D *> meshes;
	collect_meshes(p_body, meshes);
	Node *parent = p_body->get_parent();
	if (p_mesh == parent) {
		if (p_mesh->is_visible_in_tree() && p_mesh->get_mesh().is_valid()) {
			meshes.push_back(p_mesh);
		}
	} else if (p_mesh->get_parent() == parent) {
		for (int i = 0; i < parent->get_child_count(); i++) {
			if (Object::cast_to<MeshInstance3D>(parent->get_child(i))) {
				collect_meshes(parent->get_child(i), meshes);
			}
		}
	}
	return meshes;
}

// A see-through surface of a mesh drawn for a body.
struct GlassSurface {
	MeshInstance3D *mesh;
	int surface;
};

// The see-through surfaces drawn for a body (a door's pane), but not those that glow: their shape is where their light
// comes from. None for a body whose own tag says it's see-through as a whole.
LocalVector<GlassSurface> body_glass(Node *p_body) {
	LocalVector<GlassSurface> glass;
	MeshInstance3D *mesh = body_mesh(p_body);
	if (mesh == nullptr || (p_body->has_meta(meta_albedo()) && Color(p_body->get_meta(meta_albedo())).a < SEE_THROUGH_OPACITY)) {
		return glass;
	}
	for (MeshInstance3D *drawn : body_meshes(p_body, mesh)) {
		if (drawn->has_meta(meta_emission())) {
			continue;
		}
		for (int i = 0; i < drawn->get_mesh()->get_surface_count(); i++) {
			const Ref<Material> material = surface_material(drawn, i);
			if (material_opacity(material) < SEE_THROUGH_OPACITY && material_glow(material).get_luminance() <= 0.0f) {
				glass.push_back({ drawn, i });
			}
		}
	}
	return glass;
}

// Which surfaces they are, to tell when one turns solid or clear (0: none).
uint32_t glass_signature(const LocalVector<GlassSurface> &p_glass) {
	uint32_t signature = 0;
	for (const GlassSurface &g : p_glass) {
		signature = hash_murmur3_one_64(uint64_t(g.mesh->get_instance_id()), signature);
		signature = hash_murmur3_one_64(uint64_t(g.mesh->get_mesh()->get_instance_id()), signature);
		signature = hash_murmur3_one_32(g.surface, signature);
	}
	return signature;
}

// Takes out of a collision mesh's triangles (in the frame p_to_shape takes the world to) those lying on glass: where
// a triangle's middle and a point near each corner are all within a millimeter of a see-through surface. The collision
// is usually made from the drawn mesh; one much simpler than it (one face across a frame and its pane) stays whole.
void cut_glass(Vector<Vector3> &r_corners, const LocalVector<GlassSurface> &p_glass, const Transform3D &p_to_shape) {
	Vector<Vector3> faces;
	for (const GlassSurface &g : p_glass) {
		const Ref<Mesh> mesh = g.mesh->get_mesh();
		if (mesh->surface_get_primitive_type(g.surface) != Mesh::PRIMITIVE_TRIANGLES) {
			continue;
		}
		const Transform3D to_shape = p_to_shape * g.mesh->get_global_transform();
		const Array arrays = mesh->surface_get_arrays(g.surface);
		const PackedVector3Array vertices = arrays[Mesh::ARRAY_VERTEX];
		const PackedInt32Array indices = arrays[Mesh::ARRAY_INDEX];
		const int count = indices.is_empty() ? vertices.size() : indices.size();
		for (int i = 0; i + 2 < count; i += 3) {
			Vector3 v[3];
			bool valid = true;
			for (int c = 0; c < 3; c++) {
				const int at = indices.is_empty() ? i + c : indices[i + c];
				valid = valid && at >= 0 && at < vertices.size();
				v[c] = valid ? to_shape.xform(vertices[at]) : Vector3();
			}
			if (valid) {
				faces.push_back(v[0]);
				faces.push_back(v[1]);
				faces.push_back(v[2]);
			}
		}
	}
	if (faces.is_empty()) {
		return;
	}
	Ref<TriangleMesh> glass;
	glass.instantiate();
	glass->create(faces);
	Vector<Vector3> kept;
	kept.reserve(r_corners.size());
	for (int i = 0; i + 2 < r_corners.size(); i += 3) {
		const Vector3 v[3] = { r_corners[i], r_corners[i + 1], r_corners[i + 2] };
		const Vector3 middle = (v[0] + v[1] + v[2]) / 3.0f;
		const Vector3 reach = (v[1] - v[0]).cross(v[2] - v[0]).normalized() * 0.001f;
		bool on_glass = reach != Vector3();
		for (int c = 0; c < 4 && on_glass; c++) {
			const Vector3 at = c == 3 ? middle : v[c].lerp(middle, 0.1f);
			Vector3 point;
			Vector3 normal;
			on_glass = glass->intersect_segment(at - reach, at + reach, point, normal);
		}
		if (!on_glass) {
			kept.push_back(v[0]);
			kept.push_back(v[1]);
			kept.push_back(v[2]);
		}
	}
	r_corners = kept;
}

// Whether light passes a body or mesh of this look: it's see-through, and doesn't glow (a glowing pane is kept, as its
// shape is where its light comes from).
bool lets_light_through(const Pair<Color, Color> &p_look) {
	return p_look.first.a < SEE_THROUGH_OPACITY && p_look.second.get_luminance() <= 0.0f;
}

// The look of the mesh a body belongs to (body_mesh), else a neutral gray. A "pxtgi_albedo" or "pxtgi_emission" Color
// in the body's own metadata says it outright. The albedo's alpha is the body's opacity: see-through only if everything
// drawn for it is (a car isn't, though its first mesh may be its windscreen).
void body_look(Node *p_body, Color &r_albedo, Color &r_emission) {
	r_albedo = Color(0.5, 0.5, 0.5);
	r_emission = Color(0, 0, 0);
	MeshInstance3D *mesh = body_mesh(p_body);
	if (mesh) {
		mesh_look(mesh, r_albedo, r_emission);
		if (r_albedo.a < SEE_THROUGH_OPACITY) {
			for (const MeshInstance3D *drawn : body_meshes(p_body, mesh)) {
				if (mesh_opacity(drawn) >= SEE_THROUGH_OPACITY) {
					r_albedo.a = 1.0f;
					break;
				}
			}
		}
	}
	if (p_body->has_meta(meta_albedo())) {
		const float opacity = r_albedo.a;
		r_albedo = Color(p_body->get_meta(meta_albedo())).srgb_to_linear();
		r_albedo.a *= opacity;
	}
	if (p_body->has_meta(meta_emission())) {
		r_emission = Color(p_body->get_meta(meta_emission())).srgb_to_linear();
		r_emission.a = 1.0f;
	}
}

// Whether a material may give off light, now or once its emission energy is turned up: a glow in its metadata, or
// emission on with a color (or texture) to give.
bool material_may_glow(const Ref<Material> &p_material) {
	if (p_material.is_null()) {
		return false;
	}
	if (p_material->has_meta(meta_emission())) {
		return true;
	}
	const Ref<BaseMaterial3D> base = p_material;
	return base.is_valid() && base->get_feature(BaseMaterial3D::FEATURE_EMISSION) && (base->get_emission().get_luminance() > 0.0f || base->get_texture(BaseMaterial3D::TEXTURE_EMISSION).is_valid());
}

// Whether a node's look may give off light, now or later: a glow in metadata, or a material that may glow (on the
// mesh, or on the body's mesh, for a collision shape).
bool may_glow(Node *p_node) {
	MeshInstance3D *mesh = Object::cast_to<MeshInstance3D>(p_node);
	if (mesh == nullptr && p_node->get_parent() != nullptr) {
		if (p_node->get_parent()->has_meta(meta_emission())) {
			return true;
		}
		mesh = body_mesh(p_node->get_parent());
	}
	if (mesh == nullptr || mesh->get_mesh().is_null()) {
		return false;
	}
	if (mesh->has_meta(meta_emission())) {
		return true;
	}
	for (int i = 0; i < mesh->get_mesh()->get_surface_count(); i++) {
		if (material_may_glow(surface_material(mesh, i))) {
			return true;
		}
	}
	return false;
}

// The node Godot's visibility_parent makes p_node depend on (set on it or on the nearest Node3D above), or null.
GeometryInstance3D *visibility_parent_of(Node *p_node) {
	for (Node3D *n = Object::cast_to<Node3D>(p_node); n != nullptr; n = Object::cast_to<Node3D>(n->get_parent())) {
		if (!n->get_visibility_parent().is_empty()) {
			return Object::cast_to<GeometryInstance3D>(n->get_node_or_null(n->get_visibility_parent()));
		}
	}
	return nullptr;
}

bool has_visibility_range(const GeometryInstance3D *p_node) {
	return p_node->get_visibility_range_begin() > 0.0f || p_node->get_visibility_range_end() > 0.0f;
}

// Whether the GI keeps track of a node: a light (which ones it uses is chosen each frame, as lights are often hidden
// and shown rather than added and removed), a reflection probe, a collision shape of a body (an Area3D's are trigger
// volumes, not surfaces: they neither block nor bounce light) or a mesh (traced as its triangles, or, when it glows and
// isn't, as its bounding box outside any body).
bool is_tracked(const Node *p_node) {
	if (Object::cast_to<Light3D>(p_node) || Object::cast_to<ReflectionProbe>(p_node)) {
		return true;
	}
	if (Object::cast_to<CollisionShape3D>(p_node)) {
		return Object::cast_to<CollisionObject3D>(p_node->get_parent()) && !Object::cast_to<Area3D>(p_node->get_parent());
	}
	return Object::cast_to<MeshInstance3D>(p_node) != nullptr;
}

ObjectID world_of(const Viewport *p_viewport) {
	const Ref<World3D> world = p_viewport ? p_viewport->find_world_3d() : Ref<World3D>();
	return world.is_valid() ? world->get_instance_id() : ObjectID();
}

// The tracked nodes in p_world under p_node, which is in p_node_world, and the worlds of the viewports there.
void collect(Node *p_node, const ObjectID &p_world, ObjectID p_node_world, HashSet<ObjectID> &r_tracked, HashMap<ObjectID, ObjectID> &r_viewports) {
	if (const Viewport *viewport = Object::cast_to<Viewport>(p_node)) {
		p_node_world = world_of(viewport);
		r_viewports.insert(p_node->get_instance_id(), p_node_world);
	}
	if (p_node_world == p_world && is_tracked(p_node)) {
		r_tracked.insert(p_node->get_instance_id());
	}
	for (int i = 0; i < p_node->get_child_count(); i++) {
		collect(p_node->get_child(i), p_world, p_node_world, r_tracked, r_viewports);
	}
}

// How much of a light Godot draws for a camera at p_eye: none when negative (Godot takes its light away from the frame,
// but light taken away doesn't bounce), hidden, off or out of the tree (one deleted in the
// editor lives on for undo, and still counts as visible), and with distance fade on, fading out past its begin
// distance as Godot's renderer does.
float light_presence(const Light3D *p_light, const Vector3 &p_eye) {
	if (p_light == nullptr || !p_light->is_inside_tree() || !p_light->is_visible_in_tree() || p_light->get_param(Light3D::PARAM_ENERGY) <= 0.0f || p_light->is_negative()) {
		return 0.0f;
	}
	if (!p_light->is_distance_fade_enabled()) {
		return 1.0f;
	}
	const float distance = p_light->get_global_position().distance_to(p_eye);
	const float begin = p_light->get_distance_fade_begin();
	if (distance <= begin) {
		return 1.0f;
	}
	return Math::smoothstep(0.0f, 1.0f, 1.0f - (distance - begin) / MAX(float(p_light->get_distance_fade_length()), 0.001f));
}

// Up to p_max of the lights Godot draws, those whose reach (distance less range) comes nearest p_eye first, each with
// how much of it is drawn.
LocalVector<Pair<Light3D *, float>> nearest_lights(const LocalVector<ObjectID> &p_lights, const Vector3 &p_eye, int p_max) {
	LocalVector<Pair<float, Pair<Light3D *, float>>> found;
	for (const ObjectID &id : p_lights) {
		Light3D *light = ObjectDB::get_instance<Light3D>(id);
		const float presence = light_presence(light, p_eye);
		if (presence <= 0.0f) {
			continue;
		}
		const float gap = MAX(light->get_global_position().distance_to(p_eye) - float(light->get_param(Light3D::PARAM_RANGE)), 0.0f);
		found.push_back(Pair<float, Pair<Light3D *, float>>(gap, Pair<Light3D *, float>(light, presence)));
	}
	if (found.size() > uint32_t(p_max)) {
		found.sort_custom<PairSort<float, Pair<Light3D *, float>>>();
		found.resize(p_max);
	}
	LocalVector<Pair<Light3D *, float>> chosen;
	for (const Pair<float, Pair<Light3D *, float>> &f : found) {
		chosen.push_back(f.second);
	}
	return chosen;
}

struct BuildItem {
	AABB bounds;
	Vector3 center;
	int index = 0;
	Vector3 lo; // the bounds' corners, for the SAH binning's plain min / max
	Vector3 hi;
};

// The binned SAH split of p_items[p_from, p_to): 12 bins per axis over the centers, the split that minimizes both
// sides' surface area times shape count; returns the split point (items partitioned), or p_from when the centers all
// fall in one bin.
uint32_t sah_split(LocalVector<BuildItem> &p_items, uint32_t p_from, uint32_t p_to, const AABB &p_centres) {
	constexpr int BINS = 12;
	auto area = [](const float *lo, const float *hi) {
		const float x = hi[0] - lo[0];
		const float y = hi[1] - lo[1];
		const float z = hi[2] - lo[2];
		return 2.0f * (x * y + y * z + z * x);
	};
	const float inf = Math::INF;
	float best_cost = inf;
	int best_axis = -1;
	int best_bin = 0;
	for (int axis = 0; axis < 3; axis++) {
		const float lo = p_centres.position[axis];
		const float extent = p_centres.size[axis];
		if (extent <= 1e-6f) {
			continue;
		}
		const float scale = BINS / extent;
		float bin_lo[BINS][3];
		float bin_hi[BINS][3];
		uint32_t bin_count[BINS] = {};
		for (int b = 0; b < BINS; b++) {
			for (int k = 0; k < 3; k++) {
				bin_lo[b][k] = inf;
				bin_hi[b][k] = -inf;
			}
		}
		for (uint32_t i = p_from; i < p_to; i++) {
			const BuildItem &it = p_items[i];
			const int b = MIN(int((it.center[axis] - lo) * scale), BINS - 1);
			bin_count[b]++;
			for (int k = 0; k < 3; k++) {
				bin_lo[b][k] = MIN(bin_lo[b][k], it.lo[k]);
				bin_hi[b][k] = MAX(bin_hi[b][k], it.hi[k]);
			}
		}
		// Sweep: the left side's area x count for each split, then the right side's.
		float left_cost[BINS - 1];
		float acc_lo[3] = { inf, inf, inf };
		float acc_hi[3] = { -inf, -inf, -inf };
		uint32_t n = 0;
		for (int b = 0; b < BINS - 1; b++) {
			if (bin_count[b]) {
				for (int k = 0; k < 3; k++) {
					acc_lo[k] = MIN(acc_lo[k], bin_lo[b][k]);
					acc_hi[k] = MAX(acc_hi[k], bin_hi[b][k]);
				}
				n += bin_count[b];
			}
			left_cost[b] = n ? area(acc_lo, acc_hi) * n : 0.0f;
		}
		for (int k = 0; k < 3; k++) {
			acc_lo[k] = inf;
			acc_hi[k] = -inf;
		}
		n = 0;
		for (int b = BINS - 1; b > 0; b--) {
			if (bin_count[b]) {
				for (int k = 0; k < 3; k++) {
					acc_lo[k] = MIN(acc_lo[k], bin_lo[b][k]);
					acc_hi[k] = MAX(acc_hi[k], bin_hi[b][k]);
				}
				n += bin_count[b];
			}
			const uint32_t left_n = (p_to - p_from) - n;
			if (n == 0 || left_n == 0) {
				continue;
			}
			const float cost = left_cost[b - 1] + area(acc_lo, acc_hi) * n;
			if (cost < best_cost) {
				best_cost = cost;
				best_axis = axis;
				best_bin = b;
			}
		}
	}
	if (best_axis < 0) {
		return p_from;
	}
	const float lo = p_centres.position[best_axis];
	const float scale = BINS / p_centres.size[best_axis];
	BuildItem *mid = std::partition(p_items.ptr() + p_from, p_items.ptr() + p_to, [&](const BuildItem &it) {
		return MIN(int((it.center[best_axis] - lo) * scale), BINS - 1) < best_bin;
	});
	return uint32_t(mid - p_items.ptr());
}

// The tree: binned SAH splits (median where SAH finds none), leaves of up to p_max_leaf, depth first (an inner node's
// left child right after it), the primitives in leaf order. At most p_levels deep (the shader's walk has a
// stack of a fixed size): a split leaving a side more shapes than the levels below can part is a median one instead.
int build_bvh(LocalVector<BuildItem> &p_items, uint32_t p_from, uint32_t p_to, const float *p_source, LocalVector<float> &r_nodes, LocalVector<float> &r_primitives, LocalVector<int> &r_order, uint32_t p_max_leaf, int p_levels) {
	// The node's bounds and its shapes' centres' bounds, by plain min / max.
	Vector3 lo = p_items[p_from].lo;
	Vector3 hi = p_items[p_from].hi;
	Vector3 c_lo = p_items[p_from].center;
	Vector3 c_hi = c_lo;
	for (uint32_t i = p_from + 1; i < p_to; i++) {
		const BuildItem &it = p_items[i];
		lo = lo.min(it.lo);
		hi = hi.max(it.hi);
		c_lo = c_lo.min(it.center);
		c_hi = c_hi.max(it.center);
	}
	const AABB centers(c_lo, c_hi - c_lo);
	const int node = r_nodes.size() / PhysXGIEffect::NODE_FLOATS;
	r_nodes.resize(r_nodes.size() + PhysXGIEffect::NODE_FLOATS);
	float *out = &r_nodes[node * PhysXGIEffect::NODE_FLOATS];
	out[0] = lo.x;
	out[1] = lo.y;
	out[2] = lo.z;
	out[4] = hi.x;
	out[5] = hi.y;
	out[6] = hi.z;
	const uint32_t count = p_to - p_from;
	uint32_t mid = p_from;
	if (count > p_max_leaf && p_levels > 0) {
		mid = sah_split(p_items, p_from, p_to, centers);
		const uint32_t side_max = p_max_leaf << (p_levels - 1);
		if (mid == p_from || mid == p_to || MAX(mid - p_from, p_to - mid) > side_max) {
			const int axis = centers.get_longest_axis_index();
			mid = p_from + count / 2;
			std::nth_element(p_items.ptr() + p_from, p_items.ptr() + mid, p_items.ptr() + p_to, [axis](const BuildItem &a, const BuildItem &b) {
				return a.center[axis] < b.center[axis];
			});
		}
	}
	if (mid == p_from) {
		const int first = r_primitives.size() / PhysXGIEffect::PRIMITIVE_FLOATS;
		for (uint32_t i = p_from; i < p_to; i++) {
			const float *src = p_source + p_items[i].index * PhysXGIEffect::PRIMITIVE_FLOATS;
			r_order.push_back(p_items[i].index);
			for (int k = 0; k < PhysXGIEffect::PRIMITIVE_FLOATS; k++) {
				r_primitives.push_back(src[k]);
			}
		}
		memcpy(&out[3], &first, sizeof(int));
		const int leaf_count = count;
		memcpy(&out[7], &leaf_count, sizeof(int));
		return node;
	}
	build_bvh(p_items, p_from, mid, p_source, r_nodes, r_primitives, r_order, p_max_leaf, p_levels - 1);
	const int right = build_bvh(p_items, mid, p_to, p_source, r_nodes, r_primitives, r_order, p_max_leaf, p_levels - 1);
	out = &r_nodes[node * PhysXGIEffect::NODE_FLOATS];
	memcpy(&out[3], &right, sizeof(int));
	const int zero = 0;
	memcpy(&out[7], &zero, sizeof(int));
	return node;
}

// A tree as the shaders walk it (their Geometry says how), from its nodes as built: no more floats than those take. Its
// boxes, rounded outward to 16 bits, only let a few more rays through: what's hit doesn't change.
Vector<float> pack_tree(const float *p_nodes, int p_count) {
	Vector<float> packed;
	if (p_count == 0) {
		return packed;
	}
	auto word = [&](int p_node, int p_at) {
		uint32_t w;
		memcpy(&w, &p_nodes[p_node * PhysXGIEffect::NODE_FLOATS + p_at], sizeof(w));
		return w;
	};
	// An inner node's children's place, the inner nodes in order; a leaf's shapes.
	LocalVector<uint32_t> links;
	links.resize(p_count);
	uint32_t next = 2;
	for (int i = 0; i < p_count; i++) {
		const uint32_t count = word(i, 7);
		links[i] = count ? 0x80000000u | ((MIN(count, 4u) - 1) << 29) | word(i, 3) : next;
		next += count ? 0 : 2;
	}
	packed.resize(next * 4);
	float *out = packed.ptrw();
	double from[3];
	double step[3];
	for (int a = 0; a < 3; a++) {
		const double lo = p_nodes[a];
		const double hi = p_nodes[4 + a];
		const double pad = MAX(MAX((hi - lo) * 1e-4, MAX(Math::abs(lo), Math::abs(hi)) * 1e-6), 1e-6);
		out[a] = lo - pad;
		out[4 + a] = (hi - lo + 2.0 * pad) / 65535.0;
		from[a] = out[a];
		step[a] = out[4 + a];
	}
	memcpy(&out[3], &links[0], sizeof(uint32_t));
	out[7] = 0.0f;
	for (int i = 0; i < p_count; i++) {
		if (word(i, 7)) {
			continue;
		}
		const int children[2] = { i + 1, int(word(i, 3)) };
		for (int c = 0; c < 2; c++) {
			const float *box = &p_nodes[children[c] * PhysXGIEffect::NODE_FLOATS];
			uint32_t node[4];
			for (int a = 0; a < 3; a++) {
				// A twentieth of a step to spare: more than the shaders' floats are off by.
				const double lo = Math::floor((box[a] - from[a]) / step[a] - 0.05);
				const double hi = Math::ceil((box[4 + a] - from[a]) / step[a] + 0.05);
				node[a] = uint32_t(CLAMP(lo, 0.0, 65535.0)) | (uint32_t(CLAMP(hi, 0.0, 65535.0)) << 16);
			}
			node[3] = links[children[c]];
			memcpy(&out[(links[i] + c) * 4], node, sizeof(node));
		}
	}
	return packed;
}

// A mesh's triangles are split like the scene's shapes (binned SAH).
using TriangleItem = BuildItem;

void store_int(float *r_at, int p_value) {
	memcpy(r_at, &p_value, sizeof(int));
}

// A mesh's tree over its triangles (binned SAH splits, median where SAH finds none, leaves of up to four), in the scene
// tree's node layout; the triangles reordered to its leaves. Never deeper than 23 levels (the shader's mesh walk keeps
// a 24-entry stack).
int build_triangle_tree(LocalVector<TriangleItem> &p_items, uint32_t p_from, uint32_t p_to, const Vector<Vector3> &p_corners, Vector<float> &r_nodes, Vector<float> &r_triangles, int p_depth = 0) {
	AABB bounds = p_items[p_from].bounds;
	AABB centers(p_items[p_from].center, Vector3());
	for (uint32_t i = p_from + 1; i < p_to; i++) {
		bounds.merge_with(p_items[i].bounds);
		centers.expand_to(p_items[i].center);
	}
	const int node = r_nodes.size() / 8;
	r_nodes.resize(r_nodes.size() + 8);
	float *out = r_nodes.ptrw() + node * 8;
	const Vector3 lo = bounds.position;
	const Vector3 hi = bounds.position + bounds.size;
	out[0] = lo.x;
	out[1] = lo.y;
	out[2] = lo.z;
	out[4] = hi.x;
	out[5] = hi.y;
	out[6] = hi.z;
	const uint32_t count = p_to - p_from;
	uint32_t mid = p_from;
	if (count > 4 && p_depth < 23) {
		mid = sah_split(p_items, p_from, p_to, centers);
		// As build_bvh's: a side never gets more than the levels left can part into leaves of four.
		if (mid == p_from || mid == p_to || MAX(mid - p_from, p_to - mid) > (4u << (22 - p_depth))) {
			const int axis = centers.get_longest_axis_index();
			mid = p_from + count / 2;
			std::nth_element(p_items.ptr() + p_from, p_items.ptr() + mid, p_items.ptr() + p_to, [axis](const TriangleItem &a, const TriangleItem &b) {
				return a.center[axis] < b.center[axis];
			});
		}
	}
	if (mid == p_from) {
		store_int(&out[3], r_triangles.size() / 12);
		store_int(&out[7], count);
		for (uint32_t i = p_from; i < p_to; i++) {
			for (int c = 0; c < 3; c++) {
				const Vector3 v = p_corners[p_items[i].index * 3 + c];
				r_triangles.push_back(v.x);
				r_triangles.push_back(v.y);
				r_triangles.push_back(v.z);
				r_triangles.push_back(0.0f);
			}
		}
		return node;
	}
	build_triangle_tree(p_items, p_from, mid, p_corners, r_nodes, r_triangles, p_depth + 1);
	const int right = build_triangle_tree(p_items, mid, p_to, p_corners, r_nodes, r_triangles, p_depth + 1);
	out = r_nodes.ptrw() + node * 8;
	store_int(&out[3], right);
	store_int(&out[7], 0);
	return node;
}

} // namespace

// The planes of a convex hull, or a triangle mesh's (or height map's) tree and triangles, in the shape's local space;
// built the first time the shape is seen. A triangle mesh leaves out its body's glass (unless p_whole): the same mesh
// under bodies with different glass has a block for each (r_key, what tells them apart).
const PXTGI3D::GeometryBlock *PXTGI3D::_geometry_for(const CollisionShape3D *p_node, uint64_t &r_key, bool p_whole) {
	const Ref<Shape3D> shape = p_node->get_shape();
	r_key = uint64_t(shape->get_instance_id());
	LocalVector<GlassSurface> glass;
	Transform3D to_shape;
	if (!p_whole && Object::cast_to<ConcavePolygonShape3D>(shape.ptr())) {
		glass = body_glass(p_node->get_parent());
		if (!glass.is_empty()) {
			to_shape = p_node->get_global_transform().affine_inverse();
			uint32_t low = hash_murmur3_one_64(r_key, 1);
			uint32_t high = hash_murmur3_one_64(r_key, 2);
			for (const GlassSurface &g : glass) {
				const uint64_t mesh = uint64_t(g.mesh->get_mesh()->get_instance_id()) + g.surface;
				low = hash_murmur3_one_64(mesh, low);
				high = hash_murmur3_one_64(mesh, high);
				// Where the mesh is on the shape, to a centimeter (it wobbles as a body far from the origin moves).
				const Transform3D at = to_shape * g.mesh->get_global_transform();
				for (const Vector3 &v : { at.origin, at.basis.rows[0], at.basis.rows[1], at.basis.rows[2] }) {
					for (int a = 0; a < 3; a++) {
						const int32_t step = int32_t(Math::round(v[a] * 100.0f));
						low = hash_murmur3_one_32(uint32_t(step), low);
						high = hash_murmur3_one_32(uint32_t(step), high);
					}
				}
			}
			r_key = (uint64_t(high) << 32) | low;
		}
	}
	if (const GeometryBlock *known = geometry_blocks.getptr(r_key)) {
		return known->type ? known : nullptr;
	}
	GeometryBlock block;
	Vector<Vector3> corners;
	if (Ref<ConvexPolygonShape3D> convex = shape; convex.is_valid()) {
		const Vector<Vector3> points = convex->get_points();
		Geometry3D::MeshData hull;
		if (points.size() >= 4 && ConvexHullComputer::convex_hull(points, hull) == OK && hull.faces.size() >= 4) {
			block.type = 4;
			for (const Geometry3D::MeshData::Face &face : hull.faces) {
				block.planes.push_back(face.plane.normal.x);
				block.planes.push_back(face.plane.normal.y);
				block.planes.push_back(face.plane.normal.z);
				block.planes.push_back(face.plane.d);
			}
			block.bounds = AABB(points[0], Vector3());
			for (const Vector3 &v : points) {
				block.bounds.expand_to(v);
			}
		}
	} else if (Ref<ConcavePolygonShape3D> concave = shape; concave.is_valid()) {
		corners = concave->get_faces();
		if (!glass.is_empty()) {
			const int whole = corners.size();
			cut_glass(corners, glass, to_shape);
			block.cut = corners.size() < whole;
		}
	} else if (Ref<HeightMapShape3D> height = shape; height.is_valid()) {
		// Godot's height map: a grid one unit apart, centered on the shape's origin.
		const int w = height->get_map_width();
		const int d = height->get_map_depth();
		const Vector<real_t> heights = height->get_map_data();
		if (w >= 2 && d >= 2 && heights.size() >= w * d) {
			auto corner = [&](int x, int z) {
				return Vector3(x - (w - 1) * 0.5f, heights[z * w + x], z - (d - 1) * 0.5f);
			};
			// A triangle with a NaN corner is a hole in the collision too.
			corners.reserve((w - 1) * (d - 1) * 6);
			auto triangle = [&](const Vector3 &p_a, const Vector3 &p_b, const Vector3 &p_c) {
				if (!Math::is_nan(p_a.y) && !Math::is_nan(p_b.y) && !Math::is_nan(p_c.y)) {
					corners.push_back(p_a);
					corners.push_back(p_b);
					corners.push_back(p_c);
				}
			};
			for (int z = 0; z < d - 1; z++) {
				for (int x = 0; x < w - 1; x++) {
					triangle(corner(x, z), corner(x + 1, z), corner(x, z + 1));
					triangle(corner(x + 1, z), corner(x + 1, z + 1), corner(x, z + 1));
				}
			}
		}
	}
	if (corners.size() >= 3) {
		LocalVector<TriangleItem> items;
		items.resize(corners.size() / 3);
		for (uint32_t i = 0; i < items.size(); i++) {
			AABB b(corners[i * 3], Vector3());
			b.expand_to(corners[i * 3 + 1]);
			b.expand_to(corners[i * 3 + 2]);
			items[i] = { b, b.get_center(), int(i), b.position, b.position + b.size };
		}
		Vector<float> nodes;
		build_triangle_tree(items, 0, items.size(), corners, nodes, block.triangles);
		block.nodes = pack_tree(nodes.ptr(), nodes.size() / PhysXGIEffect::NODE_FLOATS);
		block.type = 5;
		block.bounds = AABB(corners[0], Vector3());
		for (const Vector3 &v : corners) {
			block.bounds.expand_to(v);
		}
	}
	geometry_blocks.insert(r_key, block);
	const GeometryBlock *stored = geometry_blocks.getptr(r_key);
	return stored->type ? stored : nullptr;
}

// A mesh surface as traced: its vertices (with their bone influences, when skinned), its triangles at each detail
// ([0] every one, then its LODs finer to coarser), and its color.
struct SurfaceRead {
	PackedVector3Array vertices;
	PackedInt32Array bones;
	PackedFloat32Array weights;
	PackedVector2Array uvs;
	PackedVector3Array normals;
	LocalVector<PackedInt32Array> lods;
	Color tint;
	bool has_color = false;
	Ref<Image> image; // its albedo texture's (a mip of at most 512), read over each triangle's UVs
	ObjectID texture;
	Vector2 uv_scale = Vector2(1, 1);
	Vector2 uv_offset;
	bool glows = false; // may give off light: its triangles glow with the mesh's emission when hit
};

// The solid triangle surfaces of a mesh (see-through ones let the light through: left out), read for tracing. False
// when none.
bool read_surfaces(MeshInstance3D *p_mesh, bool p_skinned, LocalVector<SurfaceRead> &r_surfaces) {
	const Ref<Mesh> mesh = p_mesh->get_mesh();
	HashMap<ObjectID, Ref<Image>> images;
	for (int s = 0; s < mesh->get_surface_count(); s++) {
		const Ref<Material> material = surface_material(p_mesh, s);
		if (mesh->surface_get_primitive_type(s) != Mesh::PRIMITIVE_TRIANGLES || material_opacity(material) < SEE_THROUGH_OPACITY) {
			continue;
		}
		const Array arrays = mesh->surface_get_arrays(s);
		SurfaceRead read;
		read.glows = !p_skinned && (p_mesh->has_meta(meta_emission()) || material_may_glow(material));
		read.vertices = arrays[Mesh::ARRAY_VERTEX];
		read.uvs = arrays[Mesh::ARRAY_TEX_UV];
		read.normals = arrays[Mesh::ARRAY_NORMAL];
		if (p_skinned) {
			read.bones = arrays[Mesh::ARRAY_BONES];
			read.weights = arrays[Mesh::ARRAY_WEIGHTS];
			if (read.bones.size() < read.vertices.size()) {
				continue;
			}
		}
		if (read.vertices.is_empty()) {
			continue;
		}
		PackedInt32Array indices = arrays[Mesh::ARRAY_INDEX];
		if (indices.is_empty()) {
			for (int k = 0; k < read.vertices.size(); k++) {
				indices.push_back(k);
			}
		}
		read.lods.push_back(indices);
		const Dictionary lods = mesh->surface_get_lods(s);
		LocalVector<PackedInt32Array> sorted;
		for (const Variant &key : lods.keys()) {
			const PackedInt32Array lod = lods[key];
			if (lod.size() >= 3 && lod.size() < indices.size()) {
				sorted.push_back(lod);
			}
		}
		struct LargerFirst {
			bool operator()(const PackedInt32Array &p_a, const PackedInt32Array &p_b) const { return p_a.size() > p_b.size(); }
		};
		sorted.sort_custom<LargerFirst>();
		for (const PackedInt32Array &lod : sorted) {
			read.lods.push_back(lod);
		}
		// The surface's color: a "pxtgi_albedo" tag, else a BaseMaterial3D's albedo, by its texture over each triangle (or
		// the texture's average, for a triplanar one).
		const Ref<BaseMaterial3D> base = material;
		if (material.is_valid() && material->has_meta(meta_albedo())) {
			read.tint = Color(material->get_meta(meta_albedo())).srgb_to_linear();
			read.has_color = true;
		} else if (base.is_valid()) {
			read.tint = base->get_albedo().srgb_to_linear();
			read.has_color = true;
			const Ref<Texture2D> texture = base->get_texture(BaseMaterial3D::TEXTURE_ALBEDO);
			if (texture.is_valid() && (base->get_flag(BaseMaterial3D::FLAG_UV1_USE_TRIPLANAR) || read.uvs.size() != read.vertices.size())) {
				const Color average = texture_average(texture);
				read.tint = Color(read.tint.r * average.r, read.tint.g * average.g, read.tint.b * average.b);
			} else if (texture.is_valid()) {
				if (const Ref<Image> *known = images.getptr(texture->get_instance_id())) {
					read.image = *known;
				} else {
					read.image = texture_mip(texture, 512);
					if (read.image.is_null()) {
						read.image = texture->get_image();
						if (read.image.is_valid() && !read.image->is_empty()) {
							read.image = read.image->duplicate();
							if (read.image->is_compressed()) {
								read.image->decompress();
							}
						}
					}
					images.insert(texture->get_instance_id(), read.image);
				}
				read.texture = texture->get_instance_id();
				read.uv_scale = Vector2(base->get_uv1_scale().x, base->get_uv1_scale().y);
				read.uv_offset = Vector2(base->get_uv1_offset().x, base->get_uv1_offset().y);
			}
		}
		r_surfaces.push_back(read);
	}
	return !r_surfaces.is_empty();
}

// A triangle's color (alpha 0: none): its surface's tint times its texture, at its middle, or averaged over seven
// points for one spanning more than a few texels (a wall's two triangles over a brick texture), weighted by alpha.
Color triangle_color(const SurfaceRead &p_read, int p_a, int p_b, int p_c) {
	if (!p_read.has_color) {
		return Color(0, 0, 0, 0);
	}
	Color color = p_read.tint;
	if (p_read.image.is_valid() && !p_read.image->is_empty()) {
		const int w = p_read.image->get_width();
		const int h = p_read.image->get_height();
		const Vector2 uv[3] = { p_read.uvs[p_a] * p_read.uv_scale + p_read.uv_offset, p_read.uvs[p_b] * p_read.uv_scale + p_read.uv_offset, p_read.uvs[p_c] * p_read.uv_scale + p_read.uv_offset };
		const float texels = 0.5f * Math::abs((uv[1] - uv[0]).cross(uv[2] - uv[0])) * w * h;
		static const Vector3 POINTS[7] = { Vector3(1, 1, 1) / 3.0f, Vector3(4, 1, 1) / 6.0f, Vector3(1, 4, 1) / 6.0f, Vector3(1, 1, 4) / 6.0f, Vector3(1, 2.5, 2.5) / 6.0f, Vector3(2.5, 1, 2.5) / 6.0f, Vector3(2.5, 2.5, 1) / 6.0f };
		Color sum(0, 0, 0, 0);
		for (int k = 0; k < (texels > 4.0f ? 7 : 1); k++) {
			const Vector2 at = uv[0] * POINTS[k].x + uv[1] * POINTS[k].y + uv[2] * POINTS[k].z;
			const int x = CLAMP(int(Math::fposmod(at.x, 1.0f) * w), 0, w - 1);
			const int y = CLAMP(int(Math::fposmod(at.y, 1.0f) * h), 0, h - 1);
			const Color c = p_read.image->get_pixel(x, y).srgb_to_linear();
			sum += Color(c.r * c.a, c.g * c.a, c.b * c.a, c.a);
		}
		if (sum.a > 0.0f) {
			color = Color(color.r * sum.r / sum.a, color.g * sum.g / sum.a, color.b * sum.b / sum.a);
		}
	}
	color.a = 1.0f;
	return color;
}

// How a mirror shows a triangle beyond its color, in 8 floats' bits: its corners' UVs (half floats), its corners' normals
// (10 bits each way: along its first side and across it, so they turn with it as it is skinned; and whether they lean
// against its winding), its tint and its texture's layer (255: none).
void triangle_looks(const SurfaceRead &p_read, int p_layer, int p_a, int p_b, int p_c, float *r_out) {
	const int corners[3] = { p_a, p_b, p_c };
	uint32_t bits[8] = {};
	if (p_layer >= 0) {
		for (int k = 0; k < 3; k++) {
			const Vector2 uv = p_read.uvs[corners[k]] * p_read.uv_scale + p_read.uv_offset;
			bits[k] = Math::make_half_float(uv.x) | (uint32_t(Math::make_half_float(uv.y)) << 16);
		}
	}
	const Vector3 e1 = p_read.vertices[p_b] - p_read.vertices[p_a];
	Vector3 face = e1.cross(p_read.vertices[p_c] - p_read.vertices[p_a]).normalized();
	const bool has_normals = p_read.normals.size() == p_read.vertices.size();
	if (has_normals && face.dot(p_read.normals[p_a] + p_read.normals[p_b] + p_read.normals[p_c]) < 0.0f) {
		face = -face;
		bits[3] = 1u << 30;
	}
	const Vector3 along = e1.normalized();
	const Vector3 across = face.cross(along);
	for (int k = 0; k < 3; k++) {
		const Vector3 n = has_normals ? p_read.normals[corners[k]] : face;
		bits[3] |= uint32_t(CLAMP(int(Math::round((n.dot(along) + 1.0f) * 511.0f)), 0, 1022)) << (10 * k);
		bits[4] |= uint32_t(CLAMP(int(Math::round((n.dot(across) + 1.0f) * 511.0f)), 0, 1022)) << (10 * k);
	}
	bits[5] = uint32_t(p_layer >= 0 ? p_layer : 255) << 24;
	for (int k = 0; k < 3; k++) {
		bits[5] |= uint32_t(CLAMP(int(Math::round(Math::sqrt(MAX(p_read.tint[k], 0.0f)) * 255.0f)), 0, 255)) << (8 * k);
	}
	memcpy(r_out, bits, sizeof(bits));
}

// A mesh with its surfaces' materials and which of them may glow, as a key (a mesh tinted by an override is read on
// its own).
uint64_t mesh_materials_key(MeshInstance3D *p_mesh, uint64_t p_seed) {
	const Ref<Mesh> mesh = p_mesh->get_mesh();
	uint64_t key = hash_murmur3_one_64(mesh->get_instance_id(), p_seed);
	key = hash_murmur3_one_64(p_mesh->has_meta(meta_emission()) ? 1 : 0, key);
	for (int i = 0; i < mesh->get_surface_count(); i++) {
		const Ref<Material> material = surface_material(p_mesh, i);
		key = hash_murmur3_one_64(material.is_valid() ? uint64_t(material->get_instance_id()) : 0, key);
		key = hash_murmur3_one_64(material_may_glow(material) ? 1 : 0, key);
	}
	return MAX(key, uint64_t(1));
}

// The level of detail to trace something at from p_distance: the coarsest of its levels (p_triangles, finer to coarser)
// with at least its budget's triangles there (p_budget up to p_near, then falling with the square of the distance, as
// its size on screen does). p_current is kept within 10% of the distance it was picked at, so it doesn't flicker.
int pick_level(const LocalVector<int> &p_triangles, int p_current, float p_budget, float p_distance, float p_near) {
	auto pick = [&](float p_at) {
		const float wanted = p_budget * MIN(1.0f, p_near * p_near / MAX(p_at * p_at, 1e-4f));
		int level = 0;
		while (level + 1 < int(p_triangles.size()) && float(p_triangles[level + 1]) >= wanted) {
			level++;
		}
		return level;
	};
	return p_current < pick(p_distance / 1.1f) || p_current > pick(p_distance * 1.1f) ? pick(p_distance) : p_current;
}

// The layer a surface's albedo texture has among those the mirrors' rays read (added if new); -1: none.
int PXTGI3D::_mesh_texture(ObjectID p_texture, const Ref<Image> &p_image) {
	if (p_image.is_null() || p_image->is_empty()) {
		return -1;
	}
	if (const int *known = mesh_texture_layers.getptr(p_texture)) {
		return *known;
	}
	if (mesh_textures.size() >= PhysXGIEffect::Snapshot::MAX_TEXTURES) {
		return -1;
	}
	Ref<Image> image = p_image->duplicate();
	image->clear_mipmaps();
	image->convert(Image::FORMAT_RGBA8);
	image->resize(PhysXGIEffect::Snapshot::TEXTURE_SIDE, PhysXGIEffect::Snapshot::TEXTURE_SIDE, Image::INTERPOLATE_BILINEAR);
	image->generate_mipmaps();
	mesh_texture_layers.insert(p_texture, mesh_textures.size());
	mesh_textures.push_back(image->get_data());
	return mesh_textures.size() - 1;
}

// The build a skinned mesh traced as its triangles takes (made if new). 0 when it can't be traced.
uint64_t PXTGI3D::_traced_build(MeshInstance3D *p_mesh) {
	const uint64_t key = mesh_materials_key(p_mesh, 0);
	if (traced_builds.has(key)) {
		return traced_builds[key].levels.is_empty() ? 0 : key;
	}
	TracedBuild build;
	_build_traced(p_mesh, build);
	traced_builds.insert(key, build); // empty if it can't be traced: not read again
	return build.levels.is_empty() ? 0 : key;
}

// A traced skinned mesh read once into its levels (TracedBuild): for each, the vertices its triangles use with their
// bone influences, each triangle's color, and a tree over them at rest.
bool PXTGI3D::_build_traced(MeshInstance3D *p_mesh, TracedBuild &r_build) {
	const Ref<SkinReference> skin_ref = p_mesh->get_skin_reference();
	LocalVector<SurfaceRead> surfaces;
	if (skin_ref.is_null() || skin_ref->get_skin().is_null() || !read_surfaces(p_mesh, true, surfaces)) {
		return false;
	}
	int levels = 0;
	for (const SurfaceRead &read : surfaces) {
		levels = MAX(levels, int(read.lods.size()));
	}
	for (int level = 0; level < levels; level++) {
		TracedLevel traced;
		Vector<Vector3> corner_positions;
		LocalVector<int> corner_vertices;
		LocalVector<Color> colors; // per triangle, alpha 0: none
		LocalVector<float> looks; // triangle_looks
		for (const SurfaceRead &read : surfaces) {
			const int layer = _mesh_texture(read.texture, read.image);
			const PackedInt32Array &indices = read.lods[MIN(level, int(read.lods.size()) - 1)];
			const int influences = read.bones.size() / read.vertices.size();
			traced.influences = influences;
			HashMap<int, int> remap; // surface vertex -> traced vertex
			for (int t = 0; t + 2 < indices.size(); t += 3) {
				for (int c = 0; c < 3; c++) {
					const int v = indices[t + c];
					ERR_FAIL_INDEX_V(v, read.vertices.size(), false);
					const int *known = remap.getptr(v);
					int at;
					if (known) {
						at = *known;
					} else {
						at = traced.rest.size();
						remap.insert(v, at);
						traced.rest.push_back(read.vertices[v]);
						for (int k = 0; k < influences; k++) {
							traced.bones.push_back(read.bones[v * influences + k]);
							traced.weights.push_back(v * influences + k < read.weights.size() ? read.weights[v * influences + k] : 0.0f);
						}
					}
					corner_vertices.push_back(at);
					corner_positions.push_back(read.vertices[v]);
				}
				colors.push_back(triangle_color(read, indices[t], indices[t + 1], indices[t + 2]));
				looks.resize(colors.size() * 8);
				triangle_looks(read, layer, indices[t], indices[t + 1], indices[t + 2], &looks[looks.size() - 8]);
			}
		}
		if (colors.is_empty()) {
			return false;
		}
		LocalVector<TriangleItem> items;
		items.resize(colors.size());
		for (uint32_t i = 0; i < items.size(); i++) {
			AABB b(corner_positions[i * 3], Vector3());
			b.expand_to(corner_positions[i * 3 + 1]);
			b.expand_to(corner_positions[i * 3 + 2]);
			items[i] = { b, b.get_center(), int(i), b.position, b.position + b.size };
		}
		build_triangle_tree(items, 0, items.size(), corner_positions, traced.nodes, traced.triangles);
		// The leaves take the triangles in the items' final order: their corners and colors follow it.
		traced.corners.resize(items.size() * 3);
		traced.looks.resize(looks.size());
		float *tris = traced.triangles.ptrw();
		for (uint32_t k = 0; k < items.size(); k++) {
			const int t = items[k].index;
			for (int c = 0; c < 3; c++) {
				traced.corners[k * 3 + c] = corner_vertices[t * 3 + c];
			}
			memcpy(traced.looks.ptrw() + k * 8, &looks[t * 8], 8 * sizeof(float));
			const Color &color = colors[t];
			const bool has = color.a > 0.5f;
			tris[k * 12 + 3] = has ? color.r + 1.0f : 0.0f;
			tris[k * 12 + 7] = has ? color.g + 1.0f : 0.0f;
			tris[k * 12 + 11] = has ? color.b + 1.0f : 0.0f;
		}
		r_build.levels.push_back(traced);
	}
	return true;
}

// The level a traced skinned mesh is drawn at for a camera at p_eye (pick_level), by its root's distance and budget,
// its share of the root's triangles. Every triangle for the path-traced reference.
int PXTGI3D::_traced_level(const TracedMesh &p_traced, const Vector3 &p_eye) const {
	const TracedBuild *build = traced_builds.getptr(p_traced.build);
	if (path_traced_reference || build == nullptr) {
		return 0;
	}
	const Node *root = ObjectDB::get_instance<Node>(p_traced.root);
	const Node3D *root_3d = Object::cast_to<Node3D>(root);
	const float distance = root_3d ? root_3d->get_global_position().distance_to(p_eye) : p_traced.bounds.get_center().distance_to(p_eye);
	const int budget = root ? traced_budget(root, traced_mesh_triangles) : traced_mesh_triangles;
	LocalVector<int> triangles;
	for (const TracedLevel &level : build->levels) {
		triangles.push_back(level.corners.size() / 3);
	}
	return pick_level(triangles, p_traced.level, float(budget) * p_traced.share, distance, traced_mesh_full_distance);
}

// The levels of a mesh traced as its triangles where it stands (not skinned), made once per mesh and materials: each
// a geometry block (its tree and triangles in the mesh's space, each triangle with its color) under
// static_level_key(base, level). Returns the base key, 0 when it has no solid triangles.
uint64_t PXTGI3D::_static_build(MeshInstance3D *p_mesh) {
	const uint64_t base = mesh_materials_key(p_mesh, 0x5747a71cu);
	if (const LocalVector<int> *known = static_levels.getptr(base)) {
		return known->is_empty() ? 0 : base;
	}
	LocalVector<int> &triangles = static_levels.insert(base, LocalVector<int>())->value;
	LocalVector<SurfaceRead> surfaces;
	if (!read_surfaces(p_mesh, false, surfaces)) {
		return 0;
	}
	int levels = 0;
	for (const SurfaceRead &read : surfaces) {
		levels = MAX(levels, int(read.lods.size()));
	}
	for (int level = 0; level < levels; level++) {
		Vector<Vector3> corners;
		LocalVector<Color> colors;
		LocalVector<bool> glows;
		LocalVector<float> looks; // triangle_looks
		bool textured = false;
		for (const SurfaceRead &read : surfaces) {
			const int layer = _mesh_texture(read.texture, read.image);
			textured = textured || layer >= 0;
			const PackedInt32Array &indices = read.lods[MIN(level, int(read.lods.size()) - 1)];
			for (int t = 0; t + 2 < indices.size(); t += 3) {
				const int a = indices[t];
				const int b = indices[t + 1];
				const int c = indices[t + 2];
				if (a >= read.vertices.size() || b >= read.vertices.size() || c >= read.vertices.size()) {
					continue;
				}
				corners.push_back(read.vertices[a]);
				corners.push_back(read.vertices[b]);
				corners.push_back(read.vertices[c]);
				colors.push_back(triangle_color(read, a, b, c));
				glows.push_back(read.glows);
				looks.resize(colors.size() * 8);
				triangle_looks(read, layer, a, b, c, &looks[looks.size() - 8]);
			}
		}
		if (colors.is_empty()) {
			triangles.clear();
			return 0;
		}
		GeometryBlock block;
		LocalVector<TriangleItem> items;
		items.resize(colors.size());
		for (uint32_t i = 0; i < items.size(); i++) {
			AABB box(corners[i * 3], Vector3());
			box.expand_to(corners[i * 3 + 1]);
			box.expand_to(corners[i * 3 + 2]);
			items[i] = { box, box.get_center(), int(i), box.position, box.position + box.size };
		}
		Vector<float> nodes;
		build_triangle_tree(items, 0, items.size(), corners, nodes, block.triangles);
		block.nodes = pack_tree(nodes.ptr(), nodes.size() / PhysXGIEffect::NODE_FLOATS);
		float *tris = block.triangles.ptrw();
		// A glowing triangle's first w is negative (-0.25 without a color).
		for (uint32_t k = 0; k < items.size(); k++) {
			const Color &color = colors[items[k].index];
			const bool has = color.a > 0.5f;
			tris[k * 12 + 3] = has ? color.r + 1.0f : 0.0f;
			if (glows[items[k].index]) {
				tris[k * 12 + 3] = has ? -tris[k * 12 + 3] : -0.25f;
			}
			tris[k * 12 + 7] = has ? color.g + 1.0f : 0.0f;
			tris[k * 12 + 11] = has ? color.b + 1.0f : 0.0f;
		}
		if (textured) {
			block.looks.resize(looks.size());
			for (uint32_t k = 0; k < items.size(); k++) {
				memcpy(block.looks.ptrw() + k * 8, &looks[items[k].index * 8], 8 * sizeof(float));
			}
		}
		block.type = 5;
		block.bounds = AABB(corners[0], Vector3());
		for (const Vector3 &v : corners) {
			block.bounds.expand_to(v);
		}
		geometry_blocks.insert(static_level_key(base, level), block);
		triangles.push_back(colors.size());
	}
	return base;
}

// A traced mesh in this frame's pose: its triangles skinned into world space (as Godot skins it: each vertex by its
// bones' global poses times their bind poses, then the mesh's transform), its tree refit around them. Not when it isn't
// drawn (gone, hidden, no skeleton), nor when its pose is the one it was last skinned in.
PXTGI3D::SkinResult PXTGI3D::_skin_traced(TracedMesh &r_traced, float *r_nodes, float *r_triangles) {
	MeshInstance3D *mesh = ObjectDB::get_instance<MeshInstance3D>(r_traced.mesh);
	const TracedBuild *build = traced_builds.getptr(r_traced.build);
	if (build == nullptr) {
		return SKIN_NOT_DRAWN;
	}
	const TracedLevel &level = build->levels[r_traced.level];
	if (mesh == nullptr || !mesh->is_inside_tree() || !mesh->is_visible_in_tree() || mesh->get_skin_reference().is_null()) {
		return SKIN_NOT_DRAWN;
	}
	Skeleton3D *skeleton = Object::cast_to<Skeleton3D>(mesh->get_node_or_null(mesh->get_skeleton_path()));
	const Ref<Skin> skin = mesh->get_skin_reference()->get_skin();
	if (skeleton == nullptr || skin.is_null()) {
		return SKIN_NOT_DRAWN;
	}
	const Transform3D to_world = mesh->get_global_transform();
	LocalVector<Transform3D> binds;
	binds.resize(skin->get_bind_count());
	for (int i = 0; i < skin->get_bind_count(); i++) {
		int bone = skin->get_bind_bone(i);
		if (bone < 0) {
			bone = skeleton->find_bone(skin->get_bind_name(i));
		}
		binds[i] = to_world * (bone >= 0 && bone < skeleton->get_bone_count() ? skeleton->get_bone_global_pose(bone) * skin->get_bind_pose(i) : Transform3D());
	}
	// The same pose as last frame (a character standing still): nothing to skin, and the GI's history stands.
	const uint32_t pose = MAX(hash_murmur3_buffer(binds.ptr(), binds.size() * sizeof(Transform3D)), uint32_t(1));
	if (pose == r_traced.pose) {
		return SKIN_SAME;
	}
	r_traced.pose = pose;
	LocalVector<Vector3> posed;
	posed.resize(level.rest.size());
	const int influences = level.influences;
	for (uint32_t v = 0; v < level.rest.size(); v++) {
		Vector3 p;
		float total = 0.0f;
		for (int k = 0; k < influences; k++) {
			const float w = level.weights[v * influences + k];
			const int b = level.bones[v * influences + k];
			if (w > 0.0f && b >= 0 && b < int(binds.size())) {
				p += binds[b].xform(level.rest[v]) * w;
				total += w;
			}
		}
		posed[v] = total > 0.0f ? p / total : to_world.xform(level.rest[v]);
	}
	const int triangle_count = level.corners.size() / 3;
	for (int k = 0; k < triangle_count; k++) {
		for (int c = 0; c < 3; c++) {
			const Vector3 &p = posed[level.corners[k * 3 + c]];
			float *out = r_triangles + k * 12 + c * 4;
			out[0] = p.x;
			out[1] = p.y;
			out[2] = p.z;
		}
	}
	// Refit: a leaf's box from its triangles, an inner node's from its children (they come after it).
	const int node_count = level.nodes.size() / 8;
	Vector<float> refit = level.nodes;
	float *nodes = refit.ptrw();
	for (int node = node_count - 1; node >= 0; node--) {
		float *o = nodes + node * 8;
		int a;
		int count;
		memcpy(&a, &o[3], sizeof(int));
		memcpy(&count, &o[7], sizeof(int));
		Vector3 lo(1e30, 1e30, 1e30);
		Vector3 hi(-1e30, -1e30, -1e30);
		if (count > 0) {
			for (int k = a; k < a + count; k++) {
				for (int c = 0; c < 3; c++) {
					const float *p = r_triangles + k * 12 + c * 4;
					lo = lo.min(Vector3(p[0], p[1], p[2]));
					hi = hi.max(Vector3(p[0], p[1], p[2]));
				}
			}
		} else {
			const float *l = nodes + (node + 1) * 8;
			const float *r = nodes + a * 8;
			lo = Vector3(MIN(l[0], r[0]), MIN(l[1], r[1]), MIN(l[2], r[2]));
			hi = Vector3(MAX(l[4], r[4]), MAX(l[5], r[5]), MAX(l[6], r[6]));
		}
		o[0] = lo.x;
		o[1] = lo.y;
		o[2] = lo.z;
		o[4] = hi.x;
		o[5] = hi.y;
		o[6] = hi.z;
	}
	const Vector<float> packed = pack_tree(nodes, node_count);
	memcpy(r_nodes, packed.ptr(), packed.size() * sizeof(float));
	r_traced.bounds = AABB(Vector3(nodes[0], nodes[1], nodes[2]), Vector3(nodes[4] - nodes[0], nodes[5] - nodes[1], nodes[6] - nodes[2]));
	return SKIN_MOVED;
}

// What the GI looks at: the scene (in the editor, the scene being edited, not the editor's own nodes).
Node *PXTGI3D::_scan_root() const {
	if (Engine::get_singleton()->is_editor_hint() && get_tree()->get_edited_scene_root()) {
		return get_tree()->get_edited_scene_root();
	}
	return get_tree()->get_root();
}

void PXTGI3D::_track_all(Node *p_root) {
	tracked.clear();
	looks.clear();
	texture_averages.clear();
	surface_areas.clear();
	traced_builds.clear();
	viewport_worlds.clear();
	collect(p_root, attached_world, world_of(p_root->get_viewport()), tracked, viewport_worlds);
	tracked_root = p_root->get_instance_id();
	tracked_changed = true;
}

void PXTGI3D::_node_added(Node *p_node) {
	const Viewport *viewport = Object::cast_to<Viewport>(p_node);
	if (tracked_root.is_null() || (viewport == nullptr && !is_tracked(p_node))) {
		return;
	}
	const Node *root = ObjectDB::get_instance<Node>(tracked_root);
	if (root == nullptr || (root != get_tree()->get_root() && !root->is_ancestor_of(p_node))) {
		return;
	}
	if (viewport != nullptr) {
		viewport_worlds.insert(p_node->get_instance_id(), world_of(viewport));
	} else if (world_of(p_node->get_viewport()) == attached_world) {
		tracked.insert(p_node->get_instance_id());
		tracked_changed = true;
	}
}

void PXTGI3D::_node_removed(Node *p_node) {
	if (tracked.erase(p_node->get_instance_id())) {
		looks.erase(p_node->get_instance_id());
		tracked_changed = true;
	}
	viewport_worlds.erase(p_node->get_instance_id());
}

// A tracked shape's look (its body's mesh) or a mesh's own: albedo, emission.
Pair<Color, Color> PXTGI3D::_look_of(Node *p_node) const {
	Pair<Color, Color> look;
	if (MeshInstance3D *mesh = Object::cast_to<MeshInstance3D>(p_node)) {
		mesh_look(mesh, look.first, look.second);
	} else {
		body_look(p_node->get_parent(), look.first, look.second);
	}
	return look;
}

// The looks of the tracked shapes and meshes that glow or may glow, and of a slice of the rest, worked out again: a
// shape whose look changed is rewritten (r_changed); one that starts or stops giving off light or letting it through,
// or a collision shape given another Shape3D, means finding the shapes again. The glowing ones every frame: a lamp dimmed or switched off
// by its material changes the light at once (and they are few).
void PXTGI3D::_restyle_slice(LocalVector<int> &r_changed) {
	auto restyle = [&](const ObjectID &p_id) {
		Node *node = ObjectDB::get_instance<Node>(p_id);
		Pair<Color, Color> *known = looks.getptr(p_id);
		if (node == nullptr || known == nullptr) {
			return;
		}
		// A mesh asking to be traced, or no longer: find the shapes again.
		if (MeshInstance3D *mesh = Object::cast_to<MeshInstance3D>(node)) {
			if (wants_traced(mesh) != traced_nodes.has(p_id) || (static_root(mesh) != nullptr) != static_nodes.has(p_id)) {
				tracked_changed = true;
			}
			// Another mesh or material: its triangles read again.
			const int *at = entry_of.getptr(p_id);
			if (at && shapes[*at].mesh_levels && mesh->get_mesh().is_valid() && mesh_materials_key(mesh, 0x5747a71cu) != shapes[*at].mesh_levels) {
				tracked_changed = true;
			}
		}
		const Pair<Color, Color> look = _look_of(node);
		const int *index = entry_of.getptr(p_id);
		const CollisionShape3D *cs = Object::cast_to<CollisionShape3D>(node);
		if (cs && Object::cast_to<ConcavePolygonShape3D>(cs->get_shape().ptr())) {
			const uint32_t *glass = glass_of.getptr(p_id);
			if (glass_signature(body_glass(cs->get_parent())) != (glass ? *glass : 0)) {
				tracked_changed = true; // a pane turned solid or clear
			}
		}
		if (index) {
			if (cs && (cs->get_shape().is_valid() ? cs->get_shape()->get_instance_id() : ObjectID()) != shapes[*index].shape_resource) {
				tracked_changed = true;
			}
		}
		if (look.first == known->first && look.second == known->second) {
			return;
		}
		if ((look.second.get_luminance() > 0.0f) != (known->second.get_luminance() > 0.0f) && (index == nullptr || !(shapes[*index].may_glow || shapes[*index].glow_traced))) {
			tracked_changed = true;
		}
		if (lets_light_through(look) != lets_light_through(*known)) {
			tracked_changed = true;
		}
		*known = look;
		if (index) {
			shapes[*index].albedo = look.first;
			shapes[*index].emission = shapes[*index].traced >= 0 || shapes[*index].glow_traced ? Color(0, 0, 0) : look.second;
			r_changed.push_back(*index);
		}
	};
	for (const ObjectID &id : glow_order) {
		restyle(id);
	}
	const uint32_t count = look_order.size();
	for (uint32_t k = 0; k < count / 60 + 1 && count > 0; k++) {
		restyle(look_order[look_cursor++ % count]);
	}
}

// The mesh drawing an emissive shape and its glowing surface (the brightest, as its look takes); null when the glow
// isn't a surface's (given in metadata on the node, or no mesh).
MeshInstance3D *PXTGI3D::_emissive_mesh(int p_index, int &r_surface) const {
	const ShapeEntry &entry = shapes[p_index];
	Node *node = ObjectDB::get_instance<Node>(entry.shape_node);
	if (node == nullptr) {
		return nullptr;
	}
	MeshInstance3D *mesh = nullptr;
	if (entry.mesh_proxy || entry.mesh_levels) {
		mesh = Object::cast_to<MeshInstance3D>(node);
	} else if (node->get_parent() != nullptr && !node->get_parent()->has_meta(meta_emission())) {
		mesh = body_mesh(node->get_parent());
	}
	if (mesh == nullptr || mesh->get_mesh().is_null() || mesh->has_meta(meta_emission())) {
		return nullptr;
	}
	const Ref<Mesh> source = mesh->get_mesh();
	r_surface = -1;
	float brightest = 0.0f;
	for (int i = 0; i < source->get_surface_count(); i++) {
		// The brightest; while none glows, the first that may (switched off by its emission energy).
		const Ref<Material> material = surface_material(mesh, i);
		const float glow = material_glow(material).get_luminance();
		if (glow > brightest || (r_surface < 0 && material_may_glow(material))) {
			brightest = glow;
			r_surface = i;
		}
	}
	return r_surface < 0 ? nullptr : mesh;
}

// Where an emissive gives off light: the box of its mesh's glowing surface, not of the whole shape. A door frame with a
// thin strip of light otherwise shines from a slab the size of the door, around whatever stands by it, which can't
// shadow it from inside that slab. Falls back on the shape's own box when the glow isn't a surface's.
bool PXTGI3D::_emissive_frame(int p_index, Transform3D &r_to_world, AABB &r_local) {
	float type;
	Vector3 extents;
	if (!_shape_frame(p_index, r_to_world, type, extents)) {
		return false;
	}
	const EmissiveSurface *known = emissive_surfaces.getptr(p_index);
	if (known == nullptr) {
		EmissiveSurface found;
		int surface = -1;
		MeshInstance3D *mesh = _emissive_mesh(p_index, surface);
		if (mesh != nullptr) {
			const Array arrays = mesh->get_mesh()->surface_get_arrays(surface);
			const PackedVector3Array vertices = arrays[Mesh::ARRAY_VERTEX];
			if (!vertices.is_empty()) {
				found.bounds.position = vertices[0];
				for (const Vector3 &vertex : vertices) {
					found.bounds.expand_to(vertex);
				}
				found.mesh = mesh->get_instance_id();
			}
		}
		known = &emissive_surfaces.insert(p_index, found)->value;
	}
	const MeshInstance3D *mesh = ObjectDB::get_instance<MeshInstance3D>(known->mesh);
	if (mesh != nullptr && mesh->is_inside_tree()) {
		r_to_world = mesh->get_global_transform();
		r_local = known->bounds;
		return true;
	}
	return _entry_frame(p_index, r_to_world, r_local);
}

// Which way an emissive shape's glow faces, in the world: along its mesh's glowing surface (the brightest, as its look
// takes) when that surface mostly faces one way and is drawn one-sided; zero when it glows all round (a bulb, a
// double-sided material, a glow given in metadata).
Vector3 PXTGI3D::_emissive_facing(int p_index) {
	int surface = -1;
	MeshInstance3D *mesh = _emissive_mesh(p_index, surface);
	if (mesh == nullptr) {
		return Vector3();
	}
	const Ref<Mesh> source = mesh->get_mesh();
	const Ref<Material> material = surface_material(mesh, surface);
	const Ref<BaseMaterial3D> base = material;
	if (base.is_valid() && base->get_cull_mode() == BaseMaterial3D::CULL_DISABLED) {
		return Vector3();
	}
	const Ref<ShaderMaterial> shader_material = material;
	if (shader_material.is_valid() && shader_material->get_shader().is_valid() && shader_material->get_shader()->get_code().contains("cull_disabled")) {
		return Vector3();
	}
	const Vector<Vector3> *normals = surface_normals.getptr(source->get_instance_id());
	if (normals == nullptr) {
		// Each triangle's normal weighted by its area: a panel's front outweighs its rim, and opposite sides cancel
		// (a closed shape, a bulb, comes to about zero).
		Vector<Vector3> means;
		for (int i = 0; i < source->get_surface_count(); i++) {
			const Array arrays = source->surface_get_arrays(i);
			const PackedVector3Array vertices = arrays[Mesh::ARRAY_VERTEX];
			const PackedVector3Array vertex_normals = arrays[Mesh::ARRAY_NORMAL];
			PackedInt32Array indices = arrays[Mesh::ARRAY_INDEX];
			if (indices.is_empty()) {
				for (int k = 0; k < vertices.size(); k++) {
					indices.push_back(k);
				}
			}
			Vector3 sum;
			float area = 0.0f;
			if (vertex_normals.size() == vertices.size()) {
				for (int t = 0; t + 2 < indices.size(); t += 3) {
					const int a = indices[t];
					const int b = indices[t + 1];
					const int c = indices[t + 2];
					const float triangle = (vertices[b] - vertices[a]).cross(vertices[c] - vertices[a]).length() * 0.5f;
					sum += (vertex_normals[a] + vertex_normals[b] + vertex_normals[c]).normalized() * triangle;
					area += triangle;
				}
			}
			means.push_back(area > 0.0f ? sum / area : Vector3());
		}
		normals = &surface_normals.insert(source->get_instance_id(), means)->value;
	}
	// One-sided when its front is at least half of it (a panel with its rim: about 0.8; a bulb: 0.1).
	const Vector3 mean = surface < normals->size() ? (*normals)[surface] : Vector3();
	if (mean.length() < 0.5f) {
		return Vector3();
	}
	return mesh->get_global_basis().inverse().transposed().xform(mean).normalized();
}

void PXTGI3D::_rescan() {
	Node *root = _scan_root();
	if (root->get_instance_id() != tracked_root) {
		_track_all(root);
	}
	tracked_changed = false;
	frames_since_rescan = 0;
	surface_normals.clear();
	emissive_surfaces.clear();
	chosen_emissives.clear();
	lit_emissives.clear();
	HashMap<ObjectID, int> old_levels; // a traced mesh keeps its level across a rescan
	for (const ShapeEntry &entry : shapes) {
		if (entry.mesh_levels) {
			old_levels.insert(entry.shape_node, entry.level);
		}
	}
	shapes.clear();
	suns.clear();
	omnis.clear();
	spots.clear();
	probes.clear();
	look_order.clear();
	glow_order.clear();
	entry_of.clear();
	for (const TracedMesh &traced : traced_meshes) {
		old_levels.insert(traced.mesh, traced.level);
	}
	traced_meshes.clear();
	traced_nodes.clear();
	static_nodes.clear();
	glass_of.clear();
	glass_wholes.clear();
	// The skinned meshes traced as their triangles. Their skeletons' physical bones' capsules are left out, and so are
	// the shapes of their bodies they cover (traced_boxes): the mesh stands for the character, and the shapes would poke
	// through it.
	HashMap<ObjectID, TracedMesh> traced_found;
	HashMap<ObjectID, int> root_triangles; // all the triangles of a root's traced meshes
	HashSet<ObjectID> traced_skeletons;
	HashMap<ObjectID, LocalVector<AABB>> traced_boxes; // by body: its traced meshes' world boxes
	HashMap<ObjectID, bool> all_traced; // by body: whether every mesh drawn for it is traced
	auto add_box = [&](MeshInstance3D *p_mesh) {
		if (const CollisionObject3D *body = traced_body(p_mesh)) {
			traced_boxes[body->get_instance_id()].push_back(p_mesh->get_global_transform().xform(p_mesh->get_aabb()));
		}
	};
	for (const ObjectID &id : tracked) {
		MeshInstance3D *mesh = ObjectDB::get_instance<MeshInstance3D>(id);
		Node *root = mesh != nullptr ? traced_root(mesh) : nullptr;
		if (root == nullptr) {
			continue;
		}
		traced_nodes.insert(id);
		const uint64_t build = _traced_build(mesh);
		if (build == 0) {
			continue;
		}
		TracedMesh traced;
		traced.mesh = id;
		traced.root = root->get_instance_id();
		traced.build = build;
		const LocalVector<TracedLevel> &levels = traced_builds[build].levels;
		const int *old_level = old_levels.getptr(id);
		traced.level = old_level ? MIN(*old_level, int(levels.size()) - 1) : int(levels.size()) - 1;
		traced.share = float(levels[0].corners.size() / 3);
		root_triangles[traced.root] += levels[0].corners.size() / 3;
		traced_found.insert(id, traced);
		if (Skeleton3D *skeleton = Object::cast_to<Skeleton3D>(mesh->get_node_or_null(mesh->get_skeleton_path()))) {
			traced_skeletons.insert(skeleton->get_instance_id());
		}
		add_box(mesh);
	}
	for (KeyValue<ObjectID, TracedMesh> &E : traced_found) {
		E.value.share /= float(MAX(root_triangles[E.value.root], 1));
	}
	// The other meshes traced as their triangles where they stand: every one not kept out of GI nor told not to
	// (static_root), but this node's own debug view. A glowing one glows where its glowing surfaces' triangles are hit.
	struct StaticFound {
		uint64_t base = 0;
		ObjectID root;
		int level = 0;
	};
	HashMap<ObjectID, StaticFound> static_found;
	for (const ObjectID &id : tracked) {
		MeshInstance3D *mesh = ObjectDB::get_instance<MeshInstance3D>(id);
		Node *root = mesh != nullptr ? static_root(mesh) : nullptr;
		if (root == nullptr || is_ancestor_of(mesh)) {
			continue;
		}
		static_nodes.insert(id);
		const uint64_t base = _static_build(mesh);
		if (base == 0) {
			continue;
		}
		const int levels = static_levels[base].size();
		const int *old_level = old_levels.getptr(id);
		static_found.insert(id, { base, root->get_instance_id(), old_level ? MIN(*old_level, levels - 1) : levels - 1 });
		add_box(mesh);
	}
	for (const ObjectID &id : tracked) {
		Node *n = ObjectDB::get_instance<Node>(id);
		if (n == nullptr) {
			continue;
		}
		if (Object::cast_to<DirectionalLight3D>(n)) {
			suns.push_back(id);
			continue;
		} else if (Object::cast_to<OmniLight3D>(n)) {
			omnis.push_back(id);
			continue;
		} else if (Object::cast_to<SpotLight3D>(n)) {
			spots.push_back(id);
			continue;
		} else if (Object::cast_to<ReflectionProbe>(n)) {
			probes.push_back(id);
			continue;
		} else if (Object::cast_to<Light3D>(n)) {
			continue;
		}
		const Pair<Color, Color> *look = looks.getptr(id);
		if (look == nullptr) {
			look = &looks.insert(id, _look_of(n))->value;
		}
		look_order.push_back(id);
		const bool glows = look->second.get_luminance() > 0.0f || may_glow(n);
		if (glows) {
			glow_order.push_back(id);
		}
		ShapeEntry entry;
		entry.shape_node = id;
		entry.albedo = look->first;
		entry.emission = look->second;
		entry.may_glow = glows;
		if (MeshInstance3D *mesh = Object::cast_to<MeshInstance3D>(n)) {
			if (const TracedMesh *traced = traced_found.getptr(id)) {
				// A skinned mesh traced as its triangles (its glow, if any, isn't: it lights nothing).
				entry.traced = traced_meshes.size();
				traced_meshes.push_back(*traced);
				entry.geometry_type = 5;
				entry.emission = Color(0, 0, 0);
				entry_of.insert(id, shapes.size());
				shapes.push_back(entry);
				continue;
			}
			if (const StaticFound *found = static_found.getptr(id)) {
				entry.mesh_levels = found->base;
				entry.root = found->root;
				entry.level = found->level;
				entry.geometry_type = 5;
				entry.geometry_key = static_level_key(found->base, found->level);
				entry.local_bounds = geometry_blocks[entry.geometry_key].bounds;
				const CollisionObject3D *body = traced_body(mesh);
				entry.fixed = body == nullptr || (Object::cast_to<StaticBody3D>(body) && !Object::cast_to<AnimatableBody3D>(body));
				entry_of.insert(id, shapes.size());
				shapes.push_back(entry);
				continue;
			}
			// A mesh right under a body is drawn for it: its shapes stand for it.
			if (Object::cast_to<CollisionObject3D>(mesh->get_parent())) {
				continue;
			}
			// A mesh outside any body only counts while it gives off light, or may (a lamp switched off by its emission
			// energy: it stays where it is), and not when it's kept out of GI, as Godot's own GI leaves it out.
			if (mesh->get_mesh().is_null() || !glows || mesh->get_gi_mode() == GeometryInstance3D::GI_MODE_DISABLED || mesh_has_collision(mesh)) {
				continue;
			}
			entry.mesh_proxy = true;
		} else {
			CollisionShape3D *cs = Object::cast_to<CollisionShape3D>(n);
			// Left out where its body's traced meshes stand for it: all of the body's when every mesh drawn for it is
			// traced, else those they cover.
			Node *body = cs->get_parent();
			if (const LocalVector<AABB> *boxes = traced_boxes.getptr(body->get_instance_id())) {
				bool *all = all_traced.getptr(body->get_instance_id());
				if (all == nullptr) {
					LocalVector<MeshInstance3D *> drawn;
					collect_meshes(body, drawn);
					bool every = !drawn.is_empty();
					for (MeshInstance3D *m : drawn) {
						every = every && (traced_found.has(m->get_instance_id()) || static_found.has(m->get_instance_id()));
					}
					all = &all_traced.insert(body->get_instance_id(), every)->value;
				}
				if (*all || covered_by(cs, *boxes)) {
					continue;
				}
			}
			if (const PhysicalBone3D *bone = Object::cast_to<PhysicalBone3D>(cs->get_parent())) {
				const Skeleton3D *skeleton = bone->get_skeleton();
				if (skeleton != nullptr && traced_skeletons.has(skeleton->get_instance_id())) {
					continue;
				}
			}
			entry.fixed = Object::cast_to<StaticBody3D>(cs->get_parent()) && !Object::cast_to<AnimatableBody3D>(cs->get_parent());
			// A shape left of a body whose look's mesh is traced: that mesh glows, not this.
			if (MeshInstance3D *drawn = body_mesh(body); drawn != nullptr && static_found.has(drawn->get_instance_id())) {
				entry.glow_traced = true;
				entry.emission = Color(0, 0, 0);
				entry.may_glow = false;
			}
			bool cut = false;
			if (cs->get_shape().is_valid()) {
				if (Object::cast_to<ConcavePolygonShape3D>(cs->get_shape().ptr())) {
					if (const uint32_t signature = glass_signature(body_glass(cs->get_parent()))) {
						glass_of.insert(id, signature);
						uint64_t whole;
						if (_geometry_for(cs, whole, true)) {
							glass_wholes.push_back(whole);
						}
					}
				}
				entry.shape_resource = cs->get_shape()->get_instance_id();
				if (const GeometryBlock *block = _geometry_for(cs, entry.geometry_key)) {
					entry.geometry_type = block->type;
					entry.local_bounds = block->bounds;
					cut = block->cut;
				}
			}
			// Glass: the light goes through, as it does in the image (its look is still followed, as it can turn
			// solid). Of a mesh whose glass is cut out, the rest (the frame) stays.
			if (lets_light_through(*look) && !cut) {
				continue;
			}
		}
		entry_of.insert(id, shapes.size());
		shapes.push_back(entry);
	}
	// Those with a visibility range (read each frame, as it can be set at any time) or a visibility parent.
	for (ShapeEntry &entry : shapes) {
		if (GeometryInstance3D *node = ObjectDB::get_instance<GeometryInstance3D>(entry.shape_node)) {
			GeometryInstance3D *parent = visibility_parent_of(node);
			entry.range_parent = parent ? parent->get_instance_id() : ObjectID();
			entry.ranged = true;
		}
	}
	body_entries.clear();
	proxy_entries.clear();
	// Those that glow, and those that may (a lamp switched off by its emission energy): switched on, it's among them.
	emissive_entries.clear();
	for (uint32_t i = 0; i < shapes.size(); i++) {
		if (shapes[i].may_glow && shapes[i].traced < 0) {
			emissive_entries.push_back(i);
		}
	}
	// Where each emissive's glow is on its shape: its glowing surface's box in the shape's frame (the mesh and the
	// shape move together, so it holds as the body moves), grown 5 cm so that a hit on the collision face over a
	// strip set a little into the mesh counts.
	for (int i : emissive_entries) {
		ShapeEntry &entry = shapes[i];
		entry.glow_region_set = false;
		if (entry.mesh_levels) {
			continue; // its triangles say where it glows
		}
		Transform3D mesh_frame;
		AABB surface_box;
		Transform3D shape_frame;
		float type;
		Vector3 extents;
		if (!_emissive_frame(i, mesh_frame, surface_box) || !_shape_frame(i, shape_frame, type, extents)) {
			continue;
		}
		const EmissiveSurface *surface = emissive_surfaces.getptr(i);
		if (surface == nullptr || surface->mesh.is_null()) {
			continue;
		}
		AABB region = (shape_frame.affine_inverse() * mesh_frame).xform(surface_box);
		Vector3 grow;
		for (int a = 0; a < 3; a++) {
			grow[a] = 0.05f / MAX(shape_frame.basis.get_column(a).length(), 1e-4f);
		}
		region.position -= grow;
		region.size += grow * 2.0f;
		entry.glow_region = region;
		entry.glow_region_set = true;
	}
	shape_signature = 0;
	for (uint32_t i = 0; i < shapes.size(); i++) {
		Object *node = ObjectDB::get_instance(shapes[i].shape_node);
		shape_signature = hash_murmur3_one_64(uint64_t(shapes[i].shape_node), shape_signature);
		if (shapes[i].mesh_proxy || shapes[i].traced >= 0 || shapes[i].mesh_levels) {
			proxy_entries.push_back(i);
		} else if (CollisionShape3D *cs = Object::cast_to<CollisionShape3D>(node)) {
			body_entries[cs->get_parent()->get_instance_id()].push_back(i);
			shape_signature = hash_murmur3_one_64(cs->get_shape().is_valid() ? uint64_t(cs->get_shape()->get_instance_id()) : 0, shape_signature);
			shape_signature = hash_murmur3_one_64(shapes[i].geometry_key, shape_signature);
		}
	}
	mesh_shapes = false;
	for (const ShapeEntry &entry : shapes) {
		mesh_shapes = mesh_shapes || entry.geometry_type == 5;
	}
	// The geometry buffer: each hull's planes, each mesh's tree and triangles, laid end to end (in vec4s). Kept as it is
	// while it holds every shape's, as a new one is uploaded whole: laid out again when one is missing, or when most of
	// it is no longer used. The meshes with glass are in it whole too, so a pane turning solid or clear finds its other
	// version there.
	HashSet<uint64_t> wanted;
	int64_t wanted_size = 0;
	bool rebuild = false;
	auto want = [&](uint64_t p_key) {
		if (wanted.has(p_key)) {
			return;
		}
		wanted.insert(p_key);
		const GeometryBlock &block = geometry_blocks[p_key];
		wanted_size += block.planes.size() + block.nodes.size() + block.triangles.size() + block.looks.size();
	};
	for (const ShapeEntry &entry : shapes) {
		if (entry.mesh_levels) {
			// Each of its levels, so the one it's traced at can change without laying the buffer out again.
			for (uint32_t level = 0; level < static_levels[entry.mesh_levels].size(); level++) {
				const uint64_t key = static_level_key(entry.mesh_levels, level);
				want(key);
				rebuild = rebuild || !geometry_placed.has(key);
			}
		} else if (entry.geometry_type && entry.traced < 0) {
			want(entry.geometry_key);
			rebuild = rebuild || !geometry_placed.has(entry.geometry_key);
		} else if (entry.traced >= 0) {
			// A skinned mesh's looks don't move with it: only they are here, each level's likewise.
			const uint64_t build = traced_meshes[entry.traced].build;
			const LocalVector<TracedLevel> &levels = traced_builds[build].levels;
			for (uint32_t level = 0; level < levels.size(); level++) {
				const uint64_t key = static_level_key(build, level);
				if (!geometry_blocks.has(key)) {
					GeometryBlock block;
					block.looks = levels[level].looks;
					geometry_blocks.insert(key, block);
				}
				want(key);
				rebuild = rebuild || !geometry_placed.has(key);
			}
		}
	}
	for (uint64_t key : glass_wholes) {
		want(key);
	}
	if (rebuild || wanted_size * 3 < geometry.size()) {
		geometry.clear();
		geometry_placed.clear();
		mesh_ranges.clear();
		for (uint64_t key : wanted) {
			const GeometryBlock &block = geometry_blocks[key];
			const int base = geometry.size() / 4;
			// The mesh's node and triangle indices are relative: the shader adds these bases.
			const int triangles_at = base + block.nodes.size() / 4;
			geometry_placed.insert(key, Vector3i(base, block.type == 4 ? block.planes.size() / 4 : triangles_at, block.looks.is_empty() ? -1 : triangles_at + block.triangles.size() / 4));
			if (!block.triangles.is_empty()) {
				mesh_ranges.push_back(Vector2i(triangles_at, block.triangles.size() / 12));
			}
			geometry.append_array(block.planes);
			geometry.append_array(block.nodes);
			geometry.append_array(block.triangles);
			geometry.append_array(block.looks);
		}
		geometry_version = ++versions;
	}
	for (ShapeEntry &entry : shapes) {
		if (entry.geometry_type && entry.traced < 0) {
			const Vector3i &at = geometry_placed[entry.geometry_key];
			entry.geometry_a = at.x;
			entry.geometry_b = at.y;
			entry.geometry_looks = at.z;
		}
	}
	_lay_out_traced();
}

// The traced meshes' trees and triangles at their levels, after the static geometry (skinned in place every frame).
void PXTGI3D::_lay_out_traced() {
	dynamic_geometry.clear();
	dynamic_mesh_ranges.clear();
	HashMap<ObjectID, int> characters;
	for (ShapeEntry &entry : shapes) {
		if (entry.traced < 0) {
			continue;
		}
		TracedMesh &traced = traced_meshes[entry.traced];
		const TracedLevel &level = traced_builds[traced.build].levels[traced.level];
		traced.at = dynamic_geometry.size();
		traced.pose = 0; // at rest here until skinned
		const int base = (geometry.size() + traced.at) / 4;
		const Vector<float> nodes = pack_tree(level.nodes.ptr(), level.nodes.size() / PhysXGIEffect::NODE_FLOATS);
		entry.geometry_a = base;
		entry.geometry_b = base + nodes.size() / 4;
		entry.geometry_looks = geometry_placed[static_level_key(traced.build, traced.level)].z;
		traced.packed_floats = nodes.size();
		dynamic_geometry.append_array(nodes);
		dynamic_geometry.append_array(level.triangles);
		const int character = characters.insert(traced.root, characters.has(traced.root) ? characters[traced.root] : characters.size())->value;
		dynamic_mesh_ranges.push_back(Vector3i(entry.geometry_b, level.triangles.size() / 12, character));
	}
	dynamic_version = ++versions;
}

// Where shape p_index is and its local bounds (an emissive's box); false when it can't be traced.
bool PXTGI3D::_entry_frame(int p_index, Transform3D &r_to_world, AABB &r_local) const {
	float record[PhysXGIEffect::PRIMITIVE_FLOATS];
	AABB world;
	if (!_write_entry(p_index, record, world)) {
		return false;
	}
	// The record holds world-to-local rows: their inverse is the shape's frame; its local box from the world one.
	Transform3D to_local;
	for (int r = 0; r < 3; r++) {
		to_local.basis.rows[r] = Vector3(record[r * 4 + 0], record[r * 4 + 1], record[r * 4 + 2]);
		to_local.origin[r] = record[r * 4 + 3];
	}
	r_to_world = to_local.affine_inverse();
	r_local = to_local.xform(world);
	const ShapeEntry &entry = shapes[p_index];
	if (entry.geometry_type) {
		r_local = entry.local_bounds;
	} else {
		const float type = record[12];
		const Vector3 e(record[13], record[14], record[15]);
		r_local = type == 1.0f ? AABB(-Vector3(e.x, e.x, e.x), Vector3(2, 2, 2) * e.x) : AABB(-e, e * 2.0f);
	}
	return true;
}

// Where shape p_index is and what it is (type, extents), from its node; false when it can't be traced (gone, hidden,
// disabled).
bool PXTGI3D::_shape_frame(int p_index, Transform3D &r_to_world, float &r_type, Vector3 &r_extents) const {
	const ShapeEntry &entry = shapes[p_index];
	if (entry.range_hidden) {
		return false;
	}
	float type = 0.0f;
	Vector3 extents;
	Transform3D to_world;
	if (entry.traced >= 0) {
		// Its triangles are skinned into world space: its frame is the world's.
		MeshInstance3D *mesh = ObjectDB::get_instance<MeshInstance3D>(entry.shape_node);
		if (mesh == nullptr || !mesh->is_inside_tree() || !mesh->is_visible_in_tree()) {
			return false;
		}
		type = 5.0f;
	} else if (entry.mesh_levels) {
		MeshInstance3D *mesh = ObjectDB::get_instance<MeshInstance3D>(entry.shape_node);
		if (mesh == nullptr || !mesh->is_inside_tree() || !mesh->is_visible_in_tree()) {
			return false;
		}
		to_world = mesh->get_global_transform();
		type = 5.0f;
	} else if (entry.mesh_proxy) {
		MeshInstance3D *mesh = ObjectDB::get_instance<MeshInstance3D>(entry.shape_node);
		if (mesh == nullptr || !mesh->is_inside_tree() || !mesh->is_visible_in_tree() || mesh->get_mesh().is_null()) {
			return false;
		}
		const AABB bounds = mesh->get_aabb();
		extents = bounds.size * 0.5f;
		to_world = mesh->get_global_transform() * Transform3D(Basis(), bounds.get_center());
	} else {
		CollisionShape3D *cs = ObjectDB::get_instance<CollisionShape3D>(entry.shape_node);
		if (cs == nullptr || cs->is_disabled() || !cs->is_inside_tree() || !cs->is_visible_in_tree() || cs->get_shape().is_null()) {
			return false;
		}
		to_world = cs->get_global_transform();
		Ref<Shape3D> shape = cs->get_shape();
		if (entry.geometry_type) {
			type = float(entry.geometry_type);
		} else if (Ref<BoxShape3D> box = shape; box.is_valid()) {
			extents = box->get_size() * 0.5f;
		} else if (Ref<SphereShape3D> sphere = shape; sphere.is_valid()) {
			type = 1.0f;
			extents = Vector3(sphere->get_radius(), 0, 0);
		} else if (Ref<CapsuleShape3D> capsule = shape; capsule.is_valid()) {
			type = 2.0f;
			extents = Vector3(capsule->get_radius(), capsule->get_height() * 0.5f, capsule->get_radius());
		} else if (Ref<CylinderShape3D> cylinder = shape; cylinder.is_valid()) {
			type = 3.0f;
			extents = Vector3(cylinder->get_radius(), cylinder->get_height() * 0.5f, cylinder->get_radius());
		} else {
			return false;
		}
	}
	r_to_world = to_world;
	r_type = type;
	r_extents = extents;
	return true;
}

// Shape p_index's GPU record and world bounds, placed at p_to_world.
void PXTGI3D::_pack_entry(int p_index, const Transform3D &p_to_world, float p_type, const Vector3 &p_extents, float *r_out, AABB &r_bounds) const {
	const ShapeEntry &entry = shapes[p_index];
	const float type = p_type;
	const Vector3 extents = p_extents;
	const Transform3D to_local = p_to_world.affine_inverse();
	const AABB local_bounds = entry.geometry_type ? entry.local_bounds : (type == 1.0f ? AABB(-Vector3(extents.x, extents.x, extents.x), Vector3(2, 2, 2) * extents.x) : AABB(-extents, extents * 2.0f));
	r_bounds = p_to_world.xform(local_bounds);
	float *p = r_out;
	for (int r = 0; r < 3; r++) {
		p[r * 4 + 0] = to_local.basis.rows[r].x;
		p[r * 4 + 1] = to_local.basis.rows[r].y;
		p[r * 4 + 2] = to_local.basis.rows[r].z;
		p[r * 4 + 3] = to_local.origin[r];
	}
	p[12] = type;
	p[13] = extents.x;
	p[14] = extents.y;
	p[15] = extents.z;
	if (entry.geometry_type) {
		store_int(&p[13], entry.geometry_a);
		store_int(&p[14], entry.geometry_b);
		store_int(&p[15], entry.geometry_looks);
	}
	p[16] = entry.albedo.r;
	p[17] = entry.albedo.g;
	p[18] = entry.albedo.b;
	p[19] = 1.0f;
	p[20] = entry.emission.r;
	p[21] = entry.emission.g;
	p[22] = entry.emission.b;
	p[23] = entry.fixed ? 1.0f : 0.0f;
	const Vector3 lo = entry.glow_region.position;
	const Vector3 hi = entry.glow_region.get_end();
	p[24] = lo.x;
	p[25] = lo.y;
	p[26] = lo.z;
	p[27] = entry.mesh_levels ? 2.0f : (entry.glow_region_set ? 1.0f : 0.0f); // 2: where its triangles glow
	p[28] = hi.x;
	p[29] = hi.y;
	p[30] = hi.z;
	p[31] = entry.traced >= 0 ? 1.0f : 0.0f; // a traced mesh: its hits never take the screen's light
}

// Shape p_index's GPU record and world bounds, from its node; false when it can't be traced.
bool PXTGI3D::_write_entry(int p_index, float *r_out, AABB &r_bounds) const {
	Transform3D to_world;
	float type;
	Vector3 extents;
	if (!_shape_frame(p_index, to_world, type, extents)) {
		return false;
	}
	_pack_entry(p_index, to_world, type, extents, r_out, r_bounds);
	return true;
}

// As _write_entry, also noting where the shape sits on its body, for the frames its body moves.
bool PXTGI3D::_refresh_entry(int p_index, float *r_out, AABB &r_bounds) {
	ShapeEntry &entry = shapes[p_index];
	entry.posed = false;
	if (!_shape_frame(p_index, entry.in_body, entry.type, entry.extents)) {
		return false;
	}
	const Transform3D to_world = entry.in_body;
	_pack_entry(p_index, to_world, entry.type, entry.extents, r_out, r_bounds);
	if (!entry.mesh_proxy && entry.traced < 0 && entry.mesh_levels == 0) {
		const Node3D *body = ObjectDB::get_instance<CollisionShape3D>(entry.shape_node)->get_parent_node_3d();
		if (body) {
			entry.in_body = body->get_global_transform().affine_inverse() * to_world;
			entry.posed = true;
		}
	}
	return true;
}

// Whether the physics backend reports the bodies it moved (into moved_poses). None does yet, so every shape is
// checked each frame; a backend hook would fill moved_poses in NOTIFICATION_INTERNAL_PHYSICS_PROCESS.
static bool moved_bodies_reported() {
	return false;
}

// The shapes' records and their tree, refreshed for what changed: a rescan that finds different shapes rebuilds the
// tree; otherwise only the shapes on bodies PhysX moved are rewritten, placed from the bodies' poses (and a slice of
// every shape each frame from its node, to catch bodies moved outside the simulation and shapes edited, hidden or
// disabled) and the tree is refit around them, rebuilt after a while of motion to stay tight.
// As Godot culls p_node by its visibility range and parent from p_eye: -1 hidden (too far, or by its parent), 1 hidden
// too close (its visibility children show), 0 shown, 2 shown fading. Fading counts as shown, as both levels are drawn.
int PXTGI3D::_range_state(Node *p_node, const Vector3 &p_eye, HashMap<ObjectID, int> &r_known) {
	GeometryInstance3D *node = Object::cast_to<GeometryInstance3D>(p_node);
	if (node == nullptr) {
		return 0;
	}
	const ObjectID id = node->get_instance_id();
	if (const int *known = r_known.getptr(id)) {
		return *known;
	}
	r_known.insert(id, -1); // a cycle hides, as Godot refuses it
	GeometryInstance3D *parent = visibility_parent_of(node);
	if (parent != nullptr && parent != node) {
		const int above = _range_state(parent, p_eye, r_known);
		if (above != 1 && above != 2) {
			return -1;
		}
	}
	int state = 0;
	if (has_visibility_range(node)) {
		const AABB box = node->get_custom_aabb().has_volume() ? node->get_custom_aabb() : node->get_aabb();
		const float distance = p_eye.distance_to(node->get_global_transform().xform(box).get_center());
		const float begin = node->get_visibility_range_begin();
		const float end = node->get_visibility_range_end();
		const bool fades = node->get_visibility_range_fade_mode() != GeometryInstance3D::VISIBILITY_RANGE_FADE_DISABLED;
		float begin_offset = -node->get_visibility_range_begin_margin();
		float end_offset = node->get_visibility_range_end_margin();
		// Without fading the margins are hysteresis: shown, it stays shown out to them; hidden, in to them.
		const bool *was = range_shown.getptr(id);
		if (!fades && !(was && *was)) {
			begin_offset = -begin_offset;
			end_offset = -end_offset;
		}
		if (end > 0.0f && distance > end + end_offset) {
			state = -1;
		} else if (begin > 0.0f && distance < begin + begin_offset) {
			state = 1;
		} else if (fades && ((end > 0.0f && distance > end - end_offset) || (begin > 0.0f && distance < begin - begin_offset))) {
			state = 2;
		}
		range_shown[id] = state == 0 || state == 2;
	}
	r_known[id] = state;
	return state;
}

void PXTGI3D::_update_primitives(PhysXGIEffect::Snapshot &r_snapshot, const Vector3 &p_eye) {
	constexpr int PF = PhysXGIEffect::PRIMITIVE_FLOATS;
	bool rebuild = false;
	// A viewport given another world (own_world_3d switched, say): its nodes come or go without a signal.
	for (const KeyValue<ObjectID, ObjectID> &E : viewport_worlds) {
		if (world_of(ObjectDB::get_instance<Viewport>(E.key)) != E.value) {
			tracked_root = ObjectID();
			break;
		}
	}
	// The shapes found again when tracked nodes came or went, at most every 10 frames (a stream of spawned debris
	// doesn't rebuild the tree every frame).
	if (tracked_root.is_null() || (tracked_changed && ++frames_since_rescan >= 10)) {
		const uint32_t before = shape_signature;
		_rescan();
		rebuild = shape_signature != before || mesh_shapes != tree_mesh_walk;
	}
	if (rebuild) {
		movers.clear(); // the shapes are numbered anew
	}
	// The meshes Godot doesn't draw from here by their visibility ranges (HLOD): left out while so.
	HashMap<ObjectID, int> range_known;
	for (ShapeEntry &entry : shapes) {
		if (!entry.ranged) {
			continue;
		}
		GeometryInstance3D *node = ObjectDB::get_instance<GeometryInstance3D>(entry.shape_node);
		if (node == nullptr || (entry.range_parent.is_null() && !has_visibility_range(node))) {
			entry.range_hidden = false;
			continue;
		}
		const int state = _range_state(node, p_eye, range_known);
		entry.range_hidden = state != 0 && state != 2;
	}
	// Each traced mesh at the level its distance calls for: laid out again when one changes.
	bool relaid = false;
	for (TracedMesh &traced : traced_meshes) {
		const int level = _traced_level(traced, p_eye);
		if (level != traced.level) {
			traced.level = level;
			relaid = true;
		}
	}
	if (relaid) {
		_lay_out_traced();
		rebuild = true;
	}
	// Each mesh traced where it stands at the level its distance calls for (all its levels are in the geometry buffer:
	// only its record changes).
	for (uint32_t i = 0; i < shapes.size(); i++) {
		ShapeEntry &entry = shapes[i];
		const LocalVector<int> *levels = entry.mesh_levels ? static_levels.getptr(entry.mesh_levels) : nullptr;
		if (levels == nullptr || levels->is_empty()) {
			continue;
		}
		int level = 0;
		if (!path_traced_reference) {
			const AABB box = i < entry_bounds.size() ? entry_bounds[i] : AABB(p_eye, Vector3());
			const float distance = (p_eye.clamp(box.position, box.get_end()) - p_eye).length();
			const Node *root = ObjectDB::get_instance<Node>(entry.root);
			const int budget = root ? traced_budget(root, traced_mesh_triangles) : traced_mesh_triangles;
			level = pick_level(*levels, entry.level, float(budget), distance, traced_mesh_full_distance);
		}
		if (level != entry.level) {
			entry.level = level;
			entry.geometry_key = static_level_key(entry.mesh_levels, level);
			const Vector3i &at = geometry_placed[entry.geometry_key];
			entry.geometry_a = at.x;
			entry.geometry_b = at.y;
			entry.geometry_looks = at.z;
			entry.local_bounds = geometry_blocks[entry.geometry_key].bounds;
		}
	}
	LocalVector<Pair<int, AABB>> moved; // the shapes that moved this frame, and their bounds before
	// The traced meshes in this frame's pose, in place in their part of the geometry (its own upload); a mesh not drawn
	// keeps its last pose, and its shape goes untraced.
	bool skinned = false;
	for (ShapeEntry &entry : shapes) {
		if (entry.traced < 0 || entry.range_hidden) {
			continue;
		}
		TracedMesh &traced = traced_meshes[entry.traced];
		float *nodes = dynamic_geometry.ptrw() + traced.at;
		if (_skin_traced(traced, nodes, nodes + traced.packed_floats) == SKIN_MOVED) {
			entry.local_bounds = traced.bounds;
			skinned = true;
		}
	}
	if (skinned) {
		dynamic_version = ++versions;
	}
	const int n = shapes.size();
	LocalVector<int> changed;
	if (rebuild || entry_floats.size() != uint32_t(n * PF)) {
		entry_floats.resize(n * PF);
		entry_bounds.resize(n);
		entry_valid.resize(n);
		for (int i = 0; i < n; i++) {
			entry_valid[i] = _refresh_entry(i, &entry_floats[i * PF], entry_bounds[i]);
		}
		rebuild = true;
	} else {
		// Each candidate with the pose of the PhysX body that moved it (its shapes placed from it), or none (read from
		// its node).
		LocalVector<Pair<int, const Transform3D *>> candidates;
		LocalVector<int> restyled;
		_restyle_slice(restyled);
		for (int i : restyled) {
			candidates.push_back({ i, nullptr });
		}
		if (!moved_bodies_reported()) {
			for (int i = 0; i < n; i++) {
				candidates.push_back({ i, nullptr });
			}
		} else {
			for (const KeyValue<ObjectID, Transform3D> &E : moved_poses) {
				if (const LocalVector<int> *list = body_entries.getptr(E.key)) {
					for (int i : *list) {
						candidates.push_back({ i, &E.value });
					}
				}
			}
			for (int i : proxy_entries) {
				candidates.push_back({ i, nullptr });
			}
			// And a slice of every shape read from its node (all in half a second), for bodies moved outside the
			// simulation and shapes edited, hidden or disabled.
			for (int k = 0; k < n / 30 + 1 && n > 0; k++) {
				candidates.push_back({ int(verify_cursor++ % uint32_t(n)), nullptr });
			}
		}
		float scratch[PF];
		AABB bounds;
		for (const Pair<int, const Transform3D *> &c : candidates) {
			const int i = c.first;
			const ShapeEntry &entry = shapes[i];
			bool valid;
			if (c.second && entry.posed && entry_valid[i]) {
				_pack_entry(i, *c.second * entry.in_body, entry.type, entry.extents, scratch, bounds);
				valid = true;
			} else {
				valid = _refresh_entry(i, scratch, bounds);
			}
			if (valid != bool(entry_valid[i])) {
				rebuild = true;
			}
			entry_valid[i] = valid;
			if (valid && memcmp(scratch, &entry_floats[i * PF], sizeof(scratch)) != 0) {
				memcpy(&entry_floats[i * PF], scratch, sizeof(scratch));
				moved.push_back({ i, entry_bounds[i] });
				entry_bounds[i] = bounds;
				changed.push_back(i);
			}
		}
		if (rebuild) {
			for (int i = 0; i < n; i++) {
				entry_valid[i] = _refresh_entry(i, &entry_floats[i * PF], entry_bounds[i]);
			}
		}
	}
	// A traced mesh's record stays the same as it moves (its triangles are in world space): only its bounds change.
	for (int i = 0; i < n; i++) {
		if (shapes[i].traced >= 0 && entry_valid[i] && entry_bounds[i] != shapes[i].local_bounds) {
			moved.push_back({ i, entry_bounds[i] });
			entry_bounds[i] = shapes[i].local_bounds;
			changed.push_back(i);
		}
	}
	// The movers: where each shape that moved has been the last frames.
	const uint32_t at = ++mover_frame % MOVER_TRAIL;
	for (const Pair<int, AABB> &m : moved) {
		Mover *found = nullptr;
		for (Mover &e : movers) {
			if (e.entry == m.first) {
				found = &e;
				break;
			}
		}
		if (found == nullptr) {
			movers.push_back(Mover());
			found = &movers[movers.size() - 1];
			found->entry = m.first;
			for (AABB &b : found->trail) {
				b = m.second; // where it was before
			}
		}
		found->still = -1;
	}
	for (uint32_t k = 0; k < movers.size();) {
		Mover &e = movers[k];
		if (++e.still > MOVER_KEEP || e.entry >= n || !entry_valid[e.entry]) {
			movers.remove_at_unordered(k);
			continue;
		}
		e.trail[at] = entry_bounds[e.entry];
		k++;
	}
	// A refit keeps the grouping of the last build: as a pile tumbles, its boxes loosen and overlap and every ray walks
	// more of the tree (a collapsing pile doubled the trace). Rebuilt every quarter second of motion.
	if (!changed.is_empty() && ++moves_since_build > 15) {
		rebuild = true;
	}

	if (rebuild) {
		LocalVector<BuildItem> items;
		for (int i = 0; i < n; i++) {
			if (entry_valid[i]) {
				const AABB &b = entry_bounds[i];
				items.push_back({ b, b.get_center(), i, b.position, b.position + b.size });
			}
		}
		ordered_floats.clear();
		tree_nodes.clear();
		leaf_order.clear();
		// With triangle meshes, leaves of one shape (the walk enters a mesh straight from its leaf). The levels fill the
		// walk's stack (WALK_DEPTH), beside a mesh's own 23.
		tree_mesh_walk = mesh_shapes;
		if (!items.is_empty()) {
			build_bvh(items, 0, items.size(), entry_floats.ptr(), tree_nodes, ordered_floats, leaf_order, tree_mesh_walk ? 1 : 4, tree_mesh_walk ? 17 : 15);
		}
		entry_slot.resize(n);
		for (int i = 0; i < n; i++) {
			entry_slot[i] = -1;
		}
		for (uint32_t k = 0; k < leaf_order.size(); k++) {
			entry_slot[leaf_order[k]] = k;
		}
		moves_since_build = 0;
	} else if (!changed.is_empty()) {
		// Refit: the moved records into their leaf slots, then every node's box from its children, bottom up (a
		// node's children come after it).
		for (int i : changed) {
			if (entry_slot[i] >= 0) {
				memcpy(&ordered_floats[entry_slot[i] * PF], &entry_floats[i * PF], PF * sizeof(float));
			}
		}
		auto node_box = [&](int p_node) {
			const float *o = &tree_nodes[p_node * PhysXGIEffect::NODE_FLOATS];
			return AABB(Vector3(o[0], o[1], o[2]), Vector3(o[4] - o[0], o[5] - o[1], o[6] - o[2]));
		};
		for (int node = int(tree_nodes.size() / PhysXGIEffect::NODE_FLOATS) - 1; node >= 0; node--) {
			float *o = &tree_nodes[node * PhysXGIEffect::NODE_FLOATS];
			int a;
			int count;
			memcpy(&a, &o[3], sizeof(int));
			memcpy(&count, &o[7], sizeof(int));
			AABB box;
			if (count > 0) {
				box = entry_bounds[leaf_order[a]];
				for (int k = 1; k < count; k++) {
					box.merge_with(entry_bounds[leaf_order[a + k]]);
				}
			} else {
				box = node_box(node + 1).merge(node_box(a));
			}
			o[0] = box.position.x;
			o[1] = box.position.y;
			o[2] = box.position.z;
			o[4] = box.position.x + box.size.x;
			o[5] = box.position.y + box.size.y;
			o[6] = box.position.z + box.size.z;
		}
	}

	if (rebuild || !changed.is_empty()) {
		published_primitives.resize(ordered_floats.size());
		if (ordered_floats.size()) {
			memcpy(published_primitives.ptrw(), ordered_floats.ptr(), ordered_floats.size() * sizeof(float));
		}
		published_nodes = pack_tree(tree_nodes.ptr(), tree_nodes.size() / PhysXGIEffect::NODE_FLOATS);
		published_count = leaf_order.size();
		primitives_version = ++versions;
	}
	r_snapshot.primitives = published_primitives;
	r_snapshot.primitive_count = published_count;
	r_snapshot.nodes = published_nodes;
	r_snapshot.primitives_version = primitives_version;
	r_snapshot.mesh_walk = tree_mesh_walk;
	moved_poses.clear();
}

void PXTGI3D::_publish() {
	if (!is_visible_in_tree()) {
		PhysXGIEffect::remove_settings(get_instance_id());
		return;
	}
	PhysXGIEffect::Snapshot s;
	s.world = attached_world;
	s.intensity = intensity;
	s.world_distance = world_ray_distance;
	// GI Only: the viewport shows its GI buffer (the light PXTGI gives, on white), the trace itself runs as normal.
	if (Viewport *vp = Engine::get_singleton()->is_editor_hint() ? nullptr : get_viewport()) {
		const bool shows_buffer = debug == DEBUG_GI_ONLY || debug == DEBUG_SHADOW_MASK;
		if (shows_buffer && vp->get_debug_draw() != Viewport::DEBUG_DRAW_GI_BUFFER) {
			vp->set_debug_draw(Viewport::DEBUG_DRAW_GI_BUFFER);
			gi_only_drawn = true;
		} else if (!shows_buffer && gi_only_drawn) {
			vp->set_debug_draw(Viewport::DEBUG_DRAW_DISABLED);
			gi_only_drawn = false;
		}
	}
	s.debug = debug == DEBUG_GI_ONLY ? 0 : debug;
	s.debug_view = debug_view;
	s.measure_passes = measure_passes;
	s.hardware_rays = hardware_rays;
	s.history_serial = history_serial;
	s.cache_reset = cache_reset;
	s.multi_bounce = multi_bounce;
	s.rays_per_texel = rays_per_texel;
	s.reference = path_traced_reference;
	s.emissive_lights = emissive_lights;
	s.update_fraction = update_fraction;
	s.trace_resolution = trace_resolution;
	s.filter_width = filter_width;
	s.cache_history = cache_history;
	s.reflection_mode = reflection_mode;
	s.reflection_screen_distance = reflection_screen_distance;
	s.reflection_cutoff = reflection_cutoff;
	s.fog_traced = fog_traced;
	s.fog_scale = fog_resolution;
	s.fog_steps = fog_steps;
	s.fog_sun_map = fog_sun_map;

	const Camera3D *camera = get_viewport() ? get_viewport()->get_camera_3d() : nullptr;
	// Where the lights and emissives are chosen around (and lights faded from, as Godot fades them with distance), and
	// the traced meshes' detail from: the camera drawing the scene; in the editor, the 3D view last looked through, not
	// a camera in the edited scene.
	Vector3 eye = camera ? camera->get_global_position() : get_global_position();
	Vector3 eye_forward = camera ? -camera->get_global_basis().get_column(2).normalized() : Vector3(0, 0, -1);
#ifdef TOOLS_ENABLED
	if (Engine::get_singleton()->is_editor_hint() && Node3DEditor::get_singleton() != nullptr) {
		Node3DEditorViewport *view = Node3DEditor::get_singleton()->get_last_used_viewport();
		if (view != nullptr && view->get_camera_3d() != nullptr) {
			eye = view->get_camera_3d()->get_global_position();
			eye_forward = -view->get_camera_3d()->get_global_basis().get_column(2).normalized();
		}
	}
#endif
	_update_primitives(s, eye);
	{
		// The emissives sampled directly (up to MAX_EMISSIVES), and how often each is picked: by the light each could give
		// what the camera sees -- its glow times its largest face over the squared distance to the view (the first
		// meters straight ahead of the camera) -- so a big bright panel a room away beats a dim strip at the camera's
		// feet. Those chosen last frame get a head start, so the set changes gradually as the camera moves.
		const Vector3 view_end = eye + eye_forward * 3.0f;
		LocalVector<Pair<float, int>> scored;
		for (int i : emissive_entries) {
			Transform3D frame;
			AABB local;
			if (shapes[i].emission.get_luminance() <= 0.0f || !_emissive_frame(i, frame, local)) {
				continue;
			}
			const Vector3 center = frame.xform(local.get_center());
			const float sx = (frame.basis.get_column(0) * local.size.x).length();
			const float sy = (frame.basis.get_column(1) * local.size.y).length();
			const float sz = (frame.basis.get_column(2) * local.size.z).length();
			const float face = MAX(MAX(sx * sy, sy * sz), sx * sz);
			const Vector3 nearest = Geometry3D::get_closest_point_to_segment(center, eye, view_end);
			float score = shapes[i].emission.get_luminance() * face / MAX(center.distance_squared_to(nearest), 1.0f);
			if (chosen_emissives.has(i)) {
				score *= 2.0f;
			}
			if (lit_emissives.has(i)) {
				score *= 2.0f; // the brightest are lit as lights: they don't swap with one about as bright
			}
			if (score > 0.0f) {
				scored.push_back(Pair<float, int>(-score, i));
			}
		}
		scored.sort_custom<PairSort<float, int>>();
		const int count = MIN((int)scored.size(), PhysXGIEffect::Snapshot::MAX_EMISSIVES);
		float total = 0.0f;
		for (int k = 0; k < count; k++) {
			total += -scored[k].first;
		}
		chosen_emissives.clear();
		lit_emissives.clear();
		s.emissive_count = 0;
		for (int k = 0; k < count; k++) {
			const int e = scored[k].second;
			Transform3D frame;
			AABB local;
			_emissive_frame(e, frame, local);
			s.emissive_count++;
			const Vector3 half = local.size * 0.5f;
			s.emissive_center[k] = frame.xform(local.get_center());
			for (int a = 0; a < 3; a++) {
				Vector3 axis;
				axis[a] = half[a];
				s.emissive_axis[k][a] = frame.basis.xform(axis);
			}
			s.emissive_color[k] = shapes[e].emission;
			s.emissive_facing[k] = _emissive_facing(e);
			// Three quarters by the light it gives, a quarter evenly: none goes unpicked for long.
			s.emissive_pick[k] = 0.75f * (-scored[k].first) / MAX(total, 1e-12f) + 0.25f / count;
			s.emissive_slot[k] = e < (int)entry_slot.size() ? entry_slot[e] : -1;
			s.emissive_id[k] = e;
			chosen_emissives.insert(e);
			if (k < emissive_lights) {
				lit_emissives.insert(e);
			}
		}
	}
	s.geometry = geometry;
	s.geometry_version = geometry_version;
	s.mesh_ranges = mesh_ranges;
	s.dynamic_mesh_ranges = dynamic_mesh_ranges;
	s.mesh_textures = mesh_textures;
	s.dynamic_geometry = dynamic_geometry;
	s.dynamic_version = dynamic_version;
	// The traced meshes' bounds, grown so a screen pixel on their skin counts as inside.
	s.traced_count = 0;
	for (uint32_t i = 0; i < shapes.size() && s.traced_count < PhysXGIEffect::Snapshot::MAX_TRACED; i++) {
		if (shapes[i].traced >= 0 && i < entry_valid.size() && entry_valid[i]) {
			const AABB box = shapes[i].local_bounds.grow(0.05f);
			s.traced_lo[s.traced_count] = box.position;
			s.traced_hi[s.traced_count] = box.get_end();
			s.traced_count++;
		}
	}

	// The movers' boxes: where each has been, grown by its size (the cells within that reach see its light change
	// most), merged pairwise (the pair whose box grows least) down to as many as the shaders take.
	LocalVector<AABB> boxes;
	LocalVector<real_t> steps;
	const uint32_t newest = mover_frame % MOVER_TRAIL;
	for (const Mover &e : movers) {
		AABB box = e.trail[0];
		real_t step = 0.0f;
		for (uint32_t k = 0; k < MOVER_TRAIL; k++) {
			box.merge_with(e.trail[k]);
			if (k != newest) { // the newest's next is the oldest
				const AABB &next = e.trail[(k + 1) % MOVER_TRAIL];
				step = MAX(step, MAX((next.position - e.trail[k].position).length(), (next.get_end() - e.trail[k].get_end()).length()));
			}
		}
		boxes.push_back(box.grow(MIN(entry_bounds[e.entry].get_longest_axis_size(), 2.0f)));
		steps.push_back(step);
	}
	while (boxes.size() > uint32_t(PhysXGIEffect::Snapshot::MAX_MOVERS)) {
		uint32_t best_a = 0;
		uint32_t best_b = 1;
		real_t best = Math::INF;
		for (uint32_t a = 0; a < boxes.size(); a++) {
			for (uint32_t b = a + 1; b < boxes.size(); b++) {
				const real_t growth = boxes[a].merge(boxes[b]).get_volume() - boxes[a].get_volume() - boxes[b].get_volume();
				if (growth < best) {
					best = growth;
					best_a = a;
					best_b = b;
				}
			}
		}
		boxes[best_a].merge_with(boxes[best_b]);
		boxes.remove_at_unordered(best_b);
		steps[best_a] = MAX(steps[best_a], steps[best_b]);
		steps.remove_at_unordered(best_b);
	}
	s.mover_count = boxes.size();
	for (uint32_t i = 0; i < boxes.size(); i++) {
		s.mover_lo[i] = boxes[i].position;
		s.mover_hi[i] = boxes[i].get_end();
		s.mover_step[i] = steps[i];
	}

	// The sun: the brightest directional light Godot draws on surfaces (a hidden one, or a sky-only moon, isn't).
	s.sun_light = RID();
	s.sun_color = Color(0, 0, 0);
	s.sun_size = 0.0f;
	s.sun_fog = 0.0f;
	for (const ObjectID &id : suns) {
		DirectionalLight3D *light = ObjectDB::get_instance<DirectionalLight3D>(id);
		if (light_presence(light, eye) <= 0.0f || light->get_sky_mode() == DirectionalLight3D::SKY_MODE_SKY_ONLY) {
			continue;
		}
		const Color color = light_strength(light);
		if (s.sun_light.is_null() || color.get_luminance() > s.sun_color.get_luminance()) {
			s.sun_light = light->get_light_rid();
			s.sun_direction = light->get_global_transform().basis.get_column(2).normalized();
			s.sun_color = color;
			// Godot shades a sun with its size only when its shadows are blurred (soft).
			const float size = light->get_param(Light3D::PARAM_SIZE);
			const bool soft = size > 0.0f && light->has_shadow() && light->get_param(Light3D::PARAM_SHADOW_BLUR) > 0.0f;
			s.sun_size = soft ? Math::sin(Math::deg_to_rad(MIN(size, 180.0f)) * 0.5f) : 0.0f;
			s.sun_fog = light->get_param(Light3D::PARAM_VOLUMETRIC_FOG_ENERGY);
		}
	}
	s.omni_count = 0;
	for (const Pair<Light3D *, float> &l : nearest_lights(omnis, eye, PhysXGIEffect::Snapshot::MAX_OMNIS)) {
		const OmniLight3D *omni = static_cast<OmniLight3D *>(l.first);
		const int i = s.omni_count++;
		s.omni_position[i] = omni->get_global_position();
		s.omni_inv_range[i] = 1.0f / MAX(omni->get_param(Light3D::PARAM_RANGE), 0.001f);
		s.omni_color[i] = light_strength(omni) * l.second;
		s.omni_attenuation[i] = omni->get_param(Light3D::PARAM_ATTENUATION);
		s.omni_size[i] = MAX(omni->get_param(Light3D::PARAM_SIZE), 0.0f);
		s.omni_fog[i] = omni->get_param(Light3D::PARAM_VOLUMETRIC_FOG_ENERGY);
	}
	s.spot_count = 0;
	for (const Pair<Light3D *, float> &l : nearest_lights(spots, eye, PhysXGIEffect::Snapshot::MAX_SPOTS)) {
		const SpotLight3D *spot = static_cast<SpotLight3D *>(l.first);
		const int i = s.spot_count++;
		const Transform3D xf = spot->get_global_transform();
		s.spot_position[i] = xf.origin;
		s.spot_inv_range[i] = 1.0f / MAX(spot->get_param(Light3D::PARAM_RANGE), 0.001f);
		s.spot_direction[i] = -xf.basis.get_column(2).normalized();
		s.spot_cos_angle[i] = Math::cos(Math::deg_to_rad(spot->get_param(Light3D::PARAM_SPOT_ANGLE)));
		s.spot_color[i] = light_strength(spot) * l.second;
		s.spot_attenuation[i] = spot->get_param(Light3D::PARAM_ATTENUATION);
		s.spot_cone_attenuation[i] = 1.0f / MAX(spot->get_param(Light3D::PARAM_SPOT_ATTENUATION), 0.001f);
		s.spot_size[i] = MAX(spot->get_param(Light3D::PARAM_SIZE), 0.0f);
		s.spot_fog[i] = spot->get_param(Light3D::PARAM_VOLUMETRIC_FOG_ENERGY);
	}
	// Reflection probes: inside their box Godot's scene shader replaces the GI buffers' ambient (ambient mode other
	// than Disabled) and reflections (intensity above 0) with the probe's, so those pixels needn't be traced. Only
	// where the override is whole -- inside the blend distance, less a margin for the filters' neighbors -- and only
	// for probes reaching every layer (the trace can't tell a pixel's layers).
	s.probe_count = 0;
	for (const ObjectID &id : probes) {
		ReflectionProbe *probe = ObjectDB::get_instance<ReflectionProbe>(id);
		if (probe == nullptr || !probe->is_inside_tree() || !probe->is_visible_in_tree() || (probe->get_reflection_mask() & 0xFFFFF) != 0xFFFFF) {
			continue;
		}
		const int overrides = (probe->get_ambient_mode() != ReflectionProbe::AMBIENT_DISABLED ? 1 : 0) | (probe->get_intensity() > 0.0f ? 2 : 0);
		const Vector3 core = probe->get_size() * 0.5f - Vector3(1, 1, 1) * (probe->get_blend_distance() + 0.25f);
		if (overrides == 0 || core.x <= 0.0f || core.y <= 0.0f || core.z <= 0.0f || s.probe_count == PhysXGIEffect::Snapshot::MAX_PROBES) {
			continue;
		}
		Transform3D xf = probe->get_global_transform();
		xf.basis.orthonormalize();
		const int i = s.probe_count++;
		s.probe_to_local[i] = xf.affine_inverse();
		s.probe_core[i] = core;
		s.probe_overrides[i] = overrides;
	}
	// The light sources themselves (which and how bright): when they change (a lamp switched, an emitter gone or dimmed)
	// the GI starts over, so the old light doesn't linger. Every light and emissive of the scene, not the ones chosen for
	// the camera: walking about changes which are chosen, not the light.
	uint32_t sources = hash_murmur3_one_32(omnis.size() | (spots.size() << 10) | (emissive_entries.size() << 20));
	sources = hash_murmur3_one_float(s.sun_color.r + s.sun_color.g * 3.1f + s.sun_color.b * 7.3f, sources);
	for (const LocalVector<ObjectID> *list : { &omnis, &spots }) {
		for (const ObjectID &id : *list) {
			const Light3D *light = ObjectDB::get_instance<Light3D>(id);
			const Color c = light != nullptr && light->is_inside_tree() && light->is_visible_in_tree() ? light_strength(light) : Color(0, 0, 0);
			sources = hash_murmur3_one_float(c.r + c.g * 3.1f + c.b * 7.3f, sources);
		}
	}
	for (int i : emissive_entries) {
		// A hidden one gives off nothing.
		const Color c = i < (int)entry_valid.size() && entry_valid[i] ? shapes[i].emission : Color(0, 0, 0);
		sources = hash_murmur3_one_float(c.r + c.g * 3.1f + c.b * 7.3f, sources);
	}
	if (sources != last_sources_hash) {
		last_sources_hash = sources;
		light_change_age = 0;
	} else if (light_change_age < (1 << 20)) {
		light_change_age++;
	}
	s.light_change_age = light_change_age;
	PhysXGIEffect::set_settings(get_instance_id(), s);
	_update_traced_shadows();
	// Anything that changes the light (shapes moved, lights, settings) means converging again.
	uint32_t h = hash_murmur3_one_64(s.primitives_version);
	h = hash_murmur3_one_float(s.intensity, h);
	h = hash_murmur3_one_float(s.reflection_screen_distance, h);
	h = hash_murmur3_one_float(s.world_distance, h);
	h = hash_murmur3_one_float(s.filter_width, h);
	h = hash_murmur3_one_32(s.cache_history, h);
	h = hash_murmur3_one_32(s.debug | (s.reflection_mode << 4) | (s.multi_bounce ? 256 : 0) | (s.rays_per_texel << 10), h);
	h = hash_murmur3_one_32((s.reference ? 1 : 0) | ((uint32_t)s.emissive_lights << 1), h);
	h = hash_murmur3_one_32(s.update_fraction, h);
	h = hash_murmur3_one_32(s.trace_resolution, h);
	h = hash_murmur3_one_float(s.sun_direction.x + s.sun_direction.y * 3.1f + s.sun_direction.z * 7.3f + s.sun_color.get_luminance(), h);
	for (int i = 0; i < s.spot_count; i++) {
		h = hash_murmur3_one_float(s.spot_position[i].x + s.spot_direction[i].y * 3.1f + s.spot_direction[i].z * 7.3f + s.spot_color[i].get_luminance(), h);
	}
	for (int i = 0; i < s.omni_count; i++) {
		h = hash_murmur3_one_float(s.omni_position[i].x + s.omni_position[i].y * 3.1f + s.omni_position[i].z * 7.3f + s.omni_color[i].get_luminance() + s.omni_size[i] * 11.7f, h);
	}
	if (h != last_hash) {
		last_hash = h;
		PhysXGIEffect::unsettle();
	}
}

// On the render thread, which draws with the lights' flags.
void PXTGI3D::_set_traced_shadow(RID p_light, bool p_traced) {
	RendererRD::LightStorage *storage = RendererRD::LightStorage::get_singleton();
	if (storage != nullptr && storage->owns_light(p_light)) {
		storage->light_set_traced_shadow(p_light, p_traced);
	}
}

// Shadows traced instead of mapped: every light of the world with shadows on (and not an area light), while the node is
// active; the rest put back.
void PXTGI3D::_update_traced_shadows() {
	HashSet<RID> wanted;
	if (active && traced_shadows) {
		for (const LocalVector<ObjectID> *list : { &suns, &omnis, &spots }) {
			for (const ObjectID &id : *list) {
				const Light3D *light = ObjectDB::get_instance<Light3D>(id);
				if (light != nullptr && light->is_inside_tree() && light->has_shadow()) {
					wanted.insert(light->get_light_rid());
				}
			}
		}
	}
	for (const RID &light : traced_shadow_lights) {
		if (!wanted.has(light)) {
			RenderingServer::get_singleton()->call_on_render_thread(callable_mp_static(&PXTGI3D::_set_traced_shadow).bind(light, false));
		}
	}
	for (const RID &light : wanted) {
		if (!traced_shadow_lights.has(light)) {
			RenderingServer::get_singleton()->call_on_render_thread(callable_mp_static(&PXTGI3D::_set_traced_shadow).bind(light, true));
		}
	}
	traced_shadow_lights = wanted;
}

void PXTGI3D::_notification(int p_what) {
	if (RenderingServer::get_singleton()->get_current_rendering_method() != "forward_plus") {
		return;
	}
	switch (p_what) {
		case NOTIFICATION_ENTER_WORLD: {
			if (is_visible_in_tree()) {
				_activate();
			}
		} break;
		case NOTIFICATION_EXIT_WORLD: {
			_deactivate();
		} break;
		case NOTIFICATION_VISIBILITY_CHANGED: {
			// Hidden, the node steps aside entirely, as if it had left the world: Godot's own GI is back.
			if (is_visible_in_tree() && is_inside_world()) {
				_activate();
			} else {
				_deactivate();
			}
		} break;
		case NOTIFICATION_INTERNAL_PHYSICS_PROCESS: {
			// The physics thread is parked here: a backend that reports moved bodies would fill moved_poses now.
		} break;
		case NOTIFICATION_INTERNAL_PROCESS: {
			if (!attached_world.is_valid()) {
				return;
			}
			_publish();
			PhysXGIEffect::install(get_world_3d().ptr(), get_viewport() ? get_viewport()->get_camera_3d() : nullptr);
			if (debug_view != 0) {
				_draw_debug();
			}
#ifdef TOOLS_ENABLED
			// The editor draws only when something changes: keep it drawing until the GI has converged (and while a debug
			// view is on, which follows every frame).
			if (Engine::get_singleton()->is_editor_hint() && (PhysXGIEffect::settling() || debug_view != 0)) {
				Main::force_redraw();
			}
#endif
		} break;
	}
}

PackedStringArray PXTGI3D::get_configuration_warnings() const {
	PackedStringArray warnings = Node3D::get_configuration_warnings();
	if (RenderingServer::get_singleton()->get_current_rendering_method() != "forward_plus") {
		warnings.push_back(RTR("PXTGI3D only works with the Forward+ renderer: with Mobile or Compatibility it does nothing."));
	}
	// Reflection probes set so that Godot's shading takes over from PXTGI inside their box (found only here, when the
	// warnings are asked for).
	if (is_inside_tree()) {
		PackedStringArray ambient;
		PackedStringArray drawn_by_godot;
		PackedStringArray unshadowed;
		const TypedArray<Node> found = _scan_root()->find_children("*", "ReflectionProbe", true, false);
		for (const Variant &v : found) {
			const ReflectionProbe *probe = Object::cast_to<ReflectionProbe>(v);
			if (probe == nullptr || !probe->is_visible_in_tree()) {
				continue;
			}
			if (probe->get_ambient_mode() != ReflectionProbe::AMBIENT_DISABLED) {
				ambient.push_back(probe->get_name());
			}
			if (reflection_mode == 3) {
				if (probe->get_intensity() > 0.0f) {
					drawn_by_godot.push_back(probe->get_name());
				} else if (!probe->are_shadows_enabled()) {
					unshadowed.push_back(probe->get_name());
				}
			}
		}
		auto names = [](const PackedStringArray &p_names) {
			String list;
			for (int i = 0; i < MIN(p_names.size(), 3); i++) {
				list += (i > 0 ? ", \"" : "\"") + p_names[i] + "\"";
			}
			return p_names.size() > 3 ? vformat(RTR("%s and %d more"), list, p_names.size() - 3) : list;
		};
		if (!ambient.is_empty()) {
			warnings.push_back(vformat(RTR("ReflectionProbe %s: its ambient mode isn't Disabled, so inside its box Godot replaces PXTGI's bounce light with the probe's ambient light."), names(ambient)));
		}
		if (!drawn_by_godot.is_empty()) {
			warnings.push_back(vformat(RTR("Reflection mode is Traced + Probes, but ReflectionProbe %s has an intensity above 0: inside its box Godot draws the probe's reflection instead of PXTGI's. Set its intensity to 0 to let PXTGI use it."), names(drawn_by_godot)));
		}
		if (!unshadowed.is_empty()) {
			warnings.push_back(vformat(RTR("Reflection mode is Traced + Probes, but ReflectionProbe %s has shadows off: its capture has no shadows, so what lies in shadow is reflected as if lit. Turn on its Enable Shadows."), names(unshadowed)));
		}
		// SDFGI on in an environment it draws with: ignored while PXTGI is on.
		PackedStringArray sdfgi;
		for (const Variant &v : _scan_root()->find_children("*", "WorldEnvironment", true, false)) {
			const WorldEnvironment *we = Object::cast_to<WorldEnvironment>(v);
			if (we != nullptr && we->get_environment().is_valid() && we->get_environment()->is_sdfgi_enabled()) {
				sdfgi.push_back(we->get_name());
			}
		}
		for (const Variant &v : _scan_root()->find_children("*", "Camera3D", true, false)) {
			const Camera3D *camera = Object::cast_to<Camera3D>(v);
			if (camera != nullptr && camera->get_environment().is_valid() && camera->get_environment()->is_sdfgi_enabled()) {
				sdfgi.push_back(camera->get_name());
			}
		}
		if (!sdfgi.is_empty()) {
			warnings.push_back(vformat(RTR("SDFGI is on in the environment of %s: PXTGI replaces it, so it's ignored while PXTGI is on. Turn it off."), names(sdfgi)));
		}
	}
	return warnings;
}

// The nearest of 1, 2, 4 and 8 pixels a fog texel at or under p_value.
void PXTGI3D::set_fog_resolution(int p_value) {
	fog_resolution = p_value >= 8 ? 8 : (p_value >= 4 ? 4 : (p_value >= 2 ? 2 : 1));
}

void PXTGI3D::set_update_fraction(int p_value) {
	// The fractions there are tiles for.
	static const int fractions[] = { 1, 2, 3, 4, 6, 8, 9, 16 };
	update_fraction = 1;
	for (int f : fractions) {
		if (f <= p_value) {
			update_fraction = f;
		}
	}
}

void PXTGI3D::_bind_methods() {
	ClassDB::bind_method(D_METHOD("set_intensity", "intensity"), &PXTGI3D::set_intensity);
	ClassDB::bind_method(D_METHOD("get_intensity"), &PXTGI3D::get_intensity);
	ClassDB::bind_method(D_METHOD("set_world_ray_distance", "distance"), &PXTGI3D::set_world_ray_distance);
	ClassDB::bind_method(D_METHOD("get_world_ray_distance"), &PXTGI3D::get_world_ray_distance);
	ClassDB::bind_method(D_METHOD("set_update_fraction", "frames"), &PXTGI3D::set_update_fraction);
	ClassDB::bind_method(D_METHOD("get_update_fraction"), &PXTGI3D::get_update_fraction);
	ClassDB::bind_method(D_METHOD("set_trace_resolution", "resolution"), &PXTGI3D::set_trace_resolution);
	ClassDB::bind_method(D_METHOD("get_trace_resolution"), &PXTGI3D::get_trace_resolution);
	ClassDB::bind_method(D_METHOD("set_rays_per_texel", "rays"), &PXTGI3D::set_rays_per_texel);
	ClassDB::bind_method(D_METHOD("get_rays_per_texel"), &PXTGI3D::get_rays_per_texel);
	ClassDB::bind_method(D_METHOD("set_emissive_lights", "count"), &PXTGI3D::set_emissive_lights);
	ClassDB::bind_method(D_METHOD("get_emissive_lights"), &PXTGI3D::get_emissive_lights);
	ClassDB::bind_method(D_METHOD("set_filter_width", "width"), &PXTGI3D::set_filter_width);
	ClassDB::bind_method(D_METHOD("get_filter_width"), &PXTGI3D::get_filter_width);
	ClassDB::bind_method(D_METHOD("set_cache_history", "frames"), &PXTGI3D::set_cache_history);
	ClassDB::bind_method(D_METHOD("get_cache_history"), &PXTGI3D::get_cache_history);
	ClassDB::bind_method(D_METHOD("set_multi_bounce", "enabled"), &PXTGI3D::set_multi_bounce);
	ClassDB::bind_method(D_METHOD("get_multi_bounce"), &PXTGI3D::get_multi_bounce);
	ClassDB::bind_method(D_METHOD("set_path_traced_reference", "enabled"), &PXTGI3D::set_path_traced_reference);
	ClassDB::bind_method(D_METHOD("get_path_traced_reference"), &PXTGI3D::get_path_traced_reference);
	ClassDB::bind_method(D_METHOD("set_traced_shadows", "enabled"), &PXTGI3D::set_traced_shadows);
	ClassDB::bind_method(D_METHOD("get_traced_shadows"), &PXTGI3D::get_traced_shadows);
	ClassDB::bind_method(D_METHOD("set_reflection_mode", "mode"), &PXTGI3D::set_reflection_mode);
	ClassDB::bind_method(D_METHOD("get_reflection_mode"), &PXTGI3D::get_reflection_mode);
	ClassDB::bind_method(D_METHOD("set_reflection_roughness_cutoff", "roughness"), &PXTGI3D::set_reflection_roughness_cutoff);
	ClassDB::bind_method(D_METHOD("get_reflection_roughness_cutoff"), &PXTGI3D::get_reflection_roughness_cutoff);
	ClassDB::bind_method(D_METHOD("set_reflection_screen_distance", "distance"), &PXTGI3D::set_reflection_screen_distance);
	ClassDB::bind_method(D_METHOD("get_reflection_screen_distance"), &PXTGI3D::get_reflection_screen_distance);
	ClassDB::bind_method(D_METHOD("set_fog_resolution", "pixels"), &PXTGI3D::set_fog_resolution);
	ClassDB::bind_method(D_METHOD("get_fog_resolution"), &PXTGI3D::get_fog_resolution);
	ClassDB::bind_method(D_METHOD("set_fog_traced", "enabled"), &PXTGI3D::set_fog_traced);
	ClassDB::bind_method(D_METHOD("get_fog_traced"), &PXTGI3D::get_fog_traced);
	ClassDB::bind_method(D_METHOD("set_fog_steps", "steps"), &PXTGI3D::set_fog_steps);
	ClassDB::bind_method(D_METHOD("get_fog_steps"), &PXTGI3D::get_fog_steps);
	ClassDB::bind_method(D_METHOD("set_traced_mesh_triangles", "triangles"), &PXTGI3D::set_traced_mesh_triangles);
	ClassDB::bind_method(D_METHOD("get_traced_mesh_triangles"), &PXTGI3D::get_traced_mesh_triangles);
	ClassDB::bind_method(D_METHOD("set_traced_mesh_full_distance", "distance"), &PXTGI3D::set_traced_mesh_full_distance);
	ClassDB::bind_method(D_METHOD("get_traced_mesh_full_distance"), &PXTGI3D::get_traced_mesh_full_distance);
	ClassDB::bind_method(D_METHOD("set_fog_sun_map", "enabled"), &PXTGI3D::set_fog_sun_map);
	ClassDB::bind_method(D_METHOD("is_fog_sun_map_enabled"), &PXTGI3D::is_fog_sun_map_enabled);
	ClassDB::bind_method(D_METHOD("set_debug", "mode"), &PXTGI3D::set_debug);
	ClassDB::bind_method(D_METHOD("get_debug"), &PXTGI3D::get_debug);
	ClassDB::bind_method(D_METHOD("set_debug_view", "view"), &PXTGI3D::set_debug_view);
	ClassDB::bind_method(D_METHOD("get_debug_view"), &PXTGI3D::get_debug_view);
	ClassDB::bind_method(D_METHOD("set_hardware_rays", "mode"), &PXTGI3D::set_hardware_rays);
	ClassDB::bind_method(D_METHOD("get_hardware_rays"), &PXTGI3D::get_hardware_rays);
	ClassDB::bind_method(D_METHOD("set_measure_passes", "enabled"), &PXTGI3D::set_measure_passes);
	ClassDB::bind_method(D_METHOD("get_measure_passes"), &PXTGI3D::get_measure_passes);
	ClassDB::bind_method(D_METHOD("reset_history", "cache"), &PXTGI3D::reset_history, DEFVAL(false));
	ClassDB::bind_method(D_METHOD("get_debug_stats"), &PXTGI3D::get_debug_stats);
	ADD_GROUP("GI", "");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "intensity", PROPERTY_HINT_RANGE, "0,4,0.01,or_greater"), "set_intensity", "get_intensity");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "world_ray_distance", PROPERTY_HINT_RANGE, "1,100,0.5,or_greater,suffix:m"), "set_world_ray_distance", "get_world_ray_distance");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "update_fraction", PROPERTY_HINT_ENUM, "All:1,1/2:2,1/3:3,1/4:4,1/6:6,1/8:8,1/9:9,1/16:16"), "set_update_fraction", "get_update_fraction");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "trace_resolution", PROPERTY_HINT_ENUM, "Full,Half,Quarter"), "set_trace_resolution", "get_trace_resolution");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "rays_per_texel", PROPERTY_HINT_RANGE, "1,128,1"), "set_rays_per_texel", "get_rays_per_texel");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "emissive_lights", PROPERTY_HINT_RANGE, "0,4,1"), "set_emissive_lights", "get_emissive_lights");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "filter_width", PROPERTY_HINT_RANGE, "0,8,0.05"), "set_filter_width", "get_filter_width");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "multi_bounce"), "set_multi_bounce", "get_multi_bounce");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "cache_history", PROPERTY_HINT_RANGE, "1,256,1"), "set_cache_history", "get_cache_history");
	ADD_GROUP("Shadows", "");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "traced_shadows"), "set_traced_shadows", "get_traced_shadows");
	ADD_GROUP("Traced Meshes", "traced_mesh_");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "traced_mesh_triangles", PROPERTY_HINT_RANGE, "100,100000,100,or_greater"), "set_traced_mesh_triangles", "get_traced_mesh_triangles");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "traced_mesh_full_distance", PROPERTY_HINT_RANGE, "0.5,100,0.5,or_greater,suffix:m"), "set_traced_mesh_full_distance", "get_traced_mesh_full_distance");
	ADD_GROUP("Reflections", "reflection_");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "reflection_mode", PROPERTY_HINT_ENUM, "Godot,Screen Space,Traced,Traced + Probes"), "set_reflection_mode", "get_reflection_mode");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "reflection_roughness_cutoff", PROPERTY_HINT_RANGE, "0,1,0.01"), "set_reflection_roughness_cutoff", "get_reflection_roughness_cutoff");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "reflection_screen_distance", PROPERTY_HINT_RANGE, "0.5,60,0.5,or_greater,suffix:m"), "set_reflection_screen_distance", "get_reflection_screen_distance");
	ADD_GROUP("Fog", "fog_");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "fog_traced"), "set_fog_traced", "get_fog_traced");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "fog_resolution", PROPERTY_HINT_ENUM, "Full:1,Half:2,Quarter:4,Eighth:8"), "set_fog_resolution", "get_fog_resolution");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "fog_steps", PROPERTY_HINT_RANGE, "2,16,1"), "set_fog_steps", "get_fog_steps");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "fog_sun_map"), "set_fog_sun_map", "is_fog_sun_map_enabled");
	ADD_GROUP("Debug", "");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "path_traced_reference"), "set_path_traced_reference", "get_path_traced_reference");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "debug", PROPERTY_HINT_ENUM, "Off:0,Last Frame:1,Round Trip:2,World Position:5,GI Only:6,Shadow Mask:7"), "set_debug", "get_debug");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "debug_view", PROPERTY_HINT_ENUM, "Off:0,Cache:2,Stats:3"), "set_debug_view", "get_debug_view");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "hardware_rays", PROPERTY_HINT_ENUM, "Off,GI,All"), "set_hardware_rays", "get_hardware_rays");
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "measure_passes"), "set_measure_passes", "get_measure_passes");
}

Dictionary PXTGI3D::get_debug_stats() const {
	uint32_t c[PhysXGIEffect::STAT_COUNT];
	const uint64_t serial = PhysXGIEffect::get_debug_stats(c);
	Dictionary d;
	d["frame"] = (int64_t)serial;
	d["pixels"] = c[0];
	d["resolved_hit_fraction"] = c[0] > 0 ? c[1] / (1000.0 * c[0]) : 0.0;
	d["resolved_pixels_missing"] = c[2];
	return d;
}

void PXTGI3D::reset_history(bool p_cache) {
	history_serial++;
	cache_reset = p_cache;
}

void PXTGI3D::set_debug_view(int p_value) {
	debug_view = p_value == 2 || p_value == 3 ? p_value : 0;
	if (debug_view == 0) {
		_clear_debug();
	}
}

void PXTGI3D::_clear_debug() {
	if (debug_mesh != nullptr) {
		debug_mesh->queue_free();
		debug_mesh = nullptr;
	}
	debug_lines.unref();
	if (debug_canvas_item.is_valid()) {
		RenderingServer::get_singleton()->free_rid(debug_canvas_item);
		debug_canvas_item = RID();
	}
}

// The cache view, drawn over everything (walls too): each cell in use within 40 m, a small square facing its normal, in
// the light leaving it; cells no ray has used for a second are drawn dim. In a running game it's drawn on the viewport's
// canvas (exposure and glow would wash 3D lines out in a dark place); in the editor, as lines in the scene.
void PXTGI3D::_draw_debug() {
	struct Quad {
		Vector3 q[4];
		Color color;
	};
	LocalVector<Quad> quads;
	if (debug_view == 3) {
		// The stats view draws nothing (get_debug_stats() reads it).
		if (debug_lines.is_valid()) {
			debug_lines->clear_surfaces();
		}
		if (debug_canvas_item.is_valid()) {
			RenderingServer::get_singleton()->canvas_item_clear(debug_canvas_item);
		}
		return;
	}
	if (debug_view == 2) {
		LocalVector<PhysXGIEffect::DebugCell> cells;
		PhysXGIEffect::get_debug_cells(cells);
		// Scaled so the brightest cells (the 95th percentile) are white: what matters is where light is, relative to the rest.
		LocalVector<float> lums;
		for (const PhysXGIEffect::DebugCell &cell : cells) {
			lums.push_back(cell.light.get_luminance());
		}
		lums.sort();
		const float bright = lums.is_empty() ? 1.0f : MAX(lums[uint32_t(lums.size() * 0.95f)], 1e-6f);
		for (const PhysXGIEffect::DebugCell &cell : cells) {
			const Vector3 n = cell.normal.normalized();
			const Vector3 t = n.cross(Math::abs(n.y) < 0.99f ? Vector3(0, 1, 0) : Vector3(1, 0, 0)).normalized() * 0.02f;
			const Vector3 b = n.cross(t);
			const Vector3 c = cell.position + n * 0.01f;
			Color color = (cell.light / bright).clamp();
			if (cell.idle > 60) {
				color = color * 0.3f;
			}
			color.a = 1.0f;
			quads.push_back({ { c - t - b, c + t - b, c + t + b, c - t + b }, color });
		}
	}

	RenderingServer *rs = RenderingServer::get_singleton();
	Camera3D *camera = get_viewport() ? get_viewport()->get_camera_3d() : nullptr;
	if (!Engine::get_singleton()->is_editor_hint() && camera != nullptr) {
		if (!debug_canvas_item.is_valid()) {
			debug_canvas_item = rs->canvas_item_create();
			rs->canvas_item_set_parent(debug_canvas_item, get_viewport()->find_world_2d()->get_canvas());
			rs->canvas_item_set_z_index(debug_canvas_item, RSE::CANVAS_ITEM_Z_MAX);
		}
		rs->canvas_item_clear(debug_canvas_item);
		// Cells as 4 pixel dots at their centers (squares their real size cover the view).
		for (const Quad &quad : quads) {
			const Vector3 center = (quad.q[0] + quad.q[2]) * 0.5f;
			if (!camera->is_position_behind(center)) {
				rs->canvas_item_add_rect(debug_canvas_item, Rect2(camera->unproject_position(center) - Vector2(2, 2), Vector2(4, 4)), quad.color);
			}
		}
		return;
	}
	if (debug_mesh == nullptr) {
		debug_lines.instantiate();
		debug_mesh = memnew(MeshInstance3D);
		debug_mesh->set_mesh(debug_lines);
		debug_mesh->set_as_top_level(true);
		debug_mesh->set_cast_shadows_setting(GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
		Ref<StandardMaterial3D> material;
		material.instantiate();
		material->set_shading_mode(BaseMaterial3D::SHADING_MODE_UNSHADED);
		material->set_flag(BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR, true);
		material->set_flag(BaseMaterial3D::FLAG_DISABLE_DEPTH_TEST, true);
		material->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
		debug_mesh->set_material_override(material);
		add_child(debug_mesh, false, INTERNAL_MODE_BACK);
		debug_mesh->set_global_transform(Transform3D());
	}
	debug_lines->clear_surfaces();
	if (!quads.is_empty()) {
		debug_lines->surface_begin(Mesh::PRIMITIVE_TRIANGLES);
		for (const Quad &quad : quads) {
			debug_lines->surface_set_color(quad.color);
			for (int i : { 0, 1, 2, 0, 2, 3 }) {
				debug_lines->surface_add_vertex(quad.q[i]);
			}
		}
		debug_lines->surface_end();
	}
}
