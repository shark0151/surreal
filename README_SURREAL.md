# Surreal Engine

**Surreal is a fork of [Godot Engine](https://godotengine.org) 4.8 built around
real-time traced lighting.** It keeps Godot's editor, scripting and export. It
replaces the parts of the Forward+ renderer that need baking or shadow maps with
**RAFAEL**, a traced global illumination system, and runs physics on
[Box3D](https://github.com/erincatto/box3d).

## RAFAEL

**R**adiance **A**pproximation with **F**og, **A**mbient and **E**missive **L**ight.

Real-time global illumination with nothing to bake. Add one `PXTGI3D` node to a
scene and light from the sun, omni and spot lights and emissive surfaces bounces
off everything it reaches, every frame. Moving objects and characters take part
as they move.

- **Traced bounce light.** Each visible pixel is traced against the scene's
  meshes, as triangles at a distance-picked LOD, and against collision shapes
  where no mesh stands in for them. Rays that hit something on screen reuse last
  frame's image. Rays that leave the screen read a radiance cache, which gives
  multiple bounces.
- **Skinned meshes.** Characters are skinned on the CPU when their pose changes
  and traced like any other mesh. They cast and receive bounce light, shadows and
  reflections.
- **Emissives as lights.** Emissive surfaces light the scene directly, computed
  exactly per pixel, with soft traced shadows that sharpen toward contact.
- **Traced shadows.** The sun, omni and spot lights use stochastic soft traced
  shadows instead of shadow maps.
- **Traced reflections.** Smooth surfaces get traced reflections, on screen and
  off screen, including the nearest see-through surface. They blend with
  reflection probes.
- **Volumetric fog.** RAFAEL draws its own per-pixel volumetric fog in place of
  Godot's froxel fog. It has traced sun shafts, shadowed omni and spot lights,
  and bounce light from a probe volume around the camera. The same probes light
  transparent surfaces.
- **No leaks.** Sky light stays out of closed rooms, and fog and probes stay out
  from behind walls.
- **Path-traced reference.** A ground-truth mode that path traces the same scene,
  to compare the real-time result against.

RAFAEL replaces SDFGI and VoxelGI in the viewports it draws to. It runs on the
Forward+ renderer only. The full reference is in the `PXTGI3D` class docs.

### Renderer changes behind it

- Compositor effects can provide the scene's GI and volumetric fog
  (`COMPOSITOR_EFFECT_FLAG_PROVIDES_GI`, `COMPOSITOR_EFFECT_FLAG_PROVIDES_FOG`),
  so Godot's own passes don't run.
- Lights with traced shadows skip Godot's shadow atlas.
- The depth pre-pass writes motion vectors for pre-opaque effects.

## Physics

3D physics runs on Box3D in place of Godot Physics and Jolt.

## Getting the engine

There are no binary releases. Build from source with SCons as for Godot; see
[Godot's compiling docs](https://docs.godotengine.org/en/latest/engine_details/development/compiling)
for each platform.

## Credits and license

Surreal is based on [Godot Engine](https://github.com/godotengine/godot), by
Juan Linietsky, Ariel Manzur and the Godot contributors. RAFAEL grew out of the
GI in [uno1982/godot](https://github.com/uno1982/godot)'s `feature/physx5-module`
branch, with PhysX removed.

Like Godot, Surreal is under the [MIT license](LICENSE.txt). Godot's own README
is in [README.md](README.md). Its documentation and class reference apply to
everything Surreal does not change.
