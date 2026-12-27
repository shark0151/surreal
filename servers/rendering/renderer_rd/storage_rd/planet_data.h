/**************************************************************************/
/*  planet_data.h                                                         */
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

namespace RendererRD {

// What sun_planets_inc.glsl's structs hold. LightStorage fills them.

static constexpr int MAX_SUN_PLANETS = 4;

struct SunPlanetData {
	float up[4];
	float gas[4];
	float haze[4];
	float fog[4];
	float absorbing[4];
	float size[4];
};

struct PlanetAirData {
	float sunlight[4] = {};
	float haze_scattered[4] = {};
	float haze_forward[4] = {};
	float bounced[3][4] = {};
};

struct PlanetFogData {
	static constexpr int CELLS = 16;
	float layer[4] = {};
	float up[4] = {};
	float to_sun[4] = {};
	float sun[4] = {};
	float color[4] = {};
	float field[CELLS][4] = {};
	float flow[CELLS][4] = {};
};

} // namespace RendererRD
