/**
 * Copyright (C) 2013 Jorge Jimenez (jorge@iryoku.com)
 * Copyright (C) 2013 Jose I. Echevarria (joseignacioechevarria@gmail.com)
 * Copyright (C) 2013 Belen Masia (bmasia@unizar.es)
 * Copyright (C) 2013 Fernando Navarro (fernandn@microsoft.com)
 * Copyright (C) 2013 Diego Gutierrez (diegog@unizar.es)
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * this software and associated documentation files (the "Software"), to deal in
 * the Software without restriction, including without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 * of the Software, and to permit persons to whom the Software is furnished to
 * do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software. As clarification, there
 * is no requirement that the copyright notice and permission be included in
 * binary distributions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#[vertex]
#version 450

#VERSION_DEFINES

layout(location = 0) out vec2 tex_coord;
layout(location = 1) out vec4 offset[3];

layout(push_constant, std430) uniform Params {
	vec2 inv_size;
	float threshold;
	uint linear_color;
}
params;

void main() {
	vec2 vertex_base;
	if (gl_VertexIndex == 0) {
		vertex_base = vec2(-1.0, -1.0);
	} else if (gl_VertexIndex == 1) {
		vertex_base = vec2(-1.0, 3.0);
	} else {
		vertex_base = vec2(3.0, -1.0);
	}
	gl_Position = vec4(vertex_base, 0.0, 1.0);
	tex_coord = clamp(vertex_base, vec2(0.0, 0.0), vec2(1.0, 1.0)) * 2.0; // saturate(x) * 2.0

	offset[0] = fma(params.inv_size.xyxy, vec4(-1.0, 0.0, 0.0, -1.0), tex_coord.xyxy);
	offset[1] = fma(params.inv_size.xyxy, vec4(1.0, 0.0, 0.0, 1.0), tex_coord.xyxy);
	offset[2] = fma(params.inv_size.xyxy, vec4(-2.0, 0.0, 0.0, -2.0), tex_coord.xyxy);
}

#[fragment]
#version 450

#VERSION_DEFINES

layout(location = 0) in vec2 tex_coord;
layout(location = 1) in vec4 offset[3];

layout(set = 0, binding = 0) uniform sampler2D color_tex;

layout(location = 0) out vec2 edges;

layout(push_constant, std430) uniform Params {
	vec2 inv_size;
	float threshold;
	uint linear_color;
}
params;

#define SMAA_LOCAL_CONTRAST_ADAPTATION_FACTOR 2.0

// The threshold is meant for nonlinear colors: on linear ones it misses dark edges.
vec3 get_color(vec2 uv) {
	vec3 color = texture(color_tex, uv).rgb;
	if (bool(params.linear_color)) {
		color = max(color, vec3(0.0));
		color = mix(1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, 12.92 * color, lessThan(color, vec3(0.0031308)));
	}
	return color;
}

#ifdef MODE_FILMIC

float difference(vec3 a, vec3 b) {
	vec3 d = abs(a - b);
	return max(max(d.r, d.g), d.b);
}

// Filmic SMAA's morphological edge suppression (Jimenez 2016): an edge stays if the strongest pattern around it passes
// through it. For a vertical edge, h are the horizontal edges at its ends: upper left, upper right, lower left, lower
// right; v the vertical ones: above, the edge itself, below, one pixel to the left, one pixel to the right.
bool in_pattern(float h0, float h1, float h2, float h3, float v0, float v1, float v2, float v_left, float v_right) {
	float with_edge = max(0.0, v0 + v1 + v2 - (h0 + h1 + h2 + h3)); // A line.
	with_edge = max(with_edge, h0 + v1 + h2 - (v0 + h1 + v2 + h3)); // U shapes.
	with_edge = max(with_edge, h1 + v1 + h3 - (v0 + h0 + v2 + h2));
	with_edge = max(with_edge, h0 + v1 + h3 - (v0 + h1 + h2 + v2 + v_left + v_right)); // Z shapes.
	with_edge = max(with_edge, h2 + v1 + h1 - (v0 + h0 + h3 + v2 + v_left + v_right));
	with_edge = max(with_edge, h0 + v1 + v2 - (v0 + h1 + h2 + h3 + v_left)); // L shapes.
	with_edge = max(with_edge, h1 + v1 + v2 - (v0 + h0 + h2 + h3 + v_right));
	with_edge = max(with_edge, h2 + v1 + v0 - (h0 + h1 + v2 + h3 + v_left));
	with_edge = max(with_edge, h3 + v1 + v0 - (h0 + h1 + v2 + h2 + v_right));

	float without_edge = max(0.0, h0 + h1 - (v0 + v1)); // Lines across its ends.
	without_edge = max(without_edge, h2 + h3 - (v1 + v2));
	without_edge = max(without_edge, h0 + v0 - (h1 + v1)); // Corners at its ends.
	without_edge = max(without_edge, h1 + v0 - (h0 + v1));
	without_edge = max(without_edge, h2 + v2 - (h3 + v1));
	without_edge = max(without_edge, h3 + v2 - (h2 + v1));

	return with_edge > 2.0 * params.threshold && without_edge - with_edge < v1;
}

void main() {
	vec2 pixel = params.inv_size;
	vec3 center = get_color(tex_coord);
	vec3 left = get_color(offset[0].xy);
	vec3 top = get_color(offset[0].zw);
	float edge_left = difference(center, left);
	float edge_top = difference(center, top);

	edges = step(vec2(params.threshold), vec2(edge_left, edge_top));
	if (dot(edges, vec2(1.0)) == 0.0) {
		discard;
	}

	vec3 right = get_color(offset[1].xy);
	vec3 bottom = get_color(offset[1].zw);
	vec3 top_left = get_color(tex_coord - pixel);
	float right_edge = difference(center, right);
	float bottom_edge = difference(center, bottom);
	float top_left_left = difference(top_left, top); // The left edge's neighbor above.
	float top_left_top = difference(top_left, left); // The top edge's neighbor to the left.

	if (edges.x > 0.0) {
		vec3 bottom_left = get_color(tex_coord + vec2(-pixel.x, pixel.y));
		vec3 left_left = get_color(offset[2].xy);
		edges.x = float(in_pattern(top_left_top, edge_top, difference(left, bottom_left), bottom_edge,
				top_left_left, edge_left, difference(bottom_left, bottom), difference(left_left, left), right_edge));
	}
	if (edges.y > 0.0) {
		vec3 top_right = get_color(tex_coord + vec2(pixel.x, -pixel.y));
		vec3 top_top = get_color(offset[2].zw);
		edges.y = float(in_pattern(top_left_left, edge_left, difference(top, top_right), right_edge,
				top_left_top, edge_top, difference(top_right, right), difference(top_top, top), bottom_edge));
	}
	if (dot(edges, vec2(1.0)) == 0.0) {
		discard;
	}
}

#else

void main() {
	vec2 threshold = vec2(params.threshold);

	vec4 delta;
	vec3 C = get_color(tex_coord);

	vec3 Cleft = get_color(offset[0].xy);
	vec3 t = abs(C - Cleft);
	delta.x = max(max(t.r, t.g), t.b);

	vec3 Ctop = get_color(offset[0].zw);
	t = abs(C - Ctop);
	delta.y = max(max(t.r, t.g), t.b);

	edges = step(threshold, delta.xy);

	if (dot(edges, vec2(1.0, 1.0)) == 0.0) {
		discard;
	}

	vec3 Cright = get_color(offset[1].xy);
	t = abs(C - Cright);
	delta.z = max(max(t.r, t.g), t.b);

	vec3 Cbottom = get_color(offset[1].zw);
	t = abs(C - Cbottom);
	delta.w = max(max(t.r, t.g), t.b);

	vec2 max_delta = max(delta.xy, delta.zw);

	vec3 Cleftleft = get_color(offset[2].xy);
	t = abs(Cleft - Cleftleft);
	delta.z = max(max(t.r, t.g), t.b);

	vec3 Ctoptop = get_color(offset[2].zw);
	t = abs(Ctop - Ctoptop);
	delta.w = max(max(t.r, t.g), t.b);

	max_delta = max(max_delta.xy, delta.zw);
	float final_delta = max(max_delta.x, max_delta.y);

	edges.xy *= step(final_delta, SMAA_LOCAL_CONTRAST_ADAPTATION_FACTOR * delta.xy);
}

#endif // MODE_FILMIC
