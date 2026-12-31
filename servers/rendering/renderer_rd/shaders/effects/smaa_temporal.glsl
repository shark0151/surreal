#[vertex]

#version 450

#VERSION_DEFINES

void main() {
	// A triangle over the whole picture.
	gl_Position = vec4(gl_VertexIndex == 2 ? 3.0 : -1.0, gl_VertexIndex == 1 ? 3.0 : -1.0, 0.0, 1.0);
}

#[fragment]

#version 450

#VERSION_DEFINES

// Filmic SMAA T2x: the camera shifts a quarter of a pixel one way, then the other, and every picture is the average of two
// frames (resolve), steadied over time where it flickers or stands still (filter).
// "Filmic SMAA: Sharp Morphological and Temporal Antialiasing", Jorge Jimenez, SIGGRAPH 2016.

layout(push_constant, std430) uniform Params {
	highp mat4 reprojection;
	highp vec4 translation;
	ivec2 size;
	float z_near;
	float z_far;
	bool orthogonal;
	bool linear_color;
	bool reset;
	float delta_time;
}
params;

#ifdef MODE_MOTION

// The motion, one over the distance, and what that was a frame ago, of the nearest of every four pixels: smoothed edges
// reach past what they belong to.

layout(set = 0, binding = 0) uniform sampler2D source_depth;
layout(set = 0, binding = 1) uniform sampler2D source_velocity;
layout(location = 0) out vec4 out_motion;

void main() {
	ivec2 pos = ivec2(gl_FragCoord.xy);
	ivec2 nearest = pos * 2;
	float depth = texelFetch(source_depth, nearest, 0).r;
	for (int i = 1; i < 4; i++) {
		ivec2 neighbor = min(pos * 2 + ivec2(i & 1, i >> 1), params.size - 1);
		float neighbor_depth = texelFetch(source_depth, neighbor, 0).r;
		if (neighbor_depth > depth) {
			depth = neighbor_depth;
			nearest = neighbor;
		}
	}

	// The sky is endlessly far away, not at the far plane: the camera's own movement doesn't move it.
	float nearness = 0.0;
	if (depth > 0.0) {
		nearness = params.orthogonal ? 1.0 / mix(params.z_far, params.z_near, depth) : (params.z_near + depth * (params.z_far - params.z_near)) / (params.z_near * params.z_far);
	}

	// Only what moves by itself has drawn its motion, elsewhere it's -1.
	vec2 uv = (vec2(nearest) + 0.5) / vec2(params.size);
	vec4 previous = params.reprojection * vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0) + params.translation * (params.orthogonal ? 1.0 : nearness);
	vec2 velocity = texelFetch(source_velocity, nearest, 0).xy;
	if (all(lessThanEqual(velocity, vec2(-1.0)))) {
		velocity = 0.5 + previous.xy / previous.w * 0.5 - uv;
	}

	out_motion = vec4(velocity, nearness, params.orthogonal ? nearness : nearness / previous.w);
}

#endif // MODE_MOTION

#ifdef MODE_REPROJECT

// How far every four pixels are from where they were a frame ago, and how surely they could be seen there (0 to 1).

layout(set = 0, binding = 0) uniform sampler2D motion;
layout(set = 0, binding = 1) uniform sampler2D previous_motion;
layout(location = 0) out vec4 out_reprojection;

void main() {
	ivec2 pos = ivec2(gl_FragCoord.xy);
	ivec2 half_size = (params.size + 1) / 2;
	vec4 nearest = texelFetch(motion, pos, 0);
	for (int i = 0; i < 9; i++) {
		vec4 neighbor = texelFetch(motion, clamp(pos + ivec2(i % 3, i / 3) - 1, ivec2(0), half_size - 1), 0);
		nearest = neighbor.z > nearest.z ? neighbor : nearest;
	}

	// Hidden behind something nearer that moved another way.
	vec2 previous_pos = vec2(pos) + nearest.xy * vec2(params.size) * 0.5;
	vec4 front = nearest;
	front.z = nearest.w;
	for (int i = 0; i < 4; i++) {
		vec4 neighbor = texelFetch(previous_motion, clamp(ivec2(floor(previous_pos)) + ivec2(i & 1, i >> 1), ivec2(0), half_size - 1), 0);
		front = neighbor.z > front.z ? neighbor : front;
	}
	float hidden = smoothstep(0.02, 0.05, (front.z - nearest.w) / max(front.z, 1e-7));
	hidden *= smoothstep(0.1, 0.5, length((front.xy - nearest.xy) * vec2(params.size)));
	out_reprojection = vec4(nearest.xy, params.reset ? 0.0 : 1.0 - hidden, 0.0);
}

#endif // MODE_REPROJECT

#if defined(MODE_RESOLVE) || defined(MODE_FILTER)

vec3 srgb_to_linear(vec3 color) {
	return mix(pow((color + 0.055) / 1.055, vec3(2.4)), color / 12.92, lessThan(color, vec3(0.04045)));
}

vec4 get_color(vec4 color) {
	return params.linear_color ? color : vec4(srgb_to_linear(color.rgb), color.a);
}

// As bright as it looks, 0 to 1.
float perceived(vec3 linear_color) {
	return sqrt(clamp(dot(linear_color, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0));
}

layout(set = 0, binding = 0) uniform sampler2D reprojection;

// Where the pixel was a frame ago, and how surely it could be seen there (0 to 1).
vec3 reproject(ivec2 pos, vec2 uv) {
	vec3 previous = texelFetch(reprojection, pos / 2, 0).xyz;
	previous.xy += uv;
	if (any(lessThan(previous.xy, vec2(0.0))) || any(greaterThan(previous.xy, vec2(1.0)))) {
		previous.z = 0.0;
	}
	return previous;
}

#endif

#ifdef MODE_RESOLVE

layout(set = 0, binding = 1) uniform sampler2D current_frame;
layout(set = 0, binding = 2) uniform sampler2D previous_frame;
layout(set = 0, binding = 3) uniform sampler2D luma_1; // One to three frames ago.
layout(set = 0, binding = 4) uniform sampler2D luma_2;
layout(set = 0, binding = 5) uniform sampler2D luma_3;
layout(location = 0) out vec4 out_color;
layout(location = 1) out float out_luma;

// How far the 2x2 pixels a are from the closest ones in b.
float closest_match(vec4 a, vec4 b) {
	vec4 closest = abs(a - b);
	closest = min(closest, abs(a - b.yzwx));
	closest = min(closest, abs(a - b.zwxy));
	closest = min(closest, abs(a - b.wxyz));
	return dot(closest, vec4(0.25));
}

void main() {
	ivec2 pos = ivec2(gl_FragCoord.xy);
	vec2 size = vec2(params.size);
	vec2 uv = (vec2(pos) + 0.5) / size;
	vec4 color = get_color(texelFetch(current_frame, pos, 0));
	out_luma = perceived(color.rgb);

	vec3 previous = reproject(pos, uv);
	if (previous.z > 0.0) {
		vec2 velocity = previous.xy - uv;

		// Sampled closer to the pixels' centers, which keeps it sharp.
		vec2 position = previous.xy * size - 0.5;
		vec2 center = floor(position);
		vec2 f = clamp((position - center - 0.5) * 1.46 + 0.5, 0.0, 1.0);
		f = f * f * (3.0 - 2.0 * f);
		vec4 previous_color = get_color(textureLod(previous_frame, (center + f + 0.5) / size, 0.0));

		// Frames two apart have the same shift: if they differ, the previous one doesn't belong here. That finds what moves
		// without motion vectors, see-through things above all.
		vec4 luma_0;
		for (int i = 0; i < 4; i++) { // In textureGather's order.
			ivec2 neighbor = min(pos + ivec2((i == 1 || i == 2) ? 1 : 0, i < 2 ? 1 : 0), params.size - 1);
			luma_0[i] = perceived(get_color(texelFetch(current_frame, neighbor, 0)).rgb);
		}
		vec2 corner = uv + 0.5 / size;
		float change = closest_match(luma_0, textureGather(luma_2, corner + 2.0 * velocity));
		change = max(change, closest_match(textureGather(luma_1, corner + velocity), textureGather(luma_3, corner + 3.0 * velocity)));
		float weight = 0.5 * previous.z * clamp(2.0 - 20.0 * change, 0.0, 1.0);
		color = mix(color, previous_color, weight);
	}
	out_color = color;
}

#endif // MODE_RESOLVE

#ifdef MODE_FILTER

layout(set = 0, binding = 1) uniform sampler2D resolved;
layout(set = 0, binding = 2) uniform sampler2D history;
layout(set = 0, binding = 3) uniform sampler2D previous_contrast;
layout(location = 0) out vec4 out_color;
layout(location = 1) out float out_contrast;

// Catmull-Rom without its four corners: five bilinear samples.
vec4 sample_history(vec2 uv) {
	vec2 size = vec2(params.size);
	vec2 position = uv * size;
	vec2 center = floor(position - 0.5) + 0.5;
	vec2 f = position - center;
	vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
	vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
	vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
	vec2 w3 = f * f * (-0.5 + 0.5 * f);
	vec2 w12 = w1 + w2;
	vec2 uv0 = (center - 1.0) / size;
	vec2 uv12 = (center + w2 / w12) / size;
	vec2 uv3 = (center + 2.0) / size;

	vec4 color = textureLod(history, uv12, 0.0) * (w12.x * w12.y);
	color += textureLod(history, vec2(uv12.x, uv0.y), 0.0) * (w12.x * w0.y);
	color += textureLod(history, vec2(uv0.x, uv12.y), 0.0) * (w0.x * w12.y);
	color += textureLod(history, vec2(uv3.x, uv12.y), 0.0) * (w3.x * w12.y);
	color += textureLod(history, vec2(uv12.x, uv3.y), 0.0) * (w12.x * w3.y);
	return color / (w12.x * w12.y + w12.x * (w0.y + w3.y) + w12.y * (w0.x + w3.x));
}

void main() {
	ivec2 pos = ivec2(gl_FragCoord.xy);
	vec4 color = texelFetch(resolved, pos, 0);
	vec4 darkest = color;
	vec4 brightest = color;
	for (int i = 0; i < 9; i++) {
		vec4 neighbor = texelFetch(resolved, clamp(pos + ivec2(i % 3, i / 3) - 1, ivec2(0), params.size - 1), 0);
		darkest = min(darkest, neighbor);
		brightest = max(brightest, neighbor);
	}
	out_contrast = perceived(brightest.rgb) - perceived(darkest.rgb);

	vec2 uv = (vec2(pos) + 0.5) / vec2(params.size);
	vec3 previous = reproject(pos, uv);
	if (previous.z > 0.0) {
		vec4 old = clamp(sample_history(previous.xy), darkest, brightest);
		// A pixel whose surroundings gain or lose contrast flickers: that needs a longer memory. So does the noise in what
		// stands still, where the history isn't resampled and so can't blur.
		float flicker = abs(out_contrast - textureLod(previous_contrast, previous.xy, 0.0).r);
		float moved = length((previous.xy - uv) * vec2(params.size));
		float convergence_time = mix(0.01, 0.1, max(clamp(flicker * 4.0, 0.0, 1.0), 1.0 - smoothstep(0.0, 0.1, moved)));
		color = mix(color, old, previous.z * exp(-params.delta_time / convergence_time));
	}
	out_color = color;
}

#endif // MODE_FILTER
