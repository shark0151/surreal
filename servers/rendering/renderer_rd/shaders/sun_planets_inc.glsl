// How much of the sun's light reaches a point past planets: their air, their fog, and the ground of those in front of it.

#define MAX_SUN_PLANETS 4

// A planet around the camera (LightStorage::SunPlanetData), in meters. A layer: its optical depth straight up from the
// ground, and the height over which it thins out to 37% (w).
struct SunPlanet {
	vec4 up; // away from the planet's center at the camera, w: the camera's altitude
	vec4 gas;
	vec4 haze;
	vec4 fog;
	vec4 absorbing; // w: the altitude at which this one is thickest
	vec4 size; // x: the planet's radius, y: how far above and below that altitude the absorbing layer ends, z: the top of the air (0: none)
};

// The layer between a point and the sun, over that straight up from the ground. up: the sine of the sun's height there,
// lowest: the lowest altitude of a ray to a sun below the horizontal. Ren and MacKenzie's erfc.
float sun_layer(float height, float radius, float altitude, float lowest, float up) {
	const float a = 2.911;
	float level = sqrt(1.5707963 * (radius + altitude) / height);
	float rising = exp(min(-altitude / height, 20.0)) * level * a / ((a - 1.0) * level * abs(up) + sqrt(level * level * up * up + a * a));
	return up >= 0.0 ? rising : 2.0 * sqrt(1.5707963 * (radius + lowest) / height) * exp(-lowest / height) - rising;
}

// The share of the absorbing layer above a place in it: 0 its bottom, 1 where it's thickest, 2 its top.
float sun_absorbing_above(float at) {
	at = clamp(at, 0.0, 2.0);
	return at < 1.0 ? 1.0 - 0.5 * at * at : 0.5 * (2.0 - at) * (2.0 - at);
}

// How much of a disk is over a line that its middle is x radii over: a fit, right to 0.3%.
float sun_disk_over(float x) {
	x = clamp(x, -1.0, 1.0);
	return 0.5 + x * (0.6366 - x * x * (0.1018 + 0.0348 * x * x));
}

// The optical depth of all layers. side: the cosine of the sun's height, r: from the planet's center.
vec3 sun_depth(SunPlanet p, float r, float altitude, float lowest, float up, float side) {
	float radius = p.size.x;
	vec3 depth = p.gas.rgb * sun_layer(p.gas.w, radius, altitude, lowest, up);
	depth += p.haze.rgb * sun_layer(p.haze.w, radius, altitude, lowest, up);
	if (p.fog.r > 0.0) {
		depth += p.fog.rgb * sun_layer(p.fog.w, radius, altitude, lowest, up);
	}
	// The absorbing layer as if all of it lay a little above the ray's lowest point: a fit.
	float at_lowest = (lowest - p.absorbing.w) / p.size.y + 1.0;
	float slant = r * side / (radius + lowest + p.size.y * (at_lowest < 0.0 ? 1.0 - at_lowest - 0.18 / (1.0 - 1.9 * at_lowest) : 0.82 * exp(-1.76 * min(at_lowest, 2.0))));
	float absorbing = sun_absorbing_above((altitude - p.absorbing.w) / p.size.y + 1.0);
	absorbing = up < 0.0 ? 2.0 * sun_absorbing_above(at_lowest) - absorbing : absorbing;
	return max(depth + p.absorbing.rgb * absorbing / sqrt(max(1.0 - slant * slant, 1e-6)), vec3(0.0));
}

// How much of the sun's light reaches a point past one planet. d: the point from the camera, sun_radius: the sine of
// the sun's angular radius.
vec3 sun_past_planet(SunPlanet p, vec3 d, vec3 to_sun, float sun_radius) {
	float radius = p.size.x;
	float camera = radius + p.up.w;
	float above = dot(d, d) + 2.0 * camera * dot(p.up.xyz, d);
	float r = sqrt(camera * camera + above);
	float altitude = p.up.w + above / (r + camera);
	float up = clamp((camera * dot(p.up.xyz, to_sun) + dot(d, to_sun)) / r, -1.0, 1.0);
	float side = sqrt(1.0 - up * up);
	float lowest = altitude - r * up * up / (1.0 + side);
	// The angle the sun stands over the planet's edge.
	float over = (up + sqrt(max(altitude * (2.0 * radius + altitude), 0.0)) / r) / max(side, 1e-4);
	if (altitude > 1e6) {
		// The same, exact from far away.
		vec3 at = p.up.xyz * camera + d;
		lowest = length(at - to_sun * dot(at, to_sun)) - radius;
		side = (radius + lowest) / r;
		over = up < 0.0 ? lowest / (-up * r) : 1.0;
	}
	sun_radius = max(sun_radius, 0.001);
	float hides = min(radius / (r * sun_radius), 1.0);
	float shown = 1.0 - hides * hides * (1.0 - sun_disk_over(over / sun_radius));
	if (shown <= 0.0 || p.size.z <= 0.0) {
		return vec3(shown);
	}
	if (up >= 0.0 || altitude < p.size.z) {
		return shown * exp(-sun_depth(p, r, altitude, max(lowest, 0.0), up, side));
	}

	// From outside of the air, which may dim only a part of the sun's disk: in bands. The disk's middle and radius, as
	// altitudes at the planet's edge.
	float wide = max(-up * r * sun_radius, 1.0);
	float low = max(lowest - wide, 0.0);
	float high = max(min(lowest + wide, 0.6 * p.size.z), low);
	const int BANDS = 6;
	vec3 seen = vec3(sun_disk_over((lowest - low) / wide));
	above = seen.x;
	for (int i = 0; i < BANDS && high > low; i++) {
		float next = sun_disk_over((lowest - mix(low, high, float(i + 1) / float(BANDS))) / wide);
		float altitude_at = mix(low, high, (float(i) + 0.5) / float(BANDS));
		seen -= (above - next) * (1.0 - exp(-sun_depth(p, radius + altitude_at, p.size.z, altitude_at, -1.0, 1.0)));
		above = next;
	}
	return 1.0 - hides * hides * (1.0 - seen);
}
