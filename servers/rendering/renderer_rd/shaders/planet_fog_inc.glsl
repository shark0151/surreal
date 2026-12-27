// The fog around the camera by formula, without shadows. PLANET_FOG: the including shader's PlanetFog.

// Its optical depth along a ray of length p_length that starts at an altitude and rises by p_rise a meter.
float fog_between(float p_altitude, float p_rise, float p_length) {
	float k = abs(p_rise) * p_length / PLANET_FOG.layer.y;
	float lowest = min(p_altitude, p_altitude + p_rise * p_length);
	return PLANET_FOG.layer.x * exp(min(-lowest / PLANET_FOG.layer.y, 20.0)) * p_length * (k < 1e-2 ? 1.0 - 0.5 * k : (1.0 - exp(-k)) / k);
}

float henyey_greenstein(float cos_theta, float g) {
	return 0.0795774715459 * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cos_theta, 1.5);
}

// The light bouncing in it, all directions' mean, for p_flow 1 with how much more of it comes from above than from the
// side. p_above: the share of the layer above.
vec3 fog_field(float p_above, float p_flow) {
	float at = clamp(p_above * 16.0 - 0.5, 0.0, 15.0);
	int i = min(int(at), 14);
	return mix(PLANET_FOG.field[i].rgb + p_flow * PLANET_FOG.flow[i].rgb, PLANET_FOG.field[i + 1].rgb + p_flow * PLANET_FOG.flow[i + 1].rgb, at - float(i));
}

// The sun's light that it turned only a little, over that share of the layer.
vec3 fog_halo(float p_above) {
	float depth = p_above * PLANET_FOG.sun.w;
	return PLANET_FOG.sun.rgb * (exp(-depth * (1.0 - PLANET_FOG.color.w)) - exp(-depth));
}

// How far a ray goes on through it when nothing is in the way.
float fog_reach(float p_altitude, float p_rise) {
	return p_rise < 0.0 ? min(p_altitude / -p_rise, 1e5) : 1e5;
}

// The share of the layer above the place where a ray from p_from (that share there) has passed an optical depth.
float fog_above(float p_from, float p_rise, float p_depth) {
	return clamp(p_from - p_depth * p_rise / (PLANET_FOG.layer.x * PLANET_FOG.layer.y), 0.0, 1.0);
}

// The light it sends along a ray that meets nothing, for light gathered from many: p_through is what it lets through,
// light it scatters nearly straight on included (delta scaling). p_cos: the cosine between the ray and the sun.
vec3 fog_to_sky(float p_altitude, float p_rise, float p_cos, out float p_through) {
	float kept = 1.0 - PLANET_FOG.color.w;
	p_through = exp(-kept * fog_between(p_altitude, p_rise, fog_reach(p_altitude, p_rise)));
	float direct = henyey_greenstein(p_cos, PLANET_FOG.to_sun.w);
	float here = exp(-p_altitude / PLANET_FOG.layer.y);
	vec3 light = vec3(0.0);
	for (int i = 0; i < 4; i++) {
		// In steps that each add an equal share.
		float above = fog_above(here, p_rise, -log(1.0 - (float(i) + 0.5) * 0.25 * (1.0 - p_through)) / kept);
		light += fog_field(above, p_rise * PLANET_FOG.to_sun.w) + PLANET_FOG.sun.rgb * exp(-above * PLANET_FOG.sun.w * kept) * direct;
	}
	light = max(light * 0.25 * (PLANET_FOG.color.rgb - PLANET_FOG.color.w), vec3(0.0)) * (1.0 - p_through) / kept;
	return p_rise > 0.0 ? light + fog_halo(here) * henyey_greenstein(p_cos, PLANET_FOG.up.w) : light;
}

// The light it sends along a ray of a length, and the share it lets through (a), as PXTGI marches it.
vec4 fog_along(float p_altitude, float p_rise, float p_length, float p_cos) {
	p_altitude = max(p_altitude, 0.0);
	float through = exp(-fog_between(p_altitude, p_rise, p_length));
	float direct = henyey_greenstein(p_cos, PLANET_FOG.up.w);
	float here = exp(-p_altitude / PLANET_FOG.layer.y);
	vec3 light = vec3(0.0);
	for (int i = 0; i < 4; i++) {
		float above = fog_above(here, p_rise, -log(1.0 - (float(i) + 0.5) * 0.25 * (1.0 - through)));
		light += fog_field(above, 0.0) + fog_halo(above) * 0.0795774715459 + PLANET_FOG.sun.rgb * exp(-above * PLANET_FOG.sun.w) * direct;
	}
	return vec4(light * 0.25 * PLANET_FOG.color.rgb * (1.0 - through), through);
}
