// 体积雾：沿视线对辐照度体积、路灯聚光（带阴影）与车灯步进积分
in vec2 uv;
out vec4 o;
uniform sampler2D tDepth, tLights, tNoise;
uniform sampler3D tFR, tFG, tFB;
uniform sampler2DShadow tSpotS, tSpotD;
uniform mat4 uSpotVP[6];
uniform int uSteps;
uniform vec4 uBeams[10];
uniform int uNBeam;
float sh(int i, vec3 P) {
    vec4 h = uSpotVP[i] * vec4(P, 1.);
    if (h.w <= 0.)
        return 1.;
    vec3 c = h.xyz / h.w * .5 + .5;
    if (any(lessThan(c.xy, vec2(.004))) || any(greaterThan(c.xy, vec2(.996))))
        return 1.;
    c.xy = (c.xy + vec2(i % 3, i / 3)) * vec2(1. / 3., .5);
    return min(texture(tSpotS, c), texture(tSpotD, c));
}
void main() {
    float d = texture(tDepth, uv).r;
    vec3 P = posFromDepth(uv, min(d, .99999));
    vec3 D = P - uEye.xyz;
    float L = length(D);
    D /= L;
    float far = min(L, 150.);
    float j = ign(gl_FragCoord.xy + 5.588 * mod(uMirror.z, 8.));
    vec3 acc = vec3(0.);
    float T = 1.;
    float n = float(uSteps);
    float pt = 0.;
    for (int i = 0; i < uSteps; i++) {
        float s = (float(i) + j) / n;
        float t = far * s * s;
        float dt = far * (2. * s / n);
        vec3 q = uEye.xyz + D * t;
        float den = uFog.x * (exp(-max(q.y, 0.) * uFog.y) + .10);
        vec2 w = q.xz * .045 + uWind.xy * TIME * .05;
        den *= .45 + 1.1 * textureLod(tNoise, w * .35 + q.y * .02, 0.).r;
        if (q.y < 1.6)
            den *= 1. + .7 * smoothstep(1.6, 0., q.y);
        vec3 u = (q - uGiLo.xyz) / uGiSz.xyz;
        vec3 in_ = vec3(texture(tFR, u).r, texture(tFG, u).r, texture(tFB, u).r) * 1.25;
        in_ += vec3(.008, .011, .020);
        if (t < 46.)
            for (int k = 0; k < uNBeam; k++) {
                int li = int(uBeams[k].x);
                vec4 l0 = texelFetch(tLights, ivec2(0, li), 0);
                vec3 v = q - l0.xyz;
                float r2 = dot(v, v);
                if (r2 > l0.w * l0.w)
                    continue;
                vec4 l2 = texelFetch(tLights, ivec2(2, li), 0);
                float r = sqrt(r2);
                float c = clamp((dot(v / r, l2.xyz) - l2.w) * texelFetch(tLights, ivec2(3, li), 0).x, 0., 1.);
                if (c <= 0.)
                    continue;
                float a = 1. - r2 / (l0.w * l0.w);
                int s2 = int(uBeams[k].y);
                in_ +=
                    texelFetch(tLights, ivec2(1, li), 0).rgb * c * c * a * a / (r2 + 1.2) * uFog.z * (s2 >= 0 ? sh(s2, q) : 1.);
            }
        float e = exp(-den * dt);
        acc += in_ * T * (1. - e);
        T *= e;
    }
    if (d >= .99999) {
        T *= .55;
        acc += vec3(.010, .009, .018);
    }
    o = vec4(acc, T);
}
