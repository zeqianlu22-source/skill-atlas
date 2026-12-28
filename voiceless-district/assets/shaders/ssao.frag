// 半分辨率环境光遮蔽 + 朝主光的屏幕空间接触阴影
in vec2 uv;
out vec4 o;
uniform sampler2D tDepth, tG1;
uniform int uTaps;
void main() {
    float d = texture(tDepth, uv).r;
    if (d >= .99999) {
        o = vec4(1.);
        return;
    }
    vec3 P = posFromDepth(uv, d);
    vec3 N = octDec(texture(tG1, uv).xy);
    float z = linDepth(d);
    float rad = .75, ph = ign(gl_FragCoord.xy + 5.588 * mod(uMirror.z, 8.)) * 6.2832;
    float sc = min(rad * uP[1][1] * .5 / z, .22);
    float a = 0.;
    vec2 asp = vec2(uRes.y * uRes.z, 1.);
    for (int i = 0; i < uTaps; i++) {
        float t = (float(i) + .5) / float(uTaps);
        float r = t * sc;
        float an = ph + t * float(uTaps) * 2.39996;
        vec2 q = uv + vec2(cos(an), sin(an)) * r * asp;
        float dq = texture(tDepth, q).r;
        vec3 v = posFromDepth(q, dq) - P;
        float l = length(v);
        a += max(dot(v, N) / max(l, 1e-3) - .08, 0.) * smoothstep(rad * 1.4, rad * .2, l);
    }
    float ao = clamp(1. - 2.1 * a / float(uTaps), 0., 1.);
    // 接触阴影：从表面向上方偏光源方向短距步进
    vec3 L = normalize(uMoonDir.xyz + vec3(0, .5, 0));
    float cs = 1.;
    float jt = ign(gl_FragCoord.xy + 3.1 * mod(uMirror.z, 8.));
    if (z < 26.)
        for (int i = 0; i < 6; i++) {
            float t = (float(i) + jt) * .05 + .02;
            vec4 h = uVP * vec4(P + N * .015 + L * t, 1.);
            vec3 q = h.xyz / h.w * .5 + .5;
            float dz = linDepth(q.z) - linDepth(texture(tDepth, q.xy).r);
            if (dz > .012 && dz < .16) {
                cs = mix(.35, 1., t / .32);
                break;
            }
        }
    o = vec4(ao * ao, cs, 0., 1.);
}
