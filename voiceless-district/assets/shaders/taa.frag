in vec2 uv;
out vec4 o;
uniform sampler2D tCur, tHist, tDepth;
uniform vec4 uTaa;
uniform vec4 uMovers[24];
uniform int uNMov;
vec3 tm(vec3 c) {
    return c / (1. + luma(c));
}
vec3 itm(vec3 c) {
    return c / max(1. - luma(c), 1e-3);
}
void main() {
    vec2 px = uRes.zw;
    vec3 c = tm(texture(tCur, uv).rgb);
    vec3 m1 = c, m2 = c * c, mn = c, mx = c;
    float dn = texture(tDepth, uv).r;
    vec2 du = uv;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++) {
            if (x == 0 && y == 0)
                continue;
            vec2 q = uv + vec2(x, y) * px;
            vec3 s = tm(texture(tCur, q).rgb);
            m1 += s;
            m2 += s * s;
            mn = min(mn, s);
            mx = max(mx, s);
            float dq = texture(tDepth, q).r;
            if (dq < dn) {
                dn = dq;
                du = q;
            }
        }
    m1 /= 9.;
    vec3 sd = sqrt(max(m2 / 9. - m1 * m1, 0.));
    vec3 lo = max(mn, m1 - 1.35 * sd), hi = min(mx, m1 + 1.35 * sd);
    vec3 P = posFromDepth(du, dn);
    vec3 mv = vec3(0.);
    float k = uTaa.x;
    vec4 h = uPrevVP * vec4(P - mv, 1.);
    vec2 pu = h.xy / h.w * .5 + .5 + (uv - du);
    if (any(lessThan(pu, vec2(0.))) || any(greaterThan(pu, vec2(1.))) || uTaa.y < .5) {
        o = vec4(itm(c), 1.);
        return;
    }
    vec3 hs = tm(max(texture(tHist, pu).rgb, 0.));
    vec3 hc = clamp(hs, lo, hi);
    float dv = length((pu - uv) * uRes.xy);
    k = mix(k, .22, clamp(dv * .05, 0., 1.));
    o = vec4(itm(mix(hc, c, k)), 1.);
}
