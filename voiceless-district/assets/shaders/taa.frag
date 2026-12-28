in vec2 uv;
out vec4 o;
uniform sampler2D tCur, tHist, tDepth, tG2, tVel;
uniform vec4 uTaa;  // 当前帧权重, 历史可用, 本帧抖动
vec3 tm(vec3 c) {
    return c / (1. + luma(c));
}
vec3 itm(vec3 c) {
    return c / max(1. - luma(c), 1e-3);
}
// Catmull-Rom 取样：移动时历史帧不会越来越糊
vec3 hist(vec2 uv) {
    vec2 p = uv * uRes.xy, c = floor(p - .5) + .5, f = p - c;
    vec2 w0 = f * (-.5 + f * (1. - .5 * f)), w1 = 1. + f * f * (-2.5 + 1.5 * f), w2 = f * (.5 + f * (2. - 1.5 * f)),
         w3 = f * f * (-.5 + .5 * f), w12 = w1 + w2;
    vec2 a = (c - 1.) * uRes.zw, b = (c + w2 / w12) * uRes.zw, d = (c + 2.) * uRes.zw;
    vec4 s = vec4(texture(tHist, b).rgb, 1.) * (w12.x * w12.y) + vec4(texture(tHist, vec2(b.x, a.y)).rgb, 1.) * (w12.x * w0.y) +
             vec4(texture(tHist, vec2(a.x, b.y)).rgb, 1.) * (w0.x * w12.y) +
             vec4(texture(tHist, vec2(d.x, b.y)).rgb, 1.) * (w3.x * w12.y) +
             vec4(texture(tHist, vec2(b.x, d.y)).rgb, 1.) * (w12.x * w3.y);
    return max(s.rgb / s.a, 0.);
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
    float k = uTaa.x;
    vec2 pu = uv;
    if (texture(tG2, du).a < -.5)
        pu += texture(tVel, du).xy;
    else {
        vec4 h = uPrevVP * vec4(posFromDepth(du, dn), 1.);
        pu += h.xy / h.w * .5 + .5 - du - uTaa.zw;
    }
    if (any(lessThan(pu, vec2(0.))) || any(greaterThan(pu, vec2(1.))) || uTaa.y < .5) {
        o = vec4(itm(c), 1.);
        return;
    }
    vec3 hs = tm(hist(pu));
    vec3 hc = clamp(hs, lo, hi);
    float dv = length((pu - uv) * uRes.xy);
    k = mix(k, .22, clamp(dv * .05, 0., 1.));
    o = vec4(itm(mix(hc, c, k)), 1.);
}
