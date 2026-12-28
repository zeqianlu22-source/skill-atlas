// kind: 0 渐变矩形 1 字形 2 切角面板 3 圆环/弧 4 图像 5 小地图 6 多边形标记 7 波形条
in vec2 q;
in vec2 px;
flat in vec2 sz;
in vec2 uv;
flat in vec4 cA;
flat in vec4 cB;
flat in vec4 P;
flat in vec4 M;
out vec4 o;
uniform sampler2D tAtlas, tImg, tBack;
uniform vec4 uScreen;
uniform vec4 uUi;
uniform vec4 uMapK;
float cham(vec2 p, vec2 h, vec4 c) {
    vec2 d = abs(p) - h;
    float b = max(d.x, d.y);
    float k = p.x < 0. ? (p.y < 0. ? c.x : c.w) : (p.y < 0. ? c.y : c.z);
    return max(b, (abs(p.x) - h.x + abs(p.y) - h.y + k) * .70711);
}
vec4 pm(vec4 c, float a) {
    return vec4(c.rgb * c.a * a, c.a * a);
}
void main() {
    int k = int(M.x + .5);
    vec2 p = (q - .5) * sz;
    float ps = uScreen.z;
    o = vec4(0.);  // ps: 每像素对应的虚拟单位
    if (k == 0)
        o = pm(mix(cA, cB, P.x > .5 ? q.x : q.y), 1.);
    else if (k == 1) {
        float a = texture(tAtlas, uv).r;
        o = pm(mix(cA, cB, q.y * P.x), a);
    } else if (k == 2) {
        float d = cham(p, sz * .5 - 1., P), aa = max(ps, .7);
        float f = smoothstep(aa, -aa, d), b = smoothstep(M.z + aa, M.z - aa, abs(d + M.z));
        vec3 bk = textureLod(tBack, vec2(px.x * uScreen.x, 1. - px.y * uScreen.y), 0.).rgb * uUi.y;
        bk = bk / (1. + bk);
        float sc = M.w * (.5 + .5 * sin(px.y * 2.2 + uUi.x * 1.5)) * .05 +
                   M.w * .05 * smoothstep(.985, 1., fract(px.y * .0013 - uUi.x * .11));
        vec4 c = pm(cA, f);
        c.rgb += (bk * .10 + cB.rgb * sc) * f * cA.a;
        o = c * (1. - b * cB.a * f) + pm(cB, b * f);
    } else if (k == 3) {
        float r = length(p), a = atan(p.x, -p.y);
        float w = P.y;
        float d = abs(r - P.x) - w;
        float m = smoothstep(ps, -ps, d);
        float sp = P.w - P.z;
        float t = mod(a - P.z, 6.28318);
        float g = sp > 6.27 ? 1. : smoothstep(0., .02, t) * smoothstep(sp, sp - .02, t);
        o = (pm(cA, m) + vec4(cA.rgb * cA.a * exp(-max(d, 0.) * .35) * cB.a, 0.)) * g;
    } else if (k == 4) {
        float d = cham(p, sz * .5 - 1., P);
        vec3 t = texture(tImg, vec2(q.x, 1. - q.y)).rgb;
        t = mix(t, vec3(dot(t, vec3(.3, .6, .1))) * cB.rgb * 1.6, cB.a);
        o = pm(vec4(t * cA.rgb, cA.a), smoothstep(ps, -ps, d));
    } else if (k == 5) {  // P: 中心 uv、旋转、缩放
        float d = cham(p, sz * .5 - 1., vec4(M.z));
        float s = sin(P.z), c = cos(P.z);
        vec2 r = vec2(p.x * c - p.y * s, p.x * s + p.y * c) * uMapK.z;
        vec2 u = P.xy + r * uMapK.xy;
        vec4 t = texture(tImg, u);
        float in_ = step(0., u.x) * step(u.x, 1.) * step(0., u.y) * step(u.y, 1.);
        float gr = M.w;
        vec3 col = mix(vec3(.02, .035, .06), t.rgb, in_);
        col += .06 * cB.rgb * (1. - smoothstep(0., .03, abs(fract(length(p) / max(gr, 1.)) - .5)));
        col *= 1. - .35 * smoothstep(.2, .5, length(q - .5));
        o = pm(vec4(col, cA.a), smoothstep(ps, -ps, d));
        float b = smoothstep(1.6 + ps, 1.6 - ps, abs(d + 1.6));
        o = o * (1. - b * cB.a) + pm(cB, b * smoothstep(ps, -ps, d));
    } else if (k == 6) {
        float n = P.x;
        float a = atan(p.x, -p.y) + P.y;
        float sg = 6.28318 / n;
        float d = cos(floor(.5 + a / sg) * sg - a) * length(p) - P.z;
        float f = smoothstep(ps, -ps, d);
        float w = P.w > 0. ? smoothstep(ps, -ps, abs(d + P.w) - P.w) : 1.;
        o = pm(cA, f * w) + vec4(cA.rgb * cA.a * exp(-max(d, 0.) * .30) * cB.a, 0.);
    } else {
        float n = P.x;
        float i = floor(q.x * n);
        float h = fract(sin(i * 12.9898 + floor(uUi.x * 14.) * 78.233) * 43758.5453);
        float e = P.y * (.25 + .75 * h) * (1. - pow(abs(i / n * 2. - 1.), 2.) * .7) + .05;
        float x = abs(fract(q.x * n) - .5);
        o = pm(mix(cA, cB, abs(q.y - .5) * 2.), step(abs(q.y - .5) * 2., e) * step(x, .30));
    }
}
