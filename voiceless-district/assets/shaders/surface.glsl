// 城市材质：标准平铺 / 室内映射窗 / 招牌 / 动态广告屏 / 自发光 / 湿路面 / 标线 / 海报
uniform vec4 uMat[120];
uniform vec4 uTint;
uniform vec4 uGlowTint;
uniform sampler2DArray tTileA, tTileB, tSign, tAd;
uniform sampler2D tHeight, tNoise;
struct Surf {
    vec3 alb;
    float rough;
    float metal;
    vec3 N;
    vec3 emi;
    float wet;
    float flag;
};

float flicker(float mode, float seed) {
    if (mode < .5)
        return 1.;
    float t = TIME;
    if (mode < 1.5) {
        float a = step(.12, hash11(floor(t * 11.) + seed * 57.));
        float b = step(.80, vnoise(vec2(t * .35, seed * 9.)));
        return mix(1., .25 + .75 * a, b);
    }
    return .75 + .25 * sin(t * 13. + seed * 9.) * vnoise(vec2(t * 6., seed));
}
float exposed(vec3 p) {  // 1 = 能淋到雨
    vec2 u = (p.xz - uHm.xy) / uHm.zw;
    vec2 e = vec2(.25) / uHm.zw;
    float s = 0.;
    s += step(texture(tHeight, u + e * vec2(.5, .5)).r, p.y + .35);
    s += step(texture(tHeight, u - e * vec2(.5, .5)).r, p.y + .35);
    s += step(texture(tHeight, u + e * vec2(-.5, .5)).r, p.y + .35);
    s += step(texture(tHeight, u + e * vec2(.5, -.5)).r, p.y + .35);
    return s * .25;
}
vec3 ripples(vec2 p) {  // 雨点涟漪法线
    vec2 n = vec2(0);
    for (int k = 0; k < 2; k++) {
        vec2 q = p * (k == 0 ? 2.6 : 4.1) + float(k) * 17.3;
        vec2 id = floor(q), f = fract(q) - .5;
        vec3 h = hash32(id + float(k) * 31.);
        float t = fract(TIME * (.9 + .5 * h.z) + h.x * 7.);
        vec2 c = (hash22(id + floor(TIME * (.9 + .5 * h.z) + h.x * 7.)) - .5) * .5;
        vec2 d = f - c;
        float r = length(d);
        float w = sin((r - t * .55) * 46.) * smoothstep(.10, 0., abs(r - t * .55)) * (1. - t) * (1. - t);
        n += d / max(r, 1e-3) * w * .5;
    }
    return normalize(vec3(n.x, 1., n.y) * vec3(uMisc.x, 1., uMisc.x));
}

// ---------------- 室内映射
vec3 roomPalette(float h) {
    return h < .59 ? vec3(1., .60, .27) : h < .84 ? vec3(.66, .82, 1.) : h < .92 ? vec3(1., .34, .70) : vec3(.28, .86, 1.);
}
void windowSurf(inout Surf s, vec3 rs, vec2 uv, vec4 c, vec3 P, vec3 N, bool shop) {
    vec3 V = normalize(P - uEye.xyz);
    vec3 T = normalize(cross(vec3(0, 1, 0), N));
    vec2 g = uv / rs.xy;
    vec2 id = floor(g);
    vec2 f = fract(g) * rs.xy;
    float seed = c.b * 255.;
    vec3 h = hash32(id + seed * vec2(1.7, 3.1));
    float lit = step(h.x, c.g);
    vec3 d = vec3(dot(V, T), V.y, -dot(V, N));
    d.z = max(d.z, .05);
    vec3 tm = vec3(d.x > 0. ? (rs.x - f.x) / d.x : (-f.x) / min(d.x, -1e-4),
                   d.y > 0. ? (rs.y - f.y) / d.y : (-f.y) / min(d.y, -1e-4), rs.z / d.z);
    float t = min(tm.x, min(tm.y, tm.z));
    vec3 q = vec3(f, 0.) + d * t;
    vec3 pal = roomPalette(fract(c.r + h.y * .37 * (shop ? .0 : 1.)));
    vec3 wall = mix(vec3(.45, .40, .36), vec3(.30, .42, .48), hash12(id + seed + 3.));
    float occ = .35 + .65 * smoothstep(0., rs.y, q.y);
    vec3 col;
    vec2 lamp = vec2(rs.x * .5, rs.z * .45);
    float ld = length(vec2(q.x - lamp.x, q.z - lamp.y));
    if (t == tm.y) {
        col = d.y > 0. ? wall * .7 + vec3(3.5) * smoothstep(.55, .35, ld) : wall * .35 * (1.6 / (1. + ld * ld * .5));
    } else if (t == tm.z) {
        col = wall * occ;
        float px = q.x / rs.x * 4.;
        float a = hash12(vec2(floor(px), id.x + id.y * 7. + seed));
        if (q.y < rs.y * (.22 + .45 * a) && shop == false)
            col *= .25;
        vec2 fr = abs(vec2(q.x - rs.x * (.3 + .4 * h.z), q.y - rs.y * .62));
        if (!shop && fr.x < .35 && fr.y < .25)
            col = mix(vec3(.2, .7, 1.), vec3(1., .4, .6), a) * (1.2 + .6 * sin(TIME * 2. + a * 9.));
    } else
        col = wall * occ * .8 * (1.3 / (1. + .15 * abs(q.z - lamp.y)));
    if (shop) {  // 货架与商品
        float lay = .0;
        for (int i = 0; i < 2; i++) {
            float zz = rs.z * (.30 + .38 * float(i));
            float tt = zz / d.z;
            if (tt < t) {
                vec3 r = vec3(f, 0.) + d * tt;
                float row = floor(r.y / .42);
                float ry = fract(r.y / .42);
                vec2 it = vec2(floor(r.x / .13) + float(i) * 31., row + id.x * 13.);
                vec3 hc = hash32(it + seed);
                if (r.x > .35 + float(i) * .5 && r.x < rs.x - .35 && r.y < 1.75 && r.y > .0) {
                    if (ry < .12 || ry < .25 + .55 * hc.x) {
                        col = ry < .10 ? vec3(.5) : (.25 + .75 * hc) * mix(vec3(1.), pal, .3);
                        col *= .7 + .5 * smoothstep(0., 1.7, r.y);
                        break;
                    }
                }
            }
        }
    } else {  // 家具与人影
        float zz = rs.z * (.35 + .4 * h.z), tt = zz / d.z;
        if (tt < t) {
            vec3 r = vec3(f, 0.) + d * tt;
            float px = rs.x * (.2 + .6 * h.y) + .25 * sin(TIME * .13 + h.x * 40.);
            vec2 b = vec2(r.x - px, r.y);
            float body = step(length(vec2(b.x / .24, max(b.y - 1.05, 0.) / .42 + min(b.y, 0.))), 1.) * step(0., b.y);
            float head = step(length(b - vec2(0., 1.58)), .12);
            if (hash12(id + seed + 9.) < .28 && max(body, head) > .5)
                col *= .06;
            else if (r.y < .75 && abs(r.x - rs.x * (1. - h.y)) < .75)
                col *= .15;
        }
    }
    vec3 e = col * pal * lit * (shop ? 1.15 : .62) * (.6 + .8 * h.z);
    float cur = hash12(id * 1.31 + seed + 5.);
    if (!shop) {
        float cw = cur < .35 ? rs.x : (cur < .7 ? rs.x * .28 : 0.);
        bool in_ = f.x < cw || (cur < .7 && f.x > rs.x - cw);
        if (cur > .85)
            in_ = f.y > rs.y * (.35 + .5 * h.y);
        if (in_) {
            float fold = cur > .85 ? .7 + .3 * step(.3, fract(f.y * 14.)) : .65 + .35 * sin(f.x * 34. + h.x * 9.);
            e = pal * lit * .26 * fold * (.5 + .5 * smoothstep(0., rs.y, f.y));
        }
    }
    s.emi = e;
    s.alb = vec3(.018, .022, .026);
    s.rough = .07 + .12 * vnoise(P.xy * 3. + P.z * 2.7);
    s.metal = 0.;
    s.flag = 0.;
}
void farSurf(inout Surf s, vec3 rs, vec2 uv, vec4 c, vec3 P) {
    vec2 g = uv / rs.xy;
    vec2 id = floor(g), f = fract(g);
    float seed = c.b * 255.;
    float aa = max(fwidth(g.x), fwidth(g.y));
    vec3 h = hash32(id + seed * 3.1);
    vec3 h2 = hash32(floor(id / vec2(5., 1.)) + seed);
    float lit = step(h.x, c.g * (.4 + 1.2 * h2.x));
    float w = smoothstep(.10, .16, f.x) * smoothstep(.90, .84, f.x) * smoothstep(.22, .28, f.y) * smoothstep(.86, .80, f.y);
    float cov = mix(lit * w, c.g * .42, smoothstep(.35, 1.2, aa));
    vec3 pal = roomPalette(fract(c.r * .8 + h.y * .4));
    s.emi = pal * cov * .55 * (.5 + h.z);
    s.alb = vec3(.05, .052, .06);
    s.rough = .35;
    s.metal = .2;
    s.flag = 0.;
}
// ---------------- 动态广告屏
vec3 adImage(float id, vec2 uv) {
    return pow(texture(tAd, vec3(uv, id)).rgb, vec3(2.2));
}
vec3 adScreen(vec4 c, vec2 uv, vec3 P) {
    float id = floor(c.r * 255. + .5), asp = c.g * 255. / 40., hm = c.b * 255. / 8.;
    float t = TIME;
    vec2 u = uv;
    float cyc = fract(t / 9. + id * .37);
    float gl = step(.965, hash11(floor(t * 9.) + id * 3.)) + smoothstep(.015, 0., cyc) + smoothstep(.985, 1., cyc);
    float ln = floor(uv.y * 28.);
    u.x += gl * (hash12(vec2(ln, floor(t * 22.))) - .5) * .16;
    float z = 1. + .035 * sin(t * .31 + id);
    u = (u - .5) / z + .5 + vec2(.010 * sin(t * .23 + id * 2.), .008 * cos(t * .19));
    vec3 k;
    k.r = adImage(id, u + vec2(.0025 + .02 * gl, 0)).r;
    k.g = adImage(id, u).g;
    k.b = adImage(id, u - vec2(.0025 + .02 * gl, 0)).b;
    float sw = smoothstep(.06, 0., abs(fract(uv.y * .5 + uv.x * .15 - t * .09) - .5));
    k += k * sw * 1.1;  // 扫光
    float eq = step(uv.y, .055 * (.3 + .7 * vnoise(vec2(floor(uv.x * 46.) * 1.7, t * 6.)))) * step(.25, fract(uv.x * 46.));
    k = mix(k, mix(vec3(.05, 1.1, 1.6), vec3(1.6, .1, 1.), uv.x), eq * .9);
    vec2 px = uv * vec2(hm * asp, hm) * 22.;
    float fw = max(fwidth(px.x), fwidth(px.y));
    vec2 pf = abs(fract(px) - .5);
    float led = mix(smoothstep(.5, .28, max(pf.x, pf.y)) * 1.5, 1., smoothstep(.25, .7, fw));
    k *= led;
    k *= .93 + .07 * sin(uv.y * hm * 9. - t * 7.);
    vec2 e = smoothstep(vec2(0.), vec2(.012), uv) * smoothstep(vec2(0.), vec2(.012), 1. - uv);
    return k * e.x * e.y;
}

Surf cityStd(vec4 a, vec4 b, vec4 r3, vec3 P, vec3 N, vec2 uv, vec3 tint, bool lite) {
    Surf s;
    s.emi = vec3(0.);
    s.flag = 0.;
    s.wet = 0.;
    vec2 t = uv * a.z;
    vec4 A = texture(tTileA, vec3(t, a.y));
    s.alb = A.rgb * A.rgb * tint;
    s.rough = clamp(A.a * a.w, .03, 1.);
    s.N = N;
#ifndef LITE
    vec4 B = texture(tTileB, vec3(t, a.y));
    s.metal = B.b * b.x;
    float mac = texture(tNoise, P.xz * .021 + P.y * .031).r;
    s.alb *= .70 + .6 * mac;
    vec3 dp = dFdx(P), dq = dFdy(P);
    vec2 du = dFdx(uv), dv = dFdy(uv);
    vec3 q1 = cross(dq, N), q2 = cross(N, dp);
    vec3 tt = q1 * du.x + q2 * dv.x, bt = q1 * du.y + q2 * dv.y;
    float iv = 1. / sqrt(max(max(dot(tt, tt), dot(bt, bt)), 1e-20));
    vec2 nn = (B.xy * 2. - 1.) * b.y * 1.5;
    s.N = normalize(N + (tt * nn.x + bt * nn.y) * iv);
    float grime = smoothstep(1.3, .1, P.y - (P.y > -.6 ? .0 : -3.7) + mac * .5) * (1. - abs(N.y));
    s.alb *= 1. - .5 * grime;
#else
    s.metal = 0.;
#endif
    return s;
}

Surf citySurface(vec3 P, vec3 Ng, vec2 uv, vec4 c, int m) {
    vec4 a = uMat[m * 3], b = uMat[m * 3 + 1], r3 = uMat[m * 3 + 2];
    vec3 N = normalize(Ng);
    int kind = int(a.x + .5);
    Surf s;
    s.N = N;
    s.wet = 0.;
    s.flag = 0.;
    s.emi = vec3(0.);
    s.metal = 0.;
    s.rough = .5;
    s.alb = vec3(.02);
    if (kind == 1) {
        if (r3.y > .5)
            farSurf(s, vec3(b.zw, r3.x), uv, c, P);
        else
            windowSurf(s, vec3(b.zw, r3.x), uv, c, P, N, r3.z > .5);
    } else if (kind == 2) {
        vec4 t = texture(tSign, vec3(uv, floor(c.r * 255. + .5)));
        s.emi = pow(t.rgb, vec3(2.2)) * c.a * 4. * 4.2 * flicker(floor(c.g * 255. + .5), c.b);
        s.alb = t.rgb * t.rgb * .08 + .01;
        s.rough = .22;
    } else if (kind == 3) {
        s.emi = adScreen(c, uv, P) * c.a * 3.1;
        s.rough = .25;
        s.alb = vec3(.012);
    } else if (kind == 4) {
        vec3 g = m == int(uGlowTint.w + .5) ? uGlowTint.rgb : c.rgb * c.rgb;
        s.emi = g * c.a * 13.;
        s.alb = c.rgb * c.rgb * .2;
        s.rough = .35;
    } else if (kind == 7) {
        vec4 t = texture(tSign, vec3(uv, floor(c.r * 255. + .5)));
        if (t.a < .5)
            discard;
        s.alb = t.rgb * t.rgb * 1.25;
        s.rough = .75;
    } else {
        vec3 tint = c.rgb * c.rgb;
        if (kind == 8)
            tint *= uTint.rgb;
        s = cityStd(a, b, r3, P, N, uv, tint, false);
        if (kind == 6) {
            float w = fbm2(P.xz * 3.1) + .35 * vnoise(P.xz * 17.);
            if (w > .78)
                discard;
            s.alb = tint * (.55 + .35 * vnoise(P.xz * 9.));
            s.rough = .55;
        }
        if (kind == 8 && a.w < .5)
            s.flag = .9;
    }
#ifndef LITE
    // 雨水：潮湿、积水、涟漪
    float ex = uMisc.y > .01 ? exposed(P + N * .06) : 0.;
    float w = uMisc.y * ex;
    if (w > .01 && kind != 1 && kind != 3 && kind != 2) {
        float up = smoothstep(.55, .95, N.y);
        float n = texture(tNoise, P.xz * .037).r * .62 + texture(tNoise, P.xz * .131 + .37).r * .38;
        float side = P.y < .1 && kind == 5 ? .10 * smoothstep(4.5, 6.9, abs(P.x)) * step(abs(P.x), 7.) : 0.;
        float pud = up * smoothstep(.505, .60, n + side + (kind == 5 ? .055 : .012)) * w;
        s.alb *= mix(1., .48, w * (.35 + .65 * up) * (1. - s.metal));
        s.rough = mix(s.rough, max(s.rough * .42, .12), w * (.45 + .55 * up));
        s.rough = mix(s.rough, .035, pud);
        float dist = length(P - uEye.xyz);
        vec3 rn = vec3(0, 1, 0);
        if (pud > .02 && dist < 22.)
            rn = normalize(mix(vec3(0, 1, 0), ripples(P.xz), smoothstep(22., 10., dist)));
        s.N = normalize(mix(s.N, rn, pud * .96));
        s.wet = up * w * mix(.45, 1., pud);
        if (up < .3) {
            float run = smoothstep(.62, .8, vnoise(vec2((P.x + P.z) * 9., P.y * .7 + TIME * .55)));
            s.rough = mix(s.rough, .10, run * w * .7);
        }
    } else if (N.y > .8 && s.rough < .5)
        s.wet = .22;
#endif
    return s;
}
