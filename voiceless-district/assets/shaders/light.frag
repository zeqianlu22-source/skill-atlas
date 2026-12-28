// 延迟光照：全局光照 + 冷色方向光 + 分块点光/聚光（含实时阴影）+ 反射探针 + 湿地镜面反射
in vec2 uv;
layout(location = 0) out vec4 o;
uniform sampler2D tG0, tG1, tG2, tDepth, tAO, tMirror, tLights, tNoise;
uniform usampler2D tTiles;
uniform sampler3D tGR, tGG, tGB, tFR, tFG, tFB;
uniform sampler2DShadow tMoonS, tMoonD, tSpotS, tSpotD;
uniform sampler2D tProbe;
uniform mat4 uSpotVP[6];
uniform vec4 uProbePos[48];
uniform vec4 uTile;
uniform vec4 uSkyA, uSkyB;
uniform int uPcf;
uniform vec4 uKey, uKeyCol;
uniform float uExpo;

float pcf(sampler2DShadow s, vec3 c, float r) {
    if (uPcf <= 1)
        return texture(s, c);
    vec2 px = r / vec2(textureSize(s, 0));
    float a = ign(gl_FragCoord.xy + 2.7 * mod(uMirror.z, 8.)) * 6.2832;
    mat2 m = mat2(cos(a), sin(a), -sin(a), cos(a));
    float t = 0.;
    const vec2 k[6] = vec2[](vec2(-.61, .08), vec2(.33, -.72), vec2(.78, .31), vec2(-.24, .82), vec2(-.45, -.71), vec2(.12, .11));
    for (int i = 0; i < uPcf; i++)
        t += texture(s, vec3(c.xy + m * k[i] * px, c.z));
    return t / float(uPcf);
}
float moonShadow(vec3 P, vec3 N) {
    vec4 h = uMoonVP * vec4(P + N * .10, 1.);
    vec3 c = h.xyz * .5 + .5;
    if (any(lessThan(c, vec3(0.))) || any(greaterThan(c, vec3(1.))))
        return 1.;
    c.z -= .0006;
    return min(pcf(tMoonS, c, 2.2), pcf(tMoonD, c, 2.2));
}
float spotShadow(int i, vec3 P, vec3 N, vec3 L) {
    vec4 h = uSpotVP[i] * vec4(P + N * .03 + L * .03, 1.);
    if (h.w <= 0.)
        return 1.;
    vec3 c = h.xyz / h.w * .5 + .5;
    if (any(lessThan(c.xy, vec2(.004))) || any(greaterThan(c.xy, vec2(.996))))
        return 1.;
    c.z -= .00035;
    c.xy = (c.xy + vec2(i % 3, i / 3)) * vec2(1. / 3., .5);
    return min(pcf(tSpotS, c, 2.0), pcf(tSpotD, c, 2.4));
}
vec3 F_S(vec3 f0, float c) {
    return f0 + (1. - f0) * pow(1. - c, 5.);
}
float D_G(float a2, float nh) {
    float d = nh * nh * (a2 - 1.) + 1.;
    return a2 / (PI * d * d);
}
float V_G(float a2, float nv, float nl) {
    return .5 / (nl * sqrt(nv * nv * (1. - a2) + a2) + nv * sqrt(nl * nl * (1. - a2) + a2) + 1e-4);
}
// 头发：沿发丝走向的双层高光（表面反射偏白，穿过发丝的一层带发色）+ 逆光透射
vec3 hairSpec(vec3 T, vec3 N, vec3 V, vec3 l, float rough, vec3 alb) {
    vec3 h = normalize(V + l);
    float st = clamp((rough - .30) / .34, 0., 1.);  // 单根发丝明暗
    float sh = (st - .53) * .30;
    float a = dot(normalize(T + N * (sh + .06)), h), b = dot(normalize(T + N * (sh - .14)), h);
    float s1 = pow(max(1. - a * a, 0.), 60.), s2 = pow(max(1. - b * b, 0.), 11.);
    float w = smoothstep(-.15, .45, dot(N, l));
    vec3 c = sqrt(max(alb, vec3(1e-4)));
    float back = pow(clamp(dot(-V, l) * .5 + .5, 0., 1.), 6.) * pow(1. - abs(dot(N, V)), 1.5);
    return w * (vec3(.055) * s1 + c * .15 * s2) * (.12 + 1.8 * st * st) + alb * back * .8;
}
vec3 envBRDF(vec3 f0, float r, float nv) {
    vec4 c0 = vec4(-1., -.0275, -.572, .022), c1 = vec4(1., .0425, 1.04, -.04);
    vec4 t = r * c0 + c1;
    float a = min(t.x * t.x, exp2(-9.28 * nv)) * t.x + t.y;
    vec2 ab = vec2(-1.04, 1.04) * a + t.zw;
    return f0 * ab.x + ab.y;
}
vec3 skyCol(vec3 d) {
    float h = clamp(d.y, 0., 1.);
    vec3 c = mix(uSkyA.rgb, uSkyB.rgb, pow(h, .55));
    vec2 q = d.xz / (abs(d.y) + .18);
    float cl = fbm2(q * 1.1 + vec2(TIME * .012, 0.));
    return c * (.62 + .9 * cl * cl);
}

uniform usampler2D tProbeIdx;
uniform vec4 uProbeGrid;
vec3 pTap(int i, vec2 e, float l) {
    float s = 128. / exp2(l);
    return textureLod(tProbe, (vec2(i % 8, i / 8) + (1. + e * (s - 2.)) / s) / vec2(8., 6.), l).rgb;
}
vec3 pLod(int i, vec3 r, float l) {
    vec2 e = octEnc(r) * .5 + .5;
    float a = floor(l);
    return mix(pTap(i, e, a), pTap(i, e, min(a + 1., 5.)), l - a);
}
vec3 probeRefl(vec3 P, vec3 R, float rough) {
    uvec4 k = texelFetch(tProbeIdx,
                         clamp(ivec2((P.xz - uProbeGrid.xy) / uProbeGrid.zw * vec2(textureSize(tProbeIdx, 0))), ivec2(0),
                               textureSize(tProbeIdx, 0) - 1),
                         0);
    int b0 = int(k.x), b1 = int(k.y);
    if (P.y < -.4) {
        b0 = int(k.z);
        b1 = b0;
    } else if (P.y > uProbePos[b0].w) {
        b0 = int(k.w);
        b1 = b0;
    }
    float l = clamp(rough * 5.6, 0., 5.);
    vec3 v0 = P - uProbePos[b0].xyz, v1 = P - uProbePos[b1].xyz;
    vec3 a = pLod(b0, normalize(v0 * .09 + R), l);
    if (b0 == b1)
        return a;
    float d0 = dot(v0, v0), d1 = dot(v1, v1);
    return mix(a, pLod(b1, normalize(v1 * .09 + R), l), d0 * d0 / (d0 * d0 + d1 * d1 + 1e-3));
}

void main() {
    float d = texture(tDepth, uv).r;
    vec3 P = posFromDepth(uv, d);
    vec3 V = uEye.xyz - P;
    float dist = length(V);
    V /= dist;
    if (d >= .999995) {
        o = vec4(skyCol(-V), 1.);
        return;
    }
    vec4 g0 = texture(tG0, uv), g1 = texture(tG1, uv), g2 = texture(tG2, uv);
    vec3 alb = g0.rgb * g0.rgb;
    float fl = g0.a;
    vec3 N = octDec(g1.xy);
    float rough = max(g1.z, .03), metal = g1.w;
    float wet = g2.a;
    bool teeth = fl > .08 && fl < .16, skin = fl > .2 && fl < .35, hair = fl > .42 && fl < .58, cloth = fl > .62 && fl < .78, coat = fl > .85;
    vec3 HT = vec3(0.);
    if (hair) {
        vec3 e = abs(N.y) < .9 ? vec3(0, 1, 0) : vec3(1, 0, 0), e1 = normalize(cross(e, N));
        HT = e1 * cos(metal * PI) + cross(N, e1) * sin(metal * PI);
        metal = 0.;
    }
    vec3 f0 = mix(vec3(skin ? .028 : .04), alb, metal);
    vec3 df = alb * (1. - metal);
    float nv = max(abs(dot(N, V)), .03);
    float a = rough * rough, a2 = max(a * a, 1e-5);
    vec2 ao = texture(tAO, uv).xy;
    vec3 L = g2.rgb;
    // 间接漫反射
    vec3 gi = giSample(tGR, tGG, tGB, P, N, .9);
    vec3 dif = gi;
    vec3 spec = vec3(0.);
    vec3 sss = vec3(0.);
    // 方向冷光（云层反照）
    float nm = max(dot(N, uMoonDir.xyz), 0.);
    if (nm > 0. && uMoonCol.a > 0.) {
        float s = moonShadow(P, N) * ao.y;
        vec3 H = normalize(V + uMoonDir.xyz);
        float nh = max(dot(N, H), 0.);
        dif += uMoonCol.rgb * nm * s / PI;
        spec += uMoonCol.rgb * nm * s * D_G(max(a2, .002), nh) * V_G(a2, nv, nm) * F_S(f0, max(dot(H, V), 0.));
    }
    // 局部光源
    ivec2 tc = ivec2(gl_FragCoord.xy / uTile.xy);
    int ox = tc.x * int(uTile.z);
    for (int k = 0; k < int(uTile.z); k++) {
        int i = int(texelFetch(tTiles, ivec2(ox + k, tc.y), 0).r);
        if (i == 255)
            break;
        vec4 l0 = texelFetch(tLights, ivec2(0, i), 0);
        vec3 v = l0.xyz - P;
        float r2 = dot(v, v);
        if (r2 > l0.w * l0.w)
            continue;
        vec4 l1 = texelFetch(tLights, ivec2(1, i), 0), l2 = texelFetch(tLights, ivec2(2, i), 0),
             l3 = texelFetch(tLights, ivec2(3, i), 0);
        float r = sqrt(r2);
        vec3 l = v / max(r, 1e-3);
        float q = r / l0.w;
        q *= q;
        q = clamp(1. - q * q, 0., 1.);
        float at = q * q / (r2 + .30);
        if (l1.w > .5) {
            float c = clamp((dot(-l, l2.xyz) - l2.w) * l3.x, 0., 1.);
            at *= c * c;
        } else if (l1.w < -.5)
            at *= .25 + .75 * clamp(dot(-l, l2.xyz) * 1.3 + .3, 0., 1.);
        if (at < 1e-4)
            continue;
        float ndl = dot(N, l);
        float nl = max(ndl, 0.);
        float w = skin    ? clamp((ndl + .42) / 1.42, 0., 1.)
                  : hair  ? clamp((ndl + .45) / 1.45, 0., 1.)
                  : cloth ? clamp((ndl + .12) / 1.12, 0., 1.)
                          : nl;
        if (w <= 0.)
            continue;
        int sh = int(l3.y);
        if (sh >= 0)
            at *= spotShadow(sh, P, N, l);
        if (r > 1.2 && dist < 14.)
            at *= mix(1., ao.y, .35);
        vec3 c = l1.rgb * at;
        dif += c * w / PI;
        if (skin)
            sss += c * vec3(.55, .14, .07) * (smoothstep(-.45, .10, ndl) - smoothstep(.0, .60, ndl)) / PI * .26;
        float sr = l3.z;
        float a2l = min(a2 + sr * sr / (4. * r2 + .1), 1.);
        vec3 H = normalize(V + l);
        float nh = max(dot(N, H), 0.), vh = max(dot(V, H), 0.);
        if (hair)
            spec += min(mix(vec3(luma(c)), c, .6) * hairSpec(HT, N, V, l, rough, alb), vec3(6.));
        else if (nl > 0.)
            spec += min(c * nl * D_G(a2l, nh) * V_G(a2l, nv, nl) * F_S(f0, vh) * (a2 / a2l > .5 ? 1. : sqrt(a2 / a2l) * 1.4),
                        vec3(12.));
        if (coat && nl > 0.)
            spec += c * nl * D_G(.004 + sr * sr * .02, nh) * V_G(.01, nv, nl) * F_S(vec3(.04), vh);
    }
    // 对话补光（跟随镜头的柔光箱）
    if (uKeyCol.a > 0.) {
        vec3 v = uKey.xyz - P;
        float r2 = dot(v, v);
        vec3 l = v / sqrt(r2);
        float w = clamp((dot(N, l) + .45) / 1.45, 0., 1.);
        float at = clamp(1. - r2 / (uKey.w * uKey.w), 0., 1.);
        dif += uKeyCol.rgb * w * at * at / PI;
        vec3 H = normalize(V + l);
        if (hair)
            spec += uKeyCol.rgb * at * at * hairSpec(HT, N, V, l, rough, alb);
        else if (dot(N, l) > 0.)
            spec += uKeyCol.rgb * at * at * dot(N, l) * D_G(max(a2, .03), max(dot(N, H), 0.)) * V_G(a2, nv, dot(N, l)) *
                    F_S(f0, max(dot(V, H), 0.));
        // 侧后方冷色轮廓光：把头发和肩线从背景里分离出来
        vec3 lr = normalize(vec3(0., .55, 0.) - V * .55 - normalize(cross(vec3(0., 1., 0.), V)) * .8);
        float rm = at * at * max(dot(N, lr) + .15, 0.) * ao.x;
        spec += uKeyCol.rgb * vec3(.55, .85, 1.35) * rm *
                (hair ? hairSpec(HT, N, V, lr, rough, alb) * 3. + sqrt(alb) * .10 * pow(1. - nv, 2.) : vec3(.14 * pow(1. - nv, 3.)));
    }
    // 镜面间接光
    vec3 R = reflect(-V, N);
    vec3 eb = envBRDF(f0, hair ? .75 : rough, nv);
    float occ = clamp(pow(nv + ao.x, 1. + rough * 2.) - 1. + ao.x, 0., 1.);
    vec3 er = giSample(tFR, tFG, tFB, P, R, 1.2) * 1.0;
    vec3 pr = er;
    if (rough < .72)
        pr = mix(probeRefl(P, R, rough), er, smoothstep(.40, .72, rough));
    float m = wet > .01 && N.y > .7 && abs(P.y - uMirror.x) < .45 ? 1. : 0.;
    if (m > 0.) {  // 平面反射：按 2.5m 估计命中距离把取样点投到镜面贴图
        float hd = 2.6;
        vec3 Rm = R;
        Rm.y = max(Rm.y, .02);
        vec3 Q = P + Rm * hd;
        Q.y = 2. * uMirror.x - Q.y;
        vec4 h = uVP * vec4(Q, 1.);
        vec2 mu = h.xy / h.w * .5 + .5;
        vec2 e = smoothstep(vec2(-.02), vec2(.06), mu) * smoothstep(vec2(-.02), vec2(.06), 1. - mu);
        vec4 mr = textureLod(tMirror, mu, clamp(rough * 9., 0., 5.));
        float spread = rough * .09;
        if (spread > .012) {
            mr = (mr * 2. + textureLod(tMirror, mu + vec2(0., spread), clamp(rough * 9., 0., 5.)) +
                  textureLod(tMirror, mu - vec2(0., spread * .6), clamp(rough * 9., 0., 5.))) /
                 4.;
        }
        pr = mix(pr, mr.rgb, e.x * e.y * smoothstep(.62, .40, rough));
        occ = 1.;
        eb = mix(eb, envBRDF(vec3(.045), min(rough, .25), nv) * 1.15, wet);
    }
    spec += pr * eb * occ * uFog.w;
    if (cloth)
        spec += dif * pow(1. - nv, 3.) * .10;
    if (coat)
        spec += probeRefl(P, R, .04) * F_S(vec3(.04), nv) * uFog.w;
    if (hair)
        spec += gi * pow(1. - nv, 2.) * .16 * sqrt(alb);
    if (teeth)
        ao.x = mix(ao.x, 1., .45);
    if (fl > .08)
        dif = mix(dif, vec3(luma(dif)) * vec3(1.04, 1., .97), teeth ? .6 : skin ? .42 : .15);  // 人物在单色霓虹下保留少量本色
    if (skin || hair) {
        float q = luma(dif) * PI * uExpo, k = skin ? .30 : .22;
        if (q > k) {
            float n = k + (q - k) / (1. + (q - k) * 2.);
            dif *= n / q;
            sss *= n / q;
        }
    }  // 软膝：强光下脸和浅色头发不过曝
    dif *= mix(1., ao.x, .92);
    vec3 multi = mix(vec3(ao.x), vec3(1.), alb * .5);
    L += df * (dif * PI * multi / max(ao.x, .2) * mix(ao.x, 1., .08) + sss * PI * (skin ? 1. : 0.)) + spec;
    o = vec4(min(L, vec3(80.)), 1.);
}
