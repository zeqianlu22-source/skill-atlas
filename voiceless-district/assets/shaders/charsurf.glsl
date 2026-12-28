#include "chartex.glsl"
uniform sampler2DArray tNr, tFaceN, tFlow;
uniform sampler2D tStrand;
uniform float uDither;
uniform vec4 uCMat[128];
uniform float uCharWet;
uniform sampler2D tNoise;
struct Surf {
    vec3 alb;
    float rough;
    float metal;
    vec3 N;
    vec3 emi;
    float wet;
    float flag;
};
Surf charSurface(vec3 P, vec3 Ng, vec2 uv, vec3 Lp, int m) {
    vec4 a = uCMat[m * 4], b = uCMat[m * 4 + 1], c = uCMat[m * 4 + 2], d = uCMat[m * 4 + 3];
    vec4 x = vec4(1.);
    if (b.z >= 0.)
        x = charTex(uv, b.z);
    int k = int(a.w + .5);
    Surf s;
    s.wet = 0.;
    s.emi = vec3(0.);
    if (k == 2) {  // 发丝边缘：放大时按像素宽度收紧，再用抖动交给 TAA 还原成半透明
        float al = uDither > 0. ? clamp((x.a - .45) / max(fwidth(x.a), .22) + .5, 0., 1.) : step(.42, x.a);
        if (al <= (uDither > 0. ? ign(gl_FragCoord.xy + 5.588 * mod(uMirror.z, 16.)) * .96 + .02 : .5))
            discard;
    }
    if ((k == 3 || k == 6 || k == 7) && x.a < .3)
        discard;
    vec3 n = normalize(Ng), V = normalize(uEye.xyz - P);
    if (!gl_FrontFacing && dot(n, V) < 0.)
        n = -n;
    s.alb = x.rgb * x.rgb * a.rgb;
    s.rough = b.x;
    s.metal = b.y;
    s.flag = k == 1 ? .25 : k == 2 ? .5 : k == 0 ? .7 : 0.;
    s.N = n;
#ifndef LITE
    vec3 dp = dFdx(P), dq = dFdy(P);
    vec2 du = dFdx(uv), dv = dFdy(uv);
    vec3 q1 = cross(dq, n), q2 = cross(n, dp);
    vec3 t = q1 * du.x + q2 * dv.x, bt = q1 * du.y + q2 * dv.y;
    float iv = 1. / sqrt(max(max(dot(t, t), dot(bt, bt)), 1e-20));
    vec2 nm = vec2(0.);
    if (b.w >= 0.)
        nm += texture(tNr, vec3(uv, b.w)).xy * 2. - 1.;
    if (c.w >= 0.)
        nm += (texture(tNr, vec3(uv * d.x, c.w)).xy * 2. - 1.) * .55;
    bool face = b.z >= 2000. && b.z < 3000.;
    if (face)
        nm += (texture(tFaceN, vec3(uv, d.y)).xy * 2. - 1.) * 1.15;
    else if (k == 1)
        nm += (texture(tNoise, uv * 9.).rg - .5) * .10;
    if (k == 2 && b.z >= 3000.) {
        vec2 f = texture(tFlow, vec3(uv, b.z - 3000.)).rg * 2. - 1.;
        float an = .5 * atan(f.y, f.x);
        vec3 T = normalize((t * cos(an) - bt * sin(an)) * iv + 1e-6);  // 发丝走向
        // 细丝层：走向量化成 12 个方向各取一次直丝纹理再混合，特写放大时发丝仍然分明
        float ab = fract(an / PI + 1.) * 12., ai = floor(ab);
        float aw = smoothstep(.2, .8, ab - ai);
        vec2 d0 = vec2(cos(ai * PI / 12.), -sin(ai * PI / 12.)), d1 = vec2(cos((ai + 1.) * PI / 12.), -sin((ai + 1.) * PI / 12.));
        if (ai > 10.5)
            d1 = vec2(1., 0.);
        vec2 c0 = vec2(dot(uv, vec2(-d0.y, d0.x)), dot(uv, d0)), c1 = vec2(dot(uv, vec2(-d1.y, d1.x)), dot(uv, d1));
        float fs = mix(texture(tStrand, c0 * vec2(7., 2.)).r, texture(tStrand, c1 * vec2(7., 2.)).r, aw) - .5;
        float v = clamp(x.r + fs * 1.1, .05, 1.);
        float vd = mix(v, .78, .75 * smoothstep(.10, .50, luma(a.rgb)));  // 浅色头发的漫反射反差要小，否则像画上去的条纹
        s.alb = vd * vd * a.rgb;
        s.N = normalize(n + cross(n, T) * ((x.r - .55) * .22 + fs * .5));
        s.rough = clamp(.30 + .34 * v, .2, .8);
        vec3 q = octDec(octEnc(s.N)), e = abs(q.y) < .9 ? vec3(0, 1, 0) : vec3(1, 0, 0);
        vec3 e1 = normalize(cross(e, q));
        s.metal = fract(atan(dot(T, cross(q, e1)), dot(T, e1)) / PI + 1.);  // 以半周为周期编码走向
    } else
        s.N = normalize(n + (t * nm.x + bt * nm.y) * iv);
    if (k == 1)
        s.rough = clamp((face ? x.a : b.x + (texture(tNoise, uv * 5.).r - .5) * .18) - .10 * uCharWet, .16, .8);
    if (k == 3 || k == 6)  // 上眼睑在眼球上的遮蔽
        s.alb *= mix(1., .38, smoothstep(.10, .55, n.y));
    if (k == 0 || k == 5)
        s.rough = mix(s.rough, s.rough * .62, uCharWet * smoothstep(-.2, .7, n.y + .35));
    if (k == 0)
        s.alb *= mix(1., .72, uCharWet * smoothstep(0., .8, n.y + .3));
#endif
    if (k == 4) {
        s.emi = c.rgb * .62;
        s.alb *= .1;
    }
    if (k == 6)
        s.emi = c.rgb * smoothstep(.6, 1., x.r) * .55;
    if (k == 0)
        s.emi = c.rgb * x.a * .42;
    if (k == 1)
        s.emi = c.rgb * smoothstep(.62, .7, sin(Lp.y * 92. + sin(Lp.x * 70. + Lp.z * 50.) * 2.2) * .5 + .5) * .12 *
                step(.01, c.r + c.g + c.b);
    if (k == 2)
        s.emi = c.rgb * x.r * .35;
    if (k == 7) {
        s.flag = .12;
        if (b.z >= 0.)
            s.alb = mix(s.alb, vec3(.38, .36, .32), .6 * smoothstep(.62, .80, x.g / max(x.r, .01)));  // 贴图里牙缝太深；偏红的是舌头和牙龈，不动
    }
    if (k == 3) {
        s.rough = .05;
    }
    return s;
}
