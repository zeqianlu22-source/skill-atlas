// 公共定义：逐帧常量、噪声、法线编码、辐照度体积
layout(std140) uniform Frame {
    mat4 uV, uP, uVP, uIVP, uPrevVP, uMoonVP;
    vec4 uEye;      // xyz 相机位置, w 时间
    vec4 uRes;      // 宽 高 1/宽 1/高
    vec4 uMisc;     // 雨强, 湿润度, 近平面, 远平面
    vec4 uMoonDir;  // xyz 指向光源
    vec4 uMoonCol;
    vec4 uFog;  // 密度, 高度衰减, 光柱强度, 反射强度
    vec4 uGiLo;
    vec4 uGiSz;
    vec4 uHm;      // 高度图 原点xz 尺寸xz
    vec4 uMirror;  // 镜面高度, 是否镜像渲染, 帧号, 曝光补偿
    vec4 uWind;
};
#define TIME uEye.w
const float PI = 3.14159265;
float hash11(float p) {
    p = fract(p * .1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}
float hash12(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * .1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}
vec2 hash22(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.xx + q.yz) * q.zy);
}
vec3 hash32(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yzz) * q.zyx);
}
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3. - 2. * f);
    return mix(mix(hash12(i), hash12(i + vec2(1, 0)), f.x), mix(hash12(i + vec2(0, 1)), hash12(i + vec2(1, 1)), f.x), f.y);
}
float fbm2(vec2 p) {
    return vnoise(p) * .55 + vnoise(p * 2.13 + 7.1) * .28 + vnoise(p * 4.31 + 3.7) * .17;
}
float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(.06711056, .00583715))));
}
vec2 octEnc(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 s = vec2(n.x >= 0. ? 1. : -1., n.y >= 0. ? 1. : -1.);
    return n.z >= 0. ? n.xy : (1. - abs(n.yx)) * s;
}
vec3 octDec(vec2 e) {
    vec3 n = vec3(e, 1. - abs(e.x) - abs(e.y));
    float t = max(-n.z, 0.);
    n.x += n.x >= 0. ? -t : t;
    n.y += n.y >= 0. ? -t : t;
    return normalize(n);
}
vec3 posFromDepth(vec2 uv, float d) {
    vec4 h = uIVP * vec4(vec3(uv, d) * 2. - 1., 1.);
    return h.xyz / h.w;
}
float linDepth(float d) {
    float n = uMisc.z, f = uMisc.w;
    return 2. * n * f / (f + n - (d * 2. - 1.) * (f - n));
}
vec3 giSample(sampler3D r, sampler3D g, sampler3D b, vec3 P, vec3 N, float push) {
    vec3 u = (P + N * push - uGiLo.xyz) / uGiSz.xyz;
    vec4 n = vec4(1., N);
    return max(vec3(dot(texture(r, u), n), dot(texture(g, u), n), dot(texture(b, u), n)), 0.);
}
vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14), 0., 1.);
}
float luma(vec3 c) {
    return dot(c, vec3(.2126, .7152, .0722));
}
