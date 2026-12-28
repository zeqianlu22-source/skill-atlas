// 镜像/反射探针用的简化前向着色：反照率 × 完整辐照度 + 自发光
in vec3 P;
in vec3 N;
in vec2 T;
in vec4 C;
flat in int M;
layout(location = 0) out vec4 o0;
#define LITE
#include "surface.glsl"
uniform sampler3D tFR, tFG, tFB;
void main() {
    Surf s = citySurface(P, N, T, C, M);
    vec3 L = s.alb * giSample(tFR, tFG, tFB, P, normalize(N), 1.) * PI + s.emi;
    float d = length(P - uEye.xyz);
    vec3 fog = giSample(tFR, tFG, tFB, P, vec3(0), 0.) * .9 + vec3(.010, .013, .022);
    L = mix(fog, L, exp(-d * uFog.x * 1.2));
    o0 = vec4(min(L, vec3(40.)), d);
}
