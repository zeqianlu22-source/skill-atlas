in vec3 P;
in vec3 N;
in vec2 T;
flat in int M;
in vec3 L;
layout(location = 0) out vec4 o0;
#define LITE
#include "charsurf.glsl"
uniform sampler3D tFR, tFG, tFB;
void main() {
    Surf s = charSurface(P, N, T, L, M);
    o0 = vec4(s.alb * giSample(tFR, tFG, tFB, P, normalize(N), .3) * PI + s.emi, length(P - uEye.xyz));
}
