in vec3 P;
in vec3 N;
in vec2 T;
in vec4 C;
flat in int M;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
#include "surface.glsl"
void main() {
    Surf s = citySurface(P, N, T, C, M);
    o0 = vec4(sqrt(clamp(s.alb, 0., 1.)), s.flag);
    o1 = vec4(octEnc(s.N), s.rough, s.metal);
    o2 = vec4(min(s.emi, vec3(60.)), s.wet);
}
