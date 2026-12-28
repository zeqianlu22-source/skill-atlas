in vec3 P;
in vec3 N;
in vec2 T;
flat in int M;
in vec3 L;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec2 o3;
in vec4 C0;
in vec4 C1;
#include "charsurf.glsl"
void main() {
    Surf s = charSurface(P, N, T, L, M);
    o0 = vec4(sqrt(clamp(s.alb, 0., 1.)), s.flag);
    o1 = vec4(octEnc(s.N), s.rough, s.metal);
    o2 = vec4(s.emi, -1.);  // 负的湿度标记人物像素：抗锯齿改用 o3 里的运动矢量
    o3 = (C0.xy / C0.w - C1.xy / C1.w) * .5;
}
