// 骨骼蒙皮 + 面部形变
in vec3 in_p;
in vec3 in_n;
in vec2 in_t;
in uvec4 in_b;
in vec4 in_w;
in uint in_m;
uniform mat4 uProjView;
uniform sampler2D tBones;
uniform sampler2D tMorph;
uniform int uInst;
uniform int uNFace;
uniform float uMorph[10];
uniform vec3 uPlo, uPsz;
uniform vec4 uUv;
uniform float uMScale;
uniform vec4 uRoot;
#ifdef VEL
uniform sampler2D tBones0;
uniform float uMorph0[10];
uniform vec4 uRoot0;
uniform mat4 uVP0;
out vec4 C0;
out vec4 C1;
#endif
out vec3 P;
out vec3 N;
out vec2 T;
flat out int M;
out vec3 L;
mat4x3 bone(sampler2D s, uint i) {
    int x = int(i) * 3;
    vec4 a = texelFetch(s, ivec2(x, uInst), 0), b = texelFetch(s, ivec2(x + 1, uInst), 0),
         c = texelFetch(s, ivec2(x + 2, uInst), 0);
    return mat4x3(vec3(a.x, b.x, c.x), vec3(a.y, b.y, c.y), vec3(a.z, b.z, c.z), vec3(a.w, b.w, c.w));
}
mat4x3 skin(sampler2D s) {
    mat4x3 B = bone(s, in_b.x) * in_w.x;
    if (in_w.y > 0.)
        B += bone(s, in_b.y) * in_w.y;
    if (in_w.z > 0.)
        B += bone(s, in_b.z) * in_w.z;
    if (in_w.w > 0.)
        B += bone(s, in_b.w) * in_w.w;
    return B;
}
void main() {
    vec3 p = in_p * uPsz + uPlo;
    T = in_t * uUv.zw + uUv.xy;
    M = int(in_m);
    L = p;
#ifdef VEL
    vec3 q = p;
#endif
    if (gl_VertexID < uNFace) {
        int w = textureSize(tMorph, 0).x;
        int rows = (uNFace + w - 1) / w;
        for (int k = 0; k < 10; k++)
#ifdef VEL
            if (abs(uMorph[k]) + abs(uMorph0[k]) > .004) {
                vec3 d = texelFetch(tMorph, ivec2(gl_VertexID % w, gl_VertexID / w + k * rows), 0).xyz * uMScale;
                p += d * uMorph[k];
                q += d * uMorph0[k];
            }
#else
            if (abs(uMorph[k]) > .004)
                p += texelFetch(tMorph, ivec2(gl_VertexID % w, gl_VertexID / w + k * rows), 0).xyz * uMScale * uMorph[k];
#endif
    }
    mat4x3 B = skin(tBones);
    P = B * vec4(p, 1.) + uRoot.xyz;
    N = mat3(B) * in_n;
    gl_Position = uProjView * vec4(P, 1.);
#ifdef VEL
    C1 = uVP0 * vec4(P, 1.);
    C0 = uPrevVP * vec4(skin(tBones0) * vec4(q, 1.) + uRoot0.xyz, 1.);
#endif
#ifndef SHADOW
    gl_ClipDistance[0] = uMirror.y > .5 ? P.y - uMirror.x + .01 : 1.;
#endif
}
