in vec3 in_p;
in vec3 in_n;
in uint in_m;
in vec2 in_t;
in vec4 in_c;
uniform mat4 uModel;
uniform mat4 uProjView;
uniform vec4 uSnapClip;
out vec3 P;
out vec3 N;
out vec2 T;
out vec4 C;
flat out int M;
uniform vec4 uMat[120];
void main() {
    vec4 w = uModel * vec4(in_p, 1.);
    P = w.xyz;
    N = mat3(uModel) * in_n;
    T = in_t;
    C = in_c;
    M = int(in_m);
    gl_Position = uProjView * w;
#ifndef SHADOW
    if (uMirror.y > .5)
        gl_ClipDistance[0] = P.y - uMirror.x + .02;
    else
        gl_ClipDistance[0] = 1.;
    float k = uMat[M * 3].x;
    if (k == 6. || k == 7.)
        gl_Position.z -= .00012 * gl_Position.w * (k == 6. ? 1. : .5);  // 贴花防闪烁
#endif
}
