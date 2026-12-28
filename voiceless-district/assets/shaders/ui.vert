// 界面批渲染：每个实例一个四边形
in vec4 iRect;
in vec4 iUv;
in vec4 iA;
in vec4 iB;
in vec4 iP;
in vec4 iM;
uniform vec4 uScreen;
out vec2 q;
out vec2 px;
flat out vec2 sz;
out vec2 uv;
flat out vec4 cA;
flat out vec4 cB;
flat out vec4 P;
flat out vec4 M;
void main() {
    vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    q = c;
    sz = iRect.zw;
    uv = mix(iUv.xy, iUv.zw, c);
    vec2 l = (c - .5) * sz;
    float s = sin(iM.y), t = cos(iM.y);
    l = vec2(l.x * t - l.y * s, l.x * s + l.y * t);
    px = iRect.xy + sz * .5 + l;
    cA = iA;
    cB = iB;
    P = iP;
    M = iM;
    gl_Position = vec4(px.x * uScreen.x * 2. - 1., 1. - px.y * uScreen.y * 2., 0., 1.);
}
