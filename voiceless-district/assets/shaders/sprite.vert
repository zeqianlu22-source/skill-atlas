// 蒸汽/烟/光晕公告板：a=位置+尺寸, b=颜色+类型, c=旋转/年龄/透明/拉伸
in vec4 a;
in vec4 b;
in vec4 c;
out vec2 q;
out vec4 col;
out vec4 par;
out float vz;
void main() {
    vec2 k = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2. - 1.;
    float s = sin(c.x), t = cos(c.x);
    vec2 r = vec2(k.x * t - k.y * s, k.x * s + k.y * t) * a.w;
    r.y *= c.w;
    vec3 X = vec3(uV[0][0], uV[1][0], uV[2][0]), Y = vec3(uV[0][1], uV[1][1], uV[2][1]);
    vec3 P = a.xyz + X * r.x + Y * r.y;
    gl_Position = uVP * vec4(P, 1.);
    q = k;
    col = b;
    par = c;
    vz = -(uV * vec4(P, 1.)).z;
}
