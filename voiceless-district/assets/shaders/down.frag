// Bloom / 反射模糊链 降采样；uThr.x>0 时带柔和阈值
in vec2 uv;
out vec4 o;
uniform sampler2D tSrc;
uniform vec4 uThr;
uniform vec2 uPx;
uniform float uLod;
#define S(x, y) textureLod(tSrc, uv + vec2(x, y) * uPx, uLod)
void main() {
    vec4 c = S(0, 0) * .125 + (S(-1, -1) + S(1, -1) + S(-1, 1) + S(1, 1)) * .125 +
             (S(-2, 0) + S(2, 0) + S(0, -2) + S(0, 2)) * .0625 + (S(-2, -2) + S(2, -2) + S(-2, 2) + S(2, 2)) * .03125;
    if (uThr.x > 0.) {
        float l = max(c.r, max(c.g, c.b));
        c.rgb *= smoothstep(uThr.x * .4, uThr.x * 2., l);
        c.rgb = min(c.rgb, vec3(uThr.y));
    }
    o = c;
}
