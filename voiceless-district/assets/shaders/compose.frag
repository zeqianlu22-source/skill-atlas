// 深度感知上采样体积雾并合成
in vec2 uv;
out vec4 o;
uniform sampler2D tHdr, tVol, tDepth;
void main() {
    vec2 sz = vec2(textureSize(tVol, 0));
    vec2 px = 1. / sz;
    float z = linDepth(texture(tDepth, uv).r);
    vec4 s = vec4(0.);
    float w = 0.;
    vec2 b = (floor(uv * sz - .5) + .5) * px;
    vec2 f = fract(uv * sz - .5);
    for (int y = 0; y < 2; y++)
        for (int x = 0; x < 2; x++) {
            vec2 q = b + vec2(x, y) * px;
            float bw = (x == 0 ? 1. - f.x : f.x) * (y == 0 ? 1. - f.y : f.y) + .02;
            float k = bw / (.05 * z + .02 + abs(linDepth(texture(tDepth, q).r) - z));
            s += texture(tVol, q) * k;
            w += k;
        }
    s /= w;
    o = vec4(texture(tHdr, uv).rgb * s.a + s.rgb, 1.);
}
