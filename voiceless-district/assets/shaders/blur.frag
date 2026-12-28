// 深度感知 4x4 模糊（AO）
in vec2 uv;
out vec4 o;
uniform sampler2D tSrc, tDepth;
void main() {
    vec2 px = 1. / vec2(textureSize(tSrc, 0));
    float z = linDepth(texture(tDepth, uv).r);
    vec4 s = vec4(0.);
    float w = 0.;
    for (int y = -2; y < 2; y++)
        for (int x = -2; x < 2; x++) {
            vec2 q = uv + (vec2(x, y) + .5) * px;
            float k = 1. / (.03 * z + abs(linDepth(texture(tDepth, q).r) - z));
            s += texture(tSrc, q) * k;
            w += k;
        }
    o = s / w;
}
