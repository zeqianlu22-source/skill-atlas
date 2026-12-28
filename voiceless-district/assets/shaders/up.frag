in vec2 uv;
out vec4 o;
uniform sampler2D tSrc;
uniform vec2 uPx;
uniform float uK;
void main() {
    vec3 c = texture(tSrc, uv).rgb * 4.;
    for (int i = 0; i < 4; i++) {
        vec2 a = i == 0 ? vec2(1, 0) : i == 1 ? vec2(-1, 0) : i == 2 ? vec2(0, 1) : vec2(0, -1);
        vec2 b = i == 0 ? vec2(1, 1) : i == 1 ? vec2(-1, 1) : i == 2 ? vec2(1, -1) : vec2(-1, -1);
        c += texture(tSrc, uv + a * uPx).rgb * 2. + texture(tSrc, uv + b * uPx).rgb;
    }
    o = vec4(c / 16. * uK, 1.);
}
