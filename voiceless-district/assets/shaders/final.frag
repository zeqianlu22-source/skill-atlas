// 曝光、Bloom 合成、ACES、电影调色、镜头水滴、暗角、颗粒、锐化
in vec2 uv;
out vec4 o;
uniform sampler2D tHdr, tBloom, tNoise;
uniform vec4 uExp;
uniform vec4 uFx;
uniform vec4 uFade;
uniform vec4 uGrade;
uniform vec3 uWB;
vec3 src(vec2 p) {
    return texture(tHdr, p).rgb;
}
void main() {
    vec2 c = uv - .5;
    vec2 q = uv;
    float gl = uFx.w;
    if (gl > .001) {
        float ln = floor(uv.y * 42.);
        q.x += (hash12(vec2(ln, floor(TIME * 24.))) - .5) * .05 * gl * step(.6, hash12(vec2(ln * 1.7, floor(TIME * 17.))));
    }
    vec2 px = 1. / vec2(textureSize(tHdr, 0));
    float ca = uFx.x * dot(c, c);
    vec3 h;
    h.r = src(q - c * ca).r;
    h.g = src(q).g;
    h.b = src(q + c * ca).b;
    vec3 n4 = (src(q + vec2(px.x, 0)) + src(q - vec2(px.x, 0)) + src(q + vec2(0, px.y)) + src(q - vec2(0, px.y))) * .25;
    vec3 a = h / (1. + luma(h)), b = n4 / (1. + luma(n4));
    a = max(a + (a - b) * uGrade.w, 0.);
    h = a / max(1. - luma(a), .02);
    vec3 bl = texture(tBloom, q).rgb;
    h = h * (1. - uFx.y * .35) + bl * uFx.y;
    h *= uWB * uExp.x * mix(1., 1. - dot(c, c) * 1.25, uFx.z);
    vec3 t = aces(h * .92);
    float l = luma(t);
    t = mix(vec3(l), t, uGrade.x);
    t += (1. - smoothstep(0., .45, l)) * vec3(-.004, .006, .016) * uGrade.y +
         smoothstep(.45, 1., l) * vec3(.018, .004, -.010) * uGrade.y;
    t = mix(t, t * t * (3. - 2. * t), uGrade.z);
    t = pow(max(t, 0.), vec3(1. / 2.2));
    t += (hash12(gl_FragCoord.xy + fract(TIME) * 311.) - .5) * .018 * (1. - .6 * l);
    t = mix(t, uFade.rgb, uFade.a);
    o = vec4(t, 1.);
}
