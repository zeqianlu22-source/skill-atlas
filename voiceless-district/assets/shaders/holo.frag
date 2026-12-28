// 全息体：菲涅尔边缘 + 扫描线 + 错位抖动，加法混合
in vec3 P;
in vec3 N;
in vec2 T;
flat in int M;
in vec3 L;
layout(location = 0) out vec4 o0;
uniform sampler2DArray tHi, tLo;
uniform vec4 uCMat[128];
uniform vec4 uHolo;
uniform sampler2D tDepth;
void main() {
    vec2 suv = gl_FragCoord.xy * uRes.zw;
    float sd = texture(tDepth, suv).r;
    if (gl_FragCoord.z > sd + 1e-6)
        discard;
    vec4 a = uCMat[M * 4], b = uCMat[M * 4 + 1];
    vec4 x = b.z >= 1000. ? texture(tLo, vec3(T, b.z - 1000.)) : texture(tHi, vec3(T, max(b.z, 0.)));
    if (a.w > 1.5 && x.a < .4)
        discard;
    vec3 n = normalize(N), V = normalize(uEye.xyz - P);
    float f = pow(1. - abs(dot(n, V)), 1.6);
    float sc = .84 + .16 * sin(P.y * uHolo.w * 430. - TIME * 6.);
    float band = smoothstep(.10, 0., abs(fract(P.y * .35 / uHolo.w - TIME * .11) - .5));
    float l = luma(x.rgb * x.rgb) * luma(max(a.rgb, vec3(.25)));
    float gl = step(.985, hash11(floor(TIME * 14.)));
    float k =
        pow(clamp(dot(n, normalize(vec3(.35, .55, .75))) * .5 + .5, 0., 1.), 2.) * .8 + pow(clamp(dot(n, V), 0., 1.), 2.) * .35;
    vec3 c = uHolo.rgb * (.02 + f * .80 + (l * 2.3 + .03) * k * k * 1.1 + band * .20) * sc * (1. - .5 * gl);
    o0 = vec4(c, 1.);
}
