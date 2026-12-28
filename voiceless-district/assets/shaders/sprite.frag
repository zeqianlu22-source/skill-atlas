in vec2 q;
in vec4 col;
in vec4 par;
in float vz;
out vec4 o;
uniform sampler2D tDepth, tNoise;
void main() {
    float z = linDepth(texture(tDepth, gl_FragCoord.xy * uRes.zw).r);
    float r = length(q);
    if (r > 1.)
        discard;
    int k = int(col.a + .5);
    if (k == 0) {
        float n = texture(tNoise, q * .16 + par.y * .13 + par.x * .07).r * .65 + texture(tNoise, q * .41 - par.y * .19).r * .35;
        float a = smoothstep(1., .15, r) * smoothstep(.36, .80, n + .22 * (1. - r));
        a *= clamp((z - vz) * 1.6, 0., 1.) * smoothstep(.3, 1.4, vz) * par.z;
        o = vec4(col.rgb * a, a * .55);
    } else if (k == 1) {
        float a = pow(1. - r, 2.6) * .6 + .4 * pow(max(1. - r * 2.6, 0.), 2.);
        a += pow(max(1. - abs(q.y) * 22., 0.), 2.) * pow(1. - r, 2.) * .5;
        a *= clamp((z - vz) * 3. + .8, 0., 1.) * par.z;
        o = vec4(col.rgb * a, 0.);
    } else {
        float a = smoothstep(1., .2, r) * par.z * clamp((z - vz) * 30. + .5, 0., 1.);
        o = vec4(col.rgb * a, 0.);
    }
}
