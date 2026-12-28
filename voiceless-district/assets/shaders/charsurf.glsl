uniform sampler2DArray tHi, tLo, tNr;
uniform vec4 uCMat[128];
uniform float uCharWet;
uniform sampler2D tNoise;
struct Surf {
    vec3 alb;
    float rough;
    float metal;
    vec3 N;
    vec3 emi;
    float wet;
    float flag;
};
Surf charSurface(vec3 P, vec3 Ng, vec2 uv, vec3 Lp, int m) {
    vec4 a = uCMat[m * 4], b = uCMat[m * 4 + 1], c = uCMat[m * 4 + 2], d = uCMat[m * 4 + 3];
    vec4 x = vec4(1.);
    if (b.z >= 0.)
        x = b.z >= 1000. ? texture(tLo, vec3(uv, b.z - 1000.)) : texture(tHi, vec3(uv, b.z));
    int k = int(a.w + .5);
    Surf s;
    s.wet = 0.;
    s.emi = vec3(0.);
    if (k == 2 && x.a < .42)
        discard;
    if ((k == 3 || k == 6 || k == 7) && x.a < .3)
        discard;
    vec3 n = normalize(Ng), V = normalize(uEye.xyz - P);
    if (!gl_FrontFacing && dot(n, V) < 0.)
        n = -n;
    s.alb = x.rgb * x.rgb * a.rgb;
    s.rough = b.x;
    s.metal = b.y;
    s.flag = k == 1 ? .25 : k == 2 ? .5 : k == 0 ? .7 : 0.;
    s.N = n;
#ifndef LITE
    vec3 dp = dFdx(P), dq = dFdy(P);
    vec2 du = dFdx(uv), dv = dFdy(uv);
    vec3 q1 = cross(dq, n), q2 = cross(n, dp);
    vec3 t = q1 * du.x + q2 * dv.x, bt = q1 * du.y + q2 * dv.y;
    float iv = 1. / sqrt(max(max(dot(t, t), dot(bt, bt)), 1e-20));
    vec2 nm = vec2(0.);
    if (b.w >= 0.)
        nm += texture(tNr, vec3(uv, b.w)).xy * 2. - 1.;
    if (c.w >= 0.)
        nm += (texture(tNr, vec3(uv * d.x, c.w)).xy * 2. - 1.) * .55;
    if (k == 1)
        nm += (texture(tNoise, uv * 9.).rg - .5) * .10;
    if (k == 2) {
        float st = texture(tNoise, vec2(uv.x * 24., uv.y * .6)).r - .5;
        nm.x += st * .9;
        s.rough = .34 + .2 * x.r;
    }
    s.N = normalize(n + (t * nm.x + bt * nm.y) * iv);
    if (k == 1) {
        s.rough = clamp(b.x - .10 * uCharWet + (texture(tNoise, uv * 5.).r - .5) * .18, .16, .8);
    }
    if (k == 0 || k == 5)
        s.rough = mix(s.rough, s.rough * .62, uCharWet * smoothstep(-.2, .7, n.y + .35));
    if (k == 0)
        s.alb *= mix(1., .72, uCharWet * smoothstep(0., .8, n.y + .3));
#endif
    if (k == 4) {
        s.emi = c.rgb * .62;
        s.alb *= .1;
    }
    if (k == 6)
        s.emi = c.rgb * smoothstep(.6, 1., x.r) * .55;
    if (k == 0)
        s.emi = c.rgb * x.a * .42;
    if (k == 1)
        s.emi = c.rgb * smoothstep(.62, .7, sin(Lp.y * 92. + sin(Lp.x * 70. + Lp.z * 50.) * 2.2) * .5 + .5) * .12 *
                step(.01, c.r + c.g + c.b);
    if (k == 2)
        s.emi = c.rgb * x.r * .35;
    if (k == 7)
        s.flag = 0.;
    if (k == 3) {
        s.rough = .05;
    }
    return s;
}
