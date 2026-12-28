// 景深：第 0 遍黄金角散景，第 1 遍小半径填充去噪；中心深度取邻域最近值，避免人物轮廓出现亮点
in vec2 uv;
out vec4 o;
uniform sampler2D tHdr, tDepth;
uniform vec4 uDof;
uniform float uPass;  // uDof：焦距, 清晰范围, 最大半径(px@1080), 强度
float coc(float z) {
    return clamp((abs(z - uDof.x) - uDof.y) / (uDof.x * .9 + 1.2), 0., 1.) * uDof.w;
}
void main() {
    float d0 = texture(tDepth, uv).r, d = d0;
    for (int i = 0; i < 4; i++)
        d = min(d, texture(tDepth, uv + (vec2(i & 1, i >> 1) * 2. - 1.) * uRes.zw).r);
    float z = linDepth(d), c0 = coc(z);
    vec3 s = texture(tHdr, uv).rgb, s0 = s;
    float keep = 0.;
    if (c0 < .02) {
        z = linDepth(d0);
        c0 = coc(z);
        if (c0 < .02) {
            o = vec4(s, 1.);
            return;
        }
        keep = .5;
    }  // 轮廓像素：一半保留抗锯齿结果，一半取背景散景
    float w = 1.;
    float R = uDof.z * uRes.y / 1080. * (uPass > .5 ? .20 * c0 : 1.);
    int N = uPass > .5 ? 9 : 28;
    s = min(s, vec3(9.));
    float j = uPass > .5 ? 0. : ign(gl_FragCoord.xy) * 6.28;
    for (int i = 1; i < N; i++) {
        float r = sqrt(float(i) / float(N)), a = float(i) * 2.39996 + j;
        vec2 q = uv + vec2(cos(a), sin(a)) * r * R * uRes.zw;
        float zq = linDepth(texture(tDepth, q).r);
        float c = zq > z - .25 ? min(coc(zq), c0 * 1.2) : coc(zq);
        float k = uPass > .5 ? step(.02, c) : smoothstep(r - .12, r + .04, c);
        vec3 t = min(texture(tHdr, q).rgb, vec3(9.));
        if (uPass < .5)
            k *= 1. + .35 * luma(t);
        s += t * k;
        w += k;
    }
    o = vec4(mix(s / w, s0, keep), 1.);
}
