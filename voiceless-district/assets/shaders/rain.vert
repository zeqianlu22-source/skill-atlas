// 无状态 GPU 雨丝：以相机为中心的循环盒，高度图剔除屋檐下的雨
uniform float uCount;
uniform sampler2D tHeight;
uniform sampler3D tFR, tFG, tFB;
out vec2 q;
out vec3 col;
void main() {
    float id = float(gl_InstanceID);
    vec3 h = hash32(vec2(id, id * .371));
    vec3 box = vec3(26., 15., 26.);
    float sp = 11. + 4. * h.y;
    vec3 p = vec3(h.x, h.y, h.z) * box;
    float cyc = fract(id * .61803);
    p.y -= TIME * sp;
    vec3 w = vec3(uWind.x, 0., uWind.y) * 1.4;
    p.xz += w.xz * TIME;
    vec3 b0 = uEye.xyz - box * .5;
    p = b0 + mod(p - b0, box);
    vec2 u = (p.xz - uHm.xy) / uHm.zw;
    float roof = texture(tHeight, u).r;
    vec3 vel = normalize(vec3(w.x, -sp, w.z));
    float len = .34 + .22 * h.x;
    int v = gl_VertexID;
    vec2 c = vec2(v & 1, v >> 1);
    vec3 vd = normalize(p - uEye.xyz);
    vec3 side = normalize(cross(vel, vd));
    float dist = length(p - uEye.xyz);
    float wid = max(.0024, dist * .00062);
    vec3 P = p + vel * len * (c.y - .5) + side * wid * (c.x * 2. - 1.);
    gl_Position = uVP * vec4(P, 1.);
    if (p.y < roof || dist < .7 || uCount < .5)
        gl_Position = vec4(2., 2., 2., 1.);
    q = c;
    vec3 g = (p - uGiLo.xyz) / uGiSz.xyz;
    col = (vec3(texture(tFR, g).r, texture(tFG, g).r, texture(tFB, g).r) * .95 + vec3(.012, .016, .024)) *
          smoothstep(14., 8., dist) * smoothstep(.7, 1.6, dist) * 1.5;
}
