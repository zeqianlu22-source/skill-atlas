// 地面水花：落点取自高度图表面
uniform sampler2D tHeight;
uniform sampler3D tFR, tFG, tFB;
out vec2 q;
out vec3 col;
out float age;
void main() {
    float id = float(gl_InstanceID);
    float per = .34 + .2 * hash11(id * 1.7);
    float k = floor(TIME / per + hash11(id) * 9.);
    age = fract(TIME / per + hash11(id) * 9.);
    vec2 h = hash22(vec2(id, k));
    vec2 fw = -vec2(uV[0][2], uV[2][2]);
    vec2 c0 = uEye.xz + normalize(fw + 1e-4) * 7.;
    vec2 p = c0 + (h - .5) * 22.;
    float y = texture(tHeight, (p - uHm.xy) / uHm.zw).r;
    vec3 P = vec3(p.x, y + .01, p.y);
    vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    float s = (.035 + .05 * hash11(id * 3.1 + k)) * (.5 + age);
    vec3 r = vec3(uV[0][0], uV[1][0], uV[2][0]);
    P += r * (c.x * 2. - 1.) * s + vec3(0, 1, 0) * c.y * s * 1.3;
    float d = length(P - uEye.xyz);
    gl_Position = y > uEye.y + 1. || y < -5. ? vec4(2., 2., 2., 1.) : uVP * vec4(P, 1.);
    q = c;
    vec3 g = (P + vec3(0, .6, 0) - uGiLo.xyz) / uGiSz.xyz;
    col = (vec3(texture(tFR, g).r, texture(tFG, g).r, texture(tFB, g).r) + .012) * smoothstep(18., 6., d) * 1.5 * uMisc.x;
}
