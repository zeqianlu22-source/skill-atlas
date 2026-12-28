in vec2 q;
in vec3 col;
in float age;
out vec4 o;
uniform sampler2D tDepth;
void main() {
    if (gl_FragCoord.z > texture(tDepth, gl_FragCoord.xy * uRes.zw).r)
        discard;
    float x = q.x * 2. - 1.;
    float arc = abs(length(vec2(x, q.y * 1.25)) - (.35 + .55 * age));
    float a = smoothstep(.16, .0, arc) * (1. - age) * step(.02, q.y) * (.55 + .45 * sin(x * 19.));
    o = vec4(col * a, 0.);
}
