in vec2 q;
in vec3 col;
out vec4 o;
uniform sampler2D tDepth;
void main() {
    float a = smoothstep(0., .5, q.y) * smoothstep(1., .7, q.y) * (1. - abs(q.x * 2. - 1.));
    if (gl_FragCoord.z > texture(tDepth, gl_FragCoord.xy * uRes.zw).r)
        discard;
    o = vec4(col * a, 0.);
}
