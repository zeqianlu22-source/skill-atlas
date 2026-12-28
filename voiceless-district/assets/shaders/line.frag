in vec4 col;
out vec4 o;
uniform sampler2D tDepth;
void main() {
    if (gl_FragCoord.z > texture(tDepth, gl_FragCoord.xy * uRes.zw).r)
        discard;
    o = vec4(col.rgb * col.a, 0.);
}
