#ifdef CUT
in vec2 T;
flat in int M;
uniform sampler2DArray tHi, tLo;
uniform vec4 uCMat[128];
void main() {
    vec4 a = uCMat[M * 4], b = uCMat[M * 4 + 1];
    if (abs(a.w - 2.) < .5) {
        float x = b.z >= 1000. ? texture(tLo, vec3(T, b.z - 1000.)).a : texture(tHi, vec3(T, b.z)).a;
        if (x < .4)
            discard;
    }
}
#else
void main() {}
#endif
