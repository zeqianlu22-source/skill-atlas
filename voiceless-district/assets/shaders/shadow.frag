#ifdef CUT
in vec2 T;
flat in int M;
#include "chartex.glsl"
uniform vec4 uCMat[128];
void main() {
    vec4 a = uCMat[M * 4], b = uCMat[M * 4 + 1];
    if (abs(a.w - 2.) < .5) {
        if (charTex(T, b.z).a < .4)
            discard;
    }
}
#else
void main() {}
#endif
