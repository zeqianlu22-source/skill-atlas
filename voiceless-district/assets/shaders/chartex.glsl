// 人物贴图取样：图层号按类别分段（0 衣物 1024、1000 杂项 512、2000 脸部、3000 发丝）
uniform sampler2DArray tHi, tLo, tFace, tHair;
vec4 charTex(vec2 uv, float l) {
    if (l >= 3000.) {
        vec2 h = texture(tHair, vec3(uv, l - 3000.)).rg;
        return vec4(h.rrr, h.g);
    }
    return l >= 2000. ? texture(tFace, vec3(uv, l - 2000.)) : l >= 1000. ? texture(tLo, vec3(uv, l - 1000.)) : texture(tHi, vec3(uv, l));
}
