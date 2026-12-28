in vec3 a;
in vec4 c;
out vec4 col;
void main() {
    gl_Position = uVP * vec4(a, 1.);
    col = c;
}
