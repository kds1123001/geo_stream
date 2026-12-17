# gl_viewer.py
import math
import numpy as np
import glfw
from OpenGL.GL import *

from bridge import encode_tile_c, decode_tile_c, morton3d, stream_append_tile
from lidar_feed import points_to_regular_grid

TERRAIN_VERT = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;
layout (location = 2) in vec3 aNormal;
layout (location = 3) in vec2 aMeta; // x = waterMask, y = cavity/ao

uniform mat4 uMVP;
uniform mat4 uModel;

out vec3 vColor;
out vec3 vNormal;
out vec3 vWorldPos;
out vec2 vMeta;

void main() {
    vec4 wp = uModel * vec4(aPos, 1.0);
    vWorldPos = wp.xyz;
    vColor = aColor;
    vNormal = normalize(mat3(uModel) * aNormal);
    vMeta = aMeta;
    gl_Position = uMVP * vec4(aPos, 1.0);
    gl_PointSize = 3.5;
}
"""

TERRAIN_FRAG = """
#version 330 core
in vec3 vColor;
in vec3 vNormal;
in vec3 vWorldPos;
in vec2 vMeta;

uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uFogColor;
uniform float uTimeOfDay;
uniform int uRenderMode; // 0 = mesh, 1 = points, 2 = wireframe

out vec4 FragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbmDetail(vec2 p) {
    float val = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; i++) {
        val += amp * vnoise(p);
        p *= 2.07;
        amp *= 0.5;
    }
    return val;
}

vec3 evalRamp(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 coolShadow = mix(vec3(0.24, 0.31, 0.44), vec3(0.34, 0.27, 0.42), 1.0 - uTimeOfDay);
    vec3 midTone    = mix(vec3(0.88, 0.86, 0.82), vec3(0.96, 0.68, 0.40), 1.0 - uTimeOfDay);
    vec3 warmSun    = mix(vec3(1.00, 0.97, 0.90), vec3(1.00, 0.56, 0.24), 1.0 - uTimeOfDay);
    if (t < 0.52) {
        return mix(coolShadow, midTone, t / 0.52);
    }
    return mix(midTone, warmSun, (t - 0.52) / 0.48);
}

void main() {
    if (uRenderMode == 1) {
        FragColor = vec4(vColor, 1.0);
        return;
    }
    if (uRenderMode == 2) {
        FragColor = vec4(mix(vColor, vec3(0.12, 0.92, 0.78), 0.45), 1.0);
        return;
    }

    vec3 n = normalize(vNormal);
    vec3 L = normalize(uSunDir);
    vec3 V = normalize(uCamPos - vWorldPos);

    float grain1 = fbmDetail(vWorldPos.xz * 0.65);
    float grain2 = fbmDetail(vWorldPos.xz * 2.4 + vec2(13.7, 7.1));
    float micro = (grain1 - 0.5) * 0.24 + (grain2 - 0.5) * 0.14;

    vec3 detailN = normalize(n + vec3((grain1 - 0.5) * 0.35, 0.0, (grain2 - 0.5) * 0.35));

    float ndotl = dot(detailN, L);
    float shadowMask = smoothstep(-0.35, 0.55, ndotl);
    float ao = clamp(vMeta.y, 0.35, 1.0);
    float lightLevel = clamp(shadowMask * 0.78 + ao * 0.22, 0.0, 1.0);

    vec3 ramp = evalRamp(lightLevel);
    vec3 albedo = clamp(vColor * (1.0 + micro), 0.0, 1.0);
    vec3 lit = albedo * mix(vec3(0.58), ramp * 1.18, 0.72) * ao;

    float waterMask = vMeta.x;
    if (waterMask > 0.02) {
        vec3 waterN = normalize(mix(detailN, vec3(0.0, 1.0, 0.0), 0.82));
        vec3 H = normalize(L + V);
        float spec = pow(max(dot(waterN, H), 0.0), 96.0);
        float ripple = 0.85 + 0.15 * sin(vWorldPos.x * 1.8 + vWorldPos.z * 2.3);
        vec3 waterBase = vec3(0.24, 0.44, 0.50) * ripple;
        vec3 specHighlight = vec3(1.0, 0.95, 0.84) * clamp(spec * 2.2, 0.0, 1.0);
        vec3 waterCol = waterBase + specHighlight;
        lit = mix(lit, waterCol, clamp(waterMask * 0.88, 0.0, 0.94));
    }

    float dist = length(uCamPos - vWorldPos);
    float fogT = smoothstep(85.0, 275.0, dist);
    vec3 outCol = mix(lit, uFogColor, fogT);

    FragColor = vec4(clamp(outCol, 0.0, 1.0), 1.0);
}
"""

POINT_VERT = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;

uniform mat4 uMVP;
uniform float uPointSize;

out vec3 vColor;

void main() {
    vColor = aColor;
    gl_Position = uMVP * vec4(aPos, 1.0);
    gl_PointSize = uPointSize;
}
"""

POINT_FRAG = """
#version 330 core
in vec3 vColor;
uniform vec3 uFogColor;
uniform vec3 uCamPos;
uniform vec3 uWorldPosOffset;

out vec4 FragColor;

void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    if (dot(c, c) > 1.0) discard;
    float dist = length(uCamPos - uWorldPosOffset);
    float fogT = smoothstep(140.0, 340.0, dist);
    FragColor = vec4(mix(vColor, uFogColor, fogT), 1.0);
}
"""

SKY_CLOUD_VERT = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec2 aUV;

uniform mat4 uMVP;
out vec2 vUV;
out vec3 vLocalPos;

void main() {
    vUV = aUV;
    vLocalPos = aPos;
    gl_Position = uMVP * vec4(aPos, 1.0);
}
"""

SKY_FRAG = """
#version 330 core
in vec3 vLocalPos;
uniform vec3 uTopColor;
uniform vec3 uHorizonColor;
out vec4 FragColor;

void main() {
    float h = clamp(normalize(vLocalPos).y, 0.0, 1.0);
    vec3 col = mix(uHorizonColor, uTopColor, pow(h, 0.65));
    FragColor = vec4(col, 1.0);
}
"""

CLOUD_FRAG = """
#version 330 core
in vec2 vUV;
uniform vec3 uCloudColor;
uniform float uAlpha;
out vec4 FragColor;

void main() {
    vec2 p = (vUV - 0.5) * 2.0;
    float d = length(p * vec2(0.75, 1.35));
    float puff1 = 1.0 - smoothstep(0.15, 0.95, length((p - vec2(-0.32, 0.05)) * vec2(1.15, 1.45)));
    float puff2 = 1.0 - smoothstep(0.15, 0.95, length((p - vec2(0.28, 0.08)) * vec2(1.10, 1.40)));
    float puff3 = 1.0 - smoothstep(0.10, 0.90, length((p - vec2(0.02, -0.14)) * vec2(1.25, 1.50)));
    float shape = clamp(max(puff1, max(puff2, puff3)) * (1.0 - smoothstep(0.55, 1.15, d)), 0.0, 1.0);
    if (shape < 0.02) discard;
    FragColor = vec4(uCloudColor, shape * uAlpha);
}
"""


def _mat4_perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-6)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = -1.0
    m[3, 2] = (2.0 * far * near) / (near - far)
    return m


def _mat4_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    fn = np.linalg.norm(f)
    f = f / fn if fn > 1e-8 else np.array([0.0, 0.0, -1.0], dtype=np.float32)

    s = np.cross(f, up)
    sn = np.linalg.norm(s)
    s = s / sn if sn > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float32)

    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[1, 0], m[2, 0] = s[0], s[1], s[2]
    m[0, 1], m[1, 1], m[2, 1] = u[0], u[1], u[2]
    m[0, 2], m[1, 2], m[2, 2] = -f[0], -f[1], -f[2]
    m[3, 0] = -float(np.dot(s, eye))
    m[3, 1] = -float(np.dot(u, eye))
    m[3, 2] = float(np.dot(f, eye))
    return m


def _compile_program(vs_src: str, fs_src: str) -> int:
    prog = glCreateProgram()
    for src, stype in ((vs_src, GL_VERTEX_SHADER), (fs_src, GL_FRAGMENT_SHADER)):
        sh = glCreateShader(stype)
        glShaderSource(sh, src)
        glCompileShader(sh)
        if not glGetShaderiv(sh, GL_COMPILE_STATUS):
            err = glGetShaderInfoLog(sh).decode("utf-8", errors="replace")
            raise RuntimeError(f"Shader compile error: {err}")
        glAttachShader(prog, sh)
    glLinkProgram(prog)
    if not glGetProgramiv(prog, GL_LINK_STATUS):
        err = glGetProgramInfoLog(prog).decode("utf-8", errors="replace")
        raise RuntimeError(f"Program link error: {err}")
    return prog


def _hash2d(ix: np.ndarray, iz: np.ndarray) -> np.ndarray:
    h = np.sin(ix * 127.1 + iz * 311.7) * 43758.5453123
    return h - np.floor(h)


def _value_noise_2d(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    ix = np.floor(x)
    iz = np.floor(z)
    fx = x - ix
    fz = z - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uz = fz * fz * (3.0 - 2.0 * fz)

    a = _hash2d(ix, iz)
    b = _hash2d(ix + 1.0, iz)
    c = _hash2d(ix, iz + 1.0)
    d = _hash2d(ix + 1.0, iz + 1.0)

    return (a * (1.0 - ux) + b * ux) * (1.0 - uz) + (c * (1.0 - ux) + d * ux) * uz


def _ridged_fbm(x: np.ndarray, z: np.ndarray, octaves: int = 6) -> np.ndarray:
    total = np.zeros_like(x, dtype=np.float64)
    amp = 0.55
    freq = 0.022
    weight = np.ones_like(x, dtype=np.float64)
    wx = np.zeros_like(x, dtype=np.float64)
    wz = np.zeros_like(z, dtype=np.float64)

    for _ in range(octaves):
        nx = (x + wx * 18.0) * freq
        nz = (z + wz * 18.0) * freq
        n = _value_noise_2d(nx, nz)
        ridge = 1.0 - np.abs(n * 2.0 - 1.0)
        ridge = ridge * ridge * weight
        weight = np.clip(ridge * 1.6, 0.25, 1.0)
        total += ridge * amp

        wx = _value_noise_2d(nx + 5.2, nz + 1.3) - 0.5
        wz = _value_noise_2d(nx + 2.8, nz + 8.4) - 0.5
        freq *= 2.05
        amp *= 0.5

    return total


def _iceland_terrain_xyz(res: int = 224, span: float = 150.0) -> np.ndarray:
    xs = np.linspace(-span * 0.5, span * 0.5, res, dtype=np.float64)
    zs = np.linspace(-span * 0.5, span * 0.5, res, dtype=np.float64)
    xx, zz = np.meshgrid(xs, zs)

    ridged = _ridged_fbm(xx, zz, octaves=6)

    bg_massif = 24.0 * np.exp(-(((xx + 6.0) ** 2 * 0.0009) + ((zz + 30.0) ** 2 * 0.0022)))
    right_peak = 17.5 * np.exp(-(((xx - 36.0) ** 2 * 0.0024) + ((zz + 14.0) ** 2 * 0.0025)))
    left_ridge = 14.5 * np.exp(-(((xx + 44.0) ** 2 * 0.0022) + ((zz + 4.0) ** 2 * 0.0022)))

    river_z = 26.0 + 9.0 * np.sin(xx * 0.06) + 3.5 * np.cos(xx * 0.13)
    creek = 5.5 * np.exp(-(((zz - river_z) ** 2) / (2.0 * 5.5 ** 2)))
    valley_basin = -6.5 * np.exp(-(((zz - 28.0) ** 2 * 0.0042) + ((xx * 0.005) ** 2)))
    front_lip = 3.2 * np.exp(-(((zz - span * 0.5) ** 2) / (2.0 * 9.0 ** 2)))

    yy = (ridged * 19.5 + bg_massif + right_peak + left_ridge + valley_basin - creek + front_lip).astype(np.float64)
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def _compute_normals_and_ao(pts: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    grid = pts.reshape(rows, cols, 3)
    dx = np.zeros_like(grid)
    dz = np.zeros_like(grid)

    dx[:, 1:-1] = grid[:, 2:] - grid[:, :-2]
    dx[:, 0] = grid[:, 1] - grid[:, 0]
    dx[:, -1] = grid[:, -1] - grid[:, -2]

    dz[1:-1, :] = grid[2:, :] - grid[:-2, :]
    dz[0, :] = grid[1, :] - grid[0, :]
    dz[-1, :] = grid[-1, :] - grid[-2, :]

    n = np.cross(dz, dx)
    n_len = np.linalg.norm(n, axis=2, keepdims=True)
    n = np.where(n_len > 1e-8, n / np.maximum(n_len, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))

    y_g = grid[:, :, 1]
    neigh_avg = np.zeros_like(y_g)
    count = np.zeros_like(y_g)
    for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2), (-2, -2), (2, 2)):
        r0, r1 = max(0, -dr), min(rows, rows - dr)
        c0, c1 = max(0, -dc), min(cols, cols - dc)
        neigh_avg[r0:r1, c0:c1] += y_g[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        count[r0:r1, c0:c1] += 1.0
    neigh_avg /= np.maximum(count, 1.0)
    cavity = np.clip(1.0 - np.clip((neigh_avg - y_g) * 0.14, 0.0, 0.65), 0.35, 1.0)

    return np.ascontiguousarray(n.reshape(-1, 3), dtype=np.float32), np.ascontiguousarray(cavity.ravel(), dtype=np.float32)


def _compute_diffuse_and_water(pts: np.ndarray, normals: np.ndarray, ao: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = pts[:, 1]
    y_min, y_max = float(np.min(y)), float(np.max(y))
    h = np.clip((y - y_min) / max(y_max - y_min, 1e-5), 0.0, 1.0)
    slope = 1.0 - np.clip(normals[:, 1], 0.0, 1.0)

    moss_r = 0.38 + 0.18 * h
    moss_g = 0.50 + 0.12 * (1.0 - slope * 0.6)
    moss_b = 0.16 + 0.05 * h

    rock_w = np.clip((slope - 0.14) * 2.8 + np.clip((h - 0.28) * 0.85, 0.0, 0.45), 0.0, 1.0)
    r = moss_r * (1.0 - rock_w) + 0.30 * rock_w
    g = moss_g * (1.0 - rock_w) + 0.29 * rock_w
    b = moss_b * (1.0 - rock_w) + 0.28 * rock_w

    snow_w = np.clip((h - 0.50) * 3.2, 0.0, 1.0) * np.clip(1.0 - slope * 1.5, 0.0, 1.0) * np.clip(ao * 1.15, 0.0, 1.0)
    r = r * (1.0 - snow_w) + 0.96 * snow_w
    g = g * (1.0 - snow_w) + 0.98 * snow_w
    b = b * (1.0 - snow_w) + 1.00 * snow_w

    water_level = y_min + (y_max - y_min) * 0.15
    water_mask = np.clip((water_level - y) / max((y_max - y_min) * 0.045, 1e-4), 0.0, 1.0).astype(np.float32)

    cols = np.ascontiguousarray(np.column_stack([r, g, b]), dtype=np.float32)
    return cols, np.ascontiguousarray(water_mask, dtype=np.float32)


class PointCloudBatch:
    def __init__(self, xyz: np.ndarray, rgb: np.ndarray | None = None, point_size: float = 4.0):
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        if len(pts) == 0:
            self.count = 0
            self.vao = 0
            self.vbo_p = 0
            self.vbo_c = 0
            self.point_size = point_size
            return

        if rgb is not None and len(rgb) == len(pts):
            cols = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
        else:
            y = pts[:, 1]
            y_min, y_max = float(np.min(y)), float(np.max(y))
            h = np.clip((y - y_min) / max(y_max - y_min, 1e-5), 0.0, 1.0)
            r = np.clip(0.28 + 0.65 * h, 0.0, 1.0)
            g = np.clip(0.45 + 0.35 * np.sin(h * math.pi * 0.85), 0.0, 1.0)
            b = np.clip(0.22 + 0.72 * (h ** 1.6), 0.0, 1.0)
            cols = np.ascontiguousarray(np.column_stack([r, g, b]), dtype=np.float32)

        self.count = len(pts)
        self.point_size = point_size
        self.vao = glGenVertexArrays(1)
        self.vbo_p = glGenBuffers(1)
        self.vbo_c = glGenBuffers(1)

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_p)
        glBufferData(GL_ARRAY_BUFFER, pts.nbytes, pts.tobytes(), GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)

        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_c)
        glBufferData(GL_ARRAY_BUFFER, cols.nbytes, cols.tobytes(), GL_STATIC_DRAW)
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, None)
        glBindVertexArray(0)

    def draw(self, prog: int, mvp: np.ndarray, cam_pos: np.ndarray, fog_col: np.ndarray) -> None:
        if self.count <= 0:
            return
        glUseProgram(prog)
        glUniformMatrix4fv(glGetUniformLocation(prog, "uMVP"), 1, GL_FALSE, mvp)
        glUniform1f(glGetUniformLocation(prog, "uPointSize"), float(self.point_size))
        glUniform3f(glGetUniformLocation(prog, "uFogColor"), float(fog_col[0]), float(fog_col[1]), float(fog_col[2]))
        glUniform3f(glGetUniformLocation(prog, "uCamPos"), float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        glUniform3f(glGetUniformLocation(prog, "uWorldPosOffset"), 0.0, 12.0, 0.0)
        glBindVertexArray(self.vao)
        glDrawArrays(GL_POINTS, 0, self.count)
        glBindVertexArray(0)

    def destroy(self) -> None:
        if self.count > 0:
            glDeleteBuffers(2, [self.vbo_p, self.vbo_c])
            glDeleteVertexArrays(1, [self.vao])


class TerrainTileMesh:
    def __init__(self, xyz: np.ndarray, res: int, flip_x: bool = False, flip_z: bool = False):
        pts = np.ascontiguousarray(xyz, dtype=np.float32).copy()
        if flip_x:
            pts[:, 0] = -pts[:, 0]
        if flip_z:
            pts[:, 2] = -pts[:, 2]

        normals, ao = _compute_normals_and_ao(pts, res, res)
        if flip_x:
            normals[:, 0] = -normals[:, 0]
        if flip_z:
            normals[:, 2] = -normals[:, 2]

        cols, water = _compute_diffuse_and_water(pts, normals, ao)
        meta = np.ascontiguousarray(np.column_stack([water, ao]), dtype=np.float32)

        r_idx, c_idx = np.meshgrid(np.arange(res - 1, dtype=np.uint32), np.arange(res - 1, dtype=np.uint32), indexing="ij")
        i00 = (r_idx * res + c_idx).ravel()
        i10 = i00 + 1
        i01 = ((r_idx + 1) * res + c_idx).ravel()
        i11 = i01 + 1
        if flip_x != flip_z:
            indices = np.column_stack([i00, i01, i10, i10, i01, i11]).ravel().astype(np.uint32)
        else:
            indices = np.column_stack([i00, i10, i01, i10, i11, i01]).ravel().astype(np.uint32)
        indices = np.ascontiguousarray(indices)

        self.count = len(pts)
        self.index_count = len(indices)
        self.vao = glGenVertexArrays(1)
        self.vbo_pos = glGenBuffers(1)
        self.vbo_col = glGenBuffers(1)
        self.vbo_nrm = glGenBuffers(1)
        self.vbo_meta = glGenBuffers(1)
        self.ebo = glGenBuffers(1)

        glBindVertexArray(self.vao)

        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_pos)
        glBufferData(GL_ARRAY_BUFFER, pts.nbytes, pts.tobytes(), GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)

        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_col)
        glBufferData(GL_ARRAY_BUFFER, cols.nbytes, cols.tobytes(), GL_STATIC_DRAW)
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, None)

        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_nrm)
        glBufferData(GL_ARRAY_BUFFER, normals.nbytes, normals.tobytes(), GL_STATIC_DRAW)
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, 0, None)

        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_meta)
        glBufferData(GL_ARRAY_BUFFER, meta.nbytes, meta.tobytes(), GL_STATIC_DRAW)
        glEnableVertexAttribArray(3)
        glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, 0, None)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices.tobytes(), GL_STATIC_DRAW)

        glBindVertexArray(0)

    def draw(self, render_mode: int) -> None:
        glBindVertexArray(self.vao)
        if render_mode == 1:
            glDrawArrays(GL_POINTS, 0, self.count)
        elif render_mode == 2:
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        else:
            glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)

    def destroy(self) -> None:
        glDeleteBuffers(4, [self.vbo_pos, self.vbo_col, self.vbo_nrm, self.vbo_meta])
        glDeleteBuffers(1, [self.ebo])
        glDeleteVertexArrays(1, [self.vao])


class SkyDome:
    def __init__(self, radius: float = 420.0, segs: int = 36, rings: int = 18):
        verts = []
        uvs = []
        indices = []
        for r in range(rings + 1):
            v = r / rings
            phi = v * (math.pi * 0.5)
            y = math.sin(phi) * radius
            ring_r = math.cos(phi) * radius
            for s in range(segs + 1):
                u = s / segs
                theta = u * (math.pi * 2.0)
                x = math.cos(theta) * ring_r
                z = math.sin(theta) * ring_r
                verts.append((x, y, z))
                uvs.append((u, v))

        row_stride = segs + 1
        for r in range(rings):
            for s in range(segs):
                i0 = r * row_stride + s
                i1 = i0 + 1
                i2 = (r + 1) * row_stride + s
                i3 = i2 + 1
                indices.extend([i0, i2, i1, i1, i2, i3])

        v_arr = np.ascontiguousarray(np.array(verts, dtype=np.float32))
        uv_arr = np.ascontiguousarray(np.array(uvs, dtype=np.float32))
        idx_arr = np.ascontiguousarray(np.array(indices, dtype=np.uint32))
        self.index_count = len(idx_arr)

        self.vao = glGenVertexArrays(1)
        self.vbo_p = glGenBuffers(1)
        self.vbo_u = glGenBuffers(1)
        self.ebo = glGenBuffers(1)

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_p)
        glBufferData(GL_ARRAY_BUFFER, v_arr.nbytes, v_arr.tobytes(), GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)

        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_u)
        glBufferData(GL_ARRAY_BUFFER, uv_arr.nbytes, uv_arr.tobytes(), GL_STATIC_DRAW)
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 0, None)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx_arr.nbytes, idx_arr.tobytes(), GL_STATIC_DRAW)
        glBindVertexArray(0)

    def draw(self) -> None:
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)

    def destroy(self) -> None:
        glDeleteBuffers(2, [self.vbo_p, self.vbo_u])
        glDeleteBuffers(1, [self.ebo])
        glDeleteVertexArrays(1, [self.vao])


class CloudQuad:
    def __init__(self, center: np.ndarray, size_xz: tuple[float, float]):
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        sx, sz = size_xz
        hx, hz = sx * 0.5, sz * 0.5
        pts = np.ascontiguousarray(np.array([
            [cx - hx, cy, cz - hz],
            [cx + hx, cy, cz - hz],
            [cx + hx, cy, cz + hz],
            [cx - hx, cy, cz + hz],
        ], dtype=np.float32))
        uvs = np.ascontiguousarray(np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ], dtype=np.float32))
        idx = np.ascontiguousarray(np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32))

        self.vao = glGenVertexArrays(1)
        self.vbo_p = glGenBuffers(1)
        self.vbo_u = glGenBuffers(1)
        self.ebo = glGenBuffers(1)

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_p)
        glBufferData(GL_ARRAY_BUFFER, pts.nbytes, pts.tobytes(), GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)

        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_u)
        glBufferData(GL_ARRAY_BUFFER, uvs.nbytes, uvs.tobytes(), GL_STATIC_DRAW)
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 0, None)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx.tobytes(), GL_STATIC_DRAW)
        glBindVertexArray(0)

    def draw(self) -> None:
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)

    def destroy(self) -> None:
        glDeleteBuffers(2, [self.vbo_p, self.vbo_u])
        glDeleteBuffers(1, [self.ebo])
        glDeleteVertexArrays(1, [self.vao])


def _add_lidar_points_as_mesh(
    pts_xyz: np.ndarray,
    grid_res: int,
    span: float,
    tiles: list[tuple[TerrainTileMesh, np.ndarray]],
    lidar_batches: list[PointCloudBatch],
    pts_rgb: np.ndarray | None = None,
) -> None:
    if len(pts_xyz) == 0:
        return
    gridded = points_to_regular_grid(pts_xyz, grid_res=grid_res, span=span, fill_passes=24)
    tiles.append((
        TerrainTileMesh(gridded, grid_res, False, False),
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
    ))
    lidar_batches.append(PointCloudBatch(pts_xyz, pts_rgb, point_size=3.5))


def run_viewer(
    res: int = 224,
    span: float = 150.0,
    width: int = 1280,
    height: int = 720,
    blobs: list[bytes] | None = None,
    lidar_stream=None,
    stream_path: str | None = None,
) -> None:
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)

    win = glfw.create_window(width, height, "geo_stream - Detailed Terrain & LiDAR Viewer [M:Mesh P:Pts W:Wire T:Time]", None, None)
    if not win:
        glfw.terminate()
        raise RuntimeError("Failed to create OpenGL window")

    glfw.make_context_current(win)
    glfw.swap_interval(1)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_PROGRAM_POINT_SIZE)

    terrain_prog = _compile_program(TERRAIN_VERT, TERRAIN_FRAG)
    point_prog = _compile_program(POINT_VERT, POINT_FRAG)
    sky_prog = _compile_program(SKY_CLOUD_VERT, SKY_FRAG)
    cloud_prog = _compile_program(SKY_CLOUD_VERT, CLOUD_FRAG)

    tiles: list[tuple[TerrainTileMesh, np.ndarray]] = []
    lidar_batches: list[PointCloudBatch] = []
    full_res = max(res, 224)
    has_external_lidar = bool(blobs) or (lidar_stream is not None)

    if not has_external_lidar:
        base_xyz = _iceland_terrain_xyz(res=full_res, span=span)
        base_blob = encode_tile_c(base_xyz, None, 1, 0, 0, 0.1, zstd_level=3)
        decoded_base_xyz, _ = decode_tile_c(base_blob, max_pts=full_res * full_res + 4096)
        tiles.extend([
            (TerrainTileMesh(decoded_base_xyz, full_res, False, False), np.array([0.0, 0.0, 0.0], dtype=np.float32)),
            (TerrainTileMesh(decoded_base_xyz, full_res, True, False),  np.array([span, 0.0, 0.0], dtype=np.float32)),
            (TerrainTileMesh(decoded_base_xyz, full_res, True, False),  np.array([-span, 0.0, 0.0], dtype=np.float32)),
            (TerrainTileMesh(decoded_base_xyz, full_res, False, True),  np.array([0.0, 0.0, -span], dtype=np.float32)),
        ])

    if blobs:
        for b in blobs:
            d_xyz, d_rgb = decode_tile_c(b, max_pts=262144)
            side = int(math.isqrt(len(d_xyz)))
            if side * side == len(d_xyz) and side >= 32 and d_rgb is None:
                tiles.extend([
                    (TerrainTileMesh(d_xyz, side, False, False), np.array([0.0, 0.0, 0.0], dtype=np.float32)),
                    (TerrainTileMesh(d_xyz, side, True, False),  np.array([span, 0.0, 0.0], dtype=np.float32)),
                    (TerrainTileMesh(d_xyz, side, True, False),  np.array([-span, 0.0, 0.0], dtype=np.float32)),
                    (TerrainTileMesh(d_xyz, side, False, True),  np.array([0.0, 0.0, -span], dtype=np.float32)),
                ])
            else:
                _add_lidar_points_as_mesh(
                    d_xyz,
                    grid_res=full_res,
                    span=span,
                    tiles=tiles,
                    lidar_batches=lidar_batches,
                    pts_rgb=d_rgb,
                )

    sky_dome = SkyDome(radius=420.0)
    clouds = [
        CloudQuad(np.array([-55.0, 42.0, -48.0], dtype=np.float32), (68.0, 32.0)),
        CloudQuad(np.array([25.0, 48.0, -65.0], dtype=np.float32), (82.0, 36.0)),
        CloudQuad(np.array([75.0, 40.0, -35.0], dtype=np.float32), (62.0, 28.0)),
        CloudQuad(np.array([-15.0, 52.0, -25.0], dtype=np.float32), (55.0, 26.0)),
        CloudQuad(np.array([48.0, 45.0, 10.0], dtype=np.float32), (58.0, 25.0)),
    ]

    render_mode = 0  # 0 = mesh, 1 = points, 2 = wireframe
    time_of_day = 1.0
    prev_keys = {glfw.KEY_M: False, glfw.KEY_P: False, glfw.KEY_W: False, glfw.KEY_T: False}

    cam_pos = np.array([0.0, 18.0, 74.0], dtype=np.float32)
    yaw = -90.0
    pitch = -9.5
    last_x, last_y = width * 0.5, height * 0.5
    dragging = False
    last_time = glfw.get_time()

    def on_mouse_button(window, button, action, mods):
        nonlocal dragging, last_x, last_y
        if button == glfw.MOUSE_BUTTON_LEFT:
            dragging = (action == glfw.PRESS)
            last_x, last_y = glfw.get_cursor_pos(window)

    def on_cursor_pos(window, xpos, ypos):
        nonlocal yaw, pitch, last_x, last_y
        if not dragging:
            return
        dx = xpos - last_x
        dy = ypos - last_y
        last_x, last_y = xpos, ypos
        yaw += float(dx) * 0.18
        pitch = max(-85.0, min(85.0, pitch - float(dy) * 0.18))

    glfw.set_mouse_button_callback(win, on_mouse_button)
    glfw.set_cursor_pos_callback(win, on_cursor_pos)

    while not glfw.window_should_close(win):
        now = glfw.get_time()
        dt = max(0.0, min(0.1, float(now - last_time)))
        last_time = now

        glfw.poll_events()

        if lidar_stream is not None:
            try:
                b_idx, b_xyz, b_rgb = next(lidar_stream)
                m_code = morton3d(b_idx + 10, 0, 1)
                b_blob = encode_tile_c(b_xyz, b_rgb, m_code, lod_level=0, child_mask=0, geometric_error=0.1, zstd_level=3)
                if stream_path:
                    stream_append_tile(stream_path, b_blob, m_code, geometric_error=0.1)
                d_xyz, d_rgb = decode_tile_c(b_blob, max_pts=262144)
                _add_lidar_points_as_mesh(
                    d_xyz,
                    grid_res=full_res,
                    span=span,
                    tiles=tiles,
                    lidar_batches=lidar_batches,
                    pts_rgb=d_rgb,
                )
            except StopIteration:
                lidar_stream = None

        for key, new_mode in ((glfw.KEY_M, 0), (glfw.KEY_P, 1), (glfw.KEY_W, 2)):
            down = (glfw.get_key(win, key) == glfw.PRESS)
            if down and not prev_keys[key]:
                render_mode = new_mode
            prev_keys[key] = down

        t_down = (glfw.get_key(win, glfw.KEY_T) == glfw.PRESS)
        if t_down and not prev_keys[glfw.KEY_T]:
            time_of_day = 0.0 if time_of_day > 0.5 else 1.0
        prev_keys[glfw.KEY_T] = t_down

        speed = 45.0 * dt
        front = np.array([
            math.cos(math.radians(yaw)) * math.cos(math.radians(pitch)),
            math.sin(math.radians(pitch)),
            math.sin(math.radians(yaw)) * math.cos(math.radians(pitch)),
        ], dtype=np.float32)
        front /= max(float(np.linalg.norm(front)), 1e-8)
        right = np.cross(front, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= max(float(np.linalg.norm(right)), 1e-8)

        if glfw.get_key(win, glfw.KEY_UP) == glfw.PRESS:
            cam_pos += front * speed
        if glfw.get_key(win, glfw.KEY_DOWN) == glfw.PRESS:
            cam_pos -= front * speed
        if glfw.get_key(win, glfw.KEY_RIGHT) == glfw.PRESS:
            cam_pos += right * speed
        if glfw.get_key(win, glfw.KEY_LEFT) == glfw.PRESS:
            cam_pos -= right * speed
        if glfw.get_key(win, glfw.KEY_E) == glfw.PRESS:
            cam_pos[1] += speed
        if glfw.get_key(win, glfw.KEY_Q) == glfw.PRESS:
            cam_pos[1] -= speed
        if glfw.get_key(win, glfw.KEY_ESCAPE) == glfw.PRESS:
            glfw.set_window_should_close(win, True)

        sun_dir = np.array([0.55, 0.25 + 0.58 * time_of_day, -0.45], dtype=np.float32)
        sun_dir /= max(float(np.linalg.norm(sun_dir)), 1e-8)

        day_top = np.array([0.36, 0.62, 0.88], dtype=np.float32)
        day_hor = np.array([0.76, 0.86, 0.94], dtype=np.float32)
        set_top = np.array([0.28, 0.34, 0.58], dtype=np.float32)
        set_hor = np.array([0.94, 0.62, 0.44], dtype=np.float32)

        top_col = set_top + (day_top - set_top) * time_of_day
        hor_col = set_hor + (day_hor - set_hor) * time_of_day
        fog_col = hor_col

        fb_w, fb_h = glfw.get_framebuffer_size(win)
        glViewport(0, 0, max(fb_w, 1), max(fb_h, 1))
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        proj = _mat4_perspective(58.0, fb_w / max(fb_h, 1), 0.2, 1200.0)
        view = _mat4_look_at(cam_pos, cam_pos + front, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        vp = view @ proj

        if tiles:
            glUseProgram(terrain_prog)
            glUniform3f(glGetUniformLocation(terrain_prog, "uCamPos"), float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
            glUniform3f(glGetUniformLocation(terrain_prog, "uSunDir"), float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2]))
            glUniform3f(glGetUniformLocation(terrain_prog, "uFogColor"), float(fog_col[0]), float(fog_col[1]), float(fog_col[2]))
            glUniform1f(glGetUniformLocation(terrain_prog, "uTimeOfDay"), float(time_of_day))
            glUniform1i(glGetUniformLocation(terrain_prog, "uRenderMode"), int(render_mode))

            mvp_loc = glGetUniformLocation(terrain_prog, "uMVP")
            mdl_loc = glGetUniformLocation(terrain_prog, "uModel")
            for mesh, offset in tiles:
                model = np.eye(4, dtype=np.float32)
                model[3, 0] = offset[0]
                model[3, 1] = offset[1]
                model[3, 2] = offset[2]
                glUniformMatrix4fv(mdl_loc, 1, GL_FALSE, model)
                glUniformMatrix4fv(mvp_loc, 1, GL_FALSE, model @ vp)
                mesh.draw(render_mode)

        if render_mode == 1:
            for pc in lidar_batches:
                pc.draw(point_prog, vp, cam_pos, fog_col)

        glDepthMask(GL_FALSE)
        glUseProgram(sky_prog)
        sky_model = np.eye(4, dtype=np.float32)
        sky_model[3, 0], sky_model[3, 1], sky_model[3, 2] = cam_pos[0], cam_pos[1] - 20.0, cam_pos[2]
        glUniformMatrix4fv(glGetUniformLocation(sky_prog, "uMVP"), 1, GL_FALSE, sky_model @ vp)
        glUniform3f(glGetUniformLocation(sky_prog, "uTopColor"), float(top_col[0]), float(top_col[1]), float(top_col[2]))
        glUniform3f(glGetUniformLocation(sky_prog, "uHorizonColor"), float(hor_col[0]), float(hor_col[1]), float(hor_col[2]))
        sky_dome.draw()

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glUseProgram(cloud_prog)
        cloud_col = np.array([0.98, 0.99, 1.0], dtype=np.float32) * time_of_day + np.array([1.0, 0.78, 0.65], dtype=np.float32) * (1.0 - time_of_day)
        glUniformMatrix4fv(glGetUniformLocation(cloud_prog, "uMVP"), 1, GL_FALSE, vp)
        glUniform3f(glGetUniformLocation(cloud_prog, "uCloudColor"), float(cloud_col[0]), float(cloud_col[1]), float(cloud_col[2]))
        glUniform1f(glGetUniformLocation(cloud_prog, "uAlpha"), 0.78)
        for c in clouds:
            c.draw()
        glDisable(GL_BLEND)
        glDepthMask(GL_TRUE)

        glfw.swap_buffers(win)

    for mesh, _ in tiles:
        mesh.destroy()
    for pc in lidar_batches:
        pc.destroy()
    for c in clouds:
        c.destroy()
    sky_dome.destroy()
    glDeleteProgram(terrain_prog)
    glDeleteProgram(point_prog)
    glDeleteProgram(sky_prog)
    glDeleteProgram(cloud_prog)
    glfw.terminate()


if __name__ == "__main__":
    run_viewer()