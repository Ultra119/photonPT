#!/usr/bin/env python3
"""Compile Photon wrappers with the local Mesa OpenGL GLSL compiler (glCompileShader).

Catches Mesa-strict GLSL syntax/semantic errors (such as reserved keywords like
`packed` in GLSL 430) that `glslang` / `shaderc` accept on Vulkan.
"""

import ctypes
import os
import pathlib
import re
import sys

import moderngl as gl

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check  # noqa: E402

GL_FRAGMENT_SHADER = 0x8B30
GL_VERTEX_SHADER = 0x8B31
GL_GEOMETRY_SHADER = 0x8DD9
GL_COMPUTE_SHADER = 0x91B9
GL_COMPILE_STATUS = 0x8B81
GL_INFO_LOG_LENGTH = 0x8B84

STAGE_MAP = {
    ".vsh": ("vert", GL_VERTEX_SHADER),
    ".fsh": ("frag", GL_FRAGMENT_SHADER),
    ".gsh": ("geom", GL_GEOMETRY_SHADER),
    ".csh": ("comp", GL_COMPUTE_SHADER),
}


def load_gl_compiler():
    egl = ctypes.CDLL("libEGL.so.1")
    get_proc = egl.eglGetProcAddress
    get_proc.argtypes = [ctypes.c_char_p]
    get_proc.restype = ctypes.c_void_p

    def proc(name, restype, argtypes):
        addr = get_proc(name.encode("ascii"))
        if not addr:
            raise RuntimeError(f"eglGetProcAddress failed for {name}")
        return ctypes.CFUNCTYPE(restype, *argtypes)(addr)

    return {
        "create": proc("glCreateShader", ctypes.c_uint, [ctypes.c_uint]),
        "source": proc(
            "glShaderSource",
            None,
            [
                ctypes.c_uint,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_int),
            ],
        ),
        "compile": proc("glCompileShader", None, [ctypes.c_uint]),
        "get_iv": proc(
            "glGetShaderiv",
            None,
            [ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)],
        ),
        "get_log": proc(
            "glGetShaderInfoLog",
            None,
            [
                ctypes.c_uint,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_char_p,
            ],
        ),
        "delete": proc("glDeleteShader", None, [ctypes.c_uint]),
    }


def compile_source(funcs, gl_stage, source):
    shader = funcs["create"](gl_stage)
    raw = source.encode("utf-8")
    src_ptr = ctypes.c_char_p(raw)
    length = ctypes.c_int(len(raw))
    funcs["source"](shader, 1, ctypes.byref(src_ptr), ctypes.byref(length))
    funcs["compile"](shader)
    status = ctypes.c_int(0)
    funcs["get_iv"](shader, GL_COMPILE_STATUS, ctypes.byref(status))
    log_text = ""
    if not status.value:
        log_len = ctypes.c_int(0)
        funcs["get_iv"](shader, GL_INFO_LOG_LENGTH, ctypes.byref(log_len))
        if log_len.value > 0:
            buf = ctypes.create_string_buffer(log_len.value)
            written = ctypes.c_int(0)
            funcs["get_log"](shader, log_len.value, ctypes.byref(written), buf)
            log_text = buf.value.decode("utf-8", errors="replace").strip()
    funcs["delete"](shader)
    return bool(status.value), log_text


def collect_wrappers(args):
    if args:
        paths = []
        for item in args:
            p = (check.ROOT / item.lstrip("/")).resolve()
            paths.append(p)
        return paths
    paths = []
    for world in ("world0", "world-1", "world1"):
        wdir = check.ROOT / world
        if wdir.exists():
            for p in sorted(wdir.iterdir()):
                if p.suffix in STAGE_MAP:
                    paths.append(p)
    return paths


COMPAT_BUILTINS = {
    "gl_Vertex": "in vec4 iris_Vertex;",
    "gl_Normal": "in vec3 iris_Normal;",
    "gl_Color": "in vec4 iris_Color;",
    "gl_MultiTexCoord0": "in vec4 iris_MultiTexCoord0;",
    "gl_MultiTexCoord1": "in vec4 iris_MultiTexCoord1;",
    "gl_MultiTexCoord2": "in vec4 iris_MultiTexCoord2;",
    "gl_ModelViewMatrix": "uniform mat4 iris_ModelViewMatrix;",
    "gl_ProjectionMatrix": "uniform mat4 iris_ProjectionMatrix;",
    "gl_TextureMatrix": "uniform mat4 iris_TextureMatrix[8];",
    "gl_ModelViewProjectionMatrix": "uniform mat4 iris_ModelViewProjectionMatrix;",
    "gl_NormalMatrix": "uniform mat3 iris_NormalMatrix;",
}


DH_VERT_PREAMBLE = """
in int dhMaterialId;
#ifndef DH_BLOCK_UNKNOWN
#define DH_BLOCK_UNKNOWN 0
#define DH_BLOCK_LEAVES 1
#define DH_BLOCK_STONE 2
#define DH_BLOCK_WOOD 3
#define DH_BLOCK_METAL 4
#define DH_BLOCK_DIRT 5
#define DH_BLOCK_LAVA 6
#define DH_BLOCK_DEEPSLATE 7
#define DH_BLOCK_SNOW 8
#define DH_BLOCK_SAND 9
#define DH_BLOCK_TERRACOTTA 10
#define DH_BLOCK_NETHER_STONE 11
#define DH_BLOCK_WATER 12
#define DH_BLOCK_GRASS 13
#define DH_BLOCK_ILLUMINATED 14
#endif
"""


def hoist_extensions(src):
    # GLSL requires all #extension lines before any non-preprocessor token.
    lines = src.splitlines(keepends=True)
    exts = []
    body = []
    for ln in lines[1:]:
        if re.match(r"^\s*#extension\b", ln):
            if ln not in exts:
                exts.append(ln)
        else:
            body.append(ln)
    return lines[0] + "".join(exts) + "".join(body)


def patch_vert_for_core(src, is_dh=False):
    # Standalone EGL core contexts reject `#version 430 compatibility`; rewrite
    # legacy fixed-function built-ins the same way Iris core-profile patching does.
    src = src.replace("#version 430 compatibility\n", "#version 430 core\n", 1)
    decls = []
    for gl_sym, decl in COMPAT_BUILTINS.items():
        if re.search(r"\b" + gl_sym + r"\b", src):
            src = re.sub(r"\b" + gl_sym + r"\b", "iris_" + gl_sym[3:], src)
            decls.append(decl)
    if is_dh:
        decls.append(DH_VERT_PREAMBLE.strip())
    src = hoist_extensions(src)
    if decls:
        lines = src.splitlines(keepends=True)
        insert_at = 1
        while insert_at < len(lines) and re.match(r"^\s*#extension\b", lines[insert_at]):
            insert_at += 1
        lines.insert(insert_at, "\n".join(decls) + "\n")
        src = "".join(lines)
    return src


def auto_defs_for(path, base_defs):
    defs = list(base_defs)
    stem = path.stem
    if stem.startswith("dh_") and not any("DISTANT_HORIZONS" in d for d in defs):
        defs.append("+DISTANT_HORIZONS")
    if stem == "composite2" and not any("DOF" in d for d in defs):
        defs.append("DOF")
    return defs


def main():
    os.environ.setdefault("NO_INJECT", "shadowtex0")
    defs = []
    targets = []
    for arg in sys.argv[1:]:
        if arg.startswith("/") or any(arg.endswith(ext) for ext in STAGE_MAP):
            targets.append(arg)
        else:
            defs.append(arg)

    if os.environ.get("PHOTON_GPU", "0") != "1":
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    ctx = gl.create_standalone_context(backend="egl", require=430)
    funcs = load_gl_compiler()

    wrappers = collect_wrappers(targets)
    failures = []
    base_no_inject = os.environ.get("NO_INJECT", "shadowtex0")
    for path in wrappers:
        stage, gl_stage = STAGE_MAP[path.suffix]
        rel = "/" + str(path.relative_to(check.ROOT))
        # composite2.fsh declares comma-separated `uniform float near, far;`
        os.environ["NO_INJECT"] = (
            base_no_inject + ",near,far" if path.stem == "composite2" else base_no_inject
        )
        src = check.build(rel, stage, defs=auto_defs_for(path, defs), vulkan=False)
        if stage == "vert":
            src = patch_vert_for_core(src, is_dh=path.stem.startswith("dh_"))
        else:
            src = hoist_extensions(src)
        ok, log = compile_source(funcs, gl_stage, src)
        if not ok:
            failures.append((rel, log))
    os.environ["NO_INJECT"] = base_no_inject

    renderer = ctx.info["GL_RENDERER"]
    ctx.release()
    print(f"Mesa GLSL ({renderer}): checked {len(wrappers)}, failed {len(failures)}")
    for rel, log in failures:
        print(f"\n--- FAIL {rel} ---\n{log}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
