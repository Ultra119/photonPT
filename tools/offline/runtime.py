"""Shared offscreen GL context, pack assets and float compute readback."""

import os
from pathlib import Path
import sys

import moderngl as gl
import numpy as np
import png

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "shadercheck"))
import check

SHADERS = check.ROOT


def read_png(path, alpha=False):
    with path.open("rb") as handle:
        if handle.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Expected PNG in {path}. Check Git LFS assets.")
    reader = png.Reader(filename=str(path))
    width, height, rows, info = reader.read()
    if info["bitdepth"] != 8 or info["planes"] != (4 if alpha else 3):
        raise ValueError(f"Unexpected PNG format in {path}")
    return np.array(list(rows), np.uint8).reshape(height, width, 4 if alpha else 3)


def write_png(path, rgb):
    height, width, _ = rgb.shape
    with path.open("wb") as handle:
        png.Writer(width, height, greyscale=False).write(handle, rgb.reshape(height, -1))


class Renderer:
    """One context per invocation. A suite compiles once and reuses its textures."""

    def __init__(self, source):
        if os.environ.get("PHOTON_GPU", "0") != "1":
            os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        self.ctx = gl.create_standalone_context(backend="egl", require=430)
        self.name = self.ctx.info["GL_RENDERER"]
        self.program = self.ctx.compute_shader(source)
        self.textures = {}
        self.output = None
        self.accum = None

    def uniforms(self, **values):
        for name, value in values.items():
            if name not in self.program:  # Optimized out in some pack configurations.
                continue
            if isinstance(value, np.ndarray):
                self.program[name].write(value.T.astype("f4").tobytes())
            else:
                self.program[name].value = value

    def texture(self, name, size, data=None, components=4, dtype="f1", repeat=False):
        component_size = int(dtype[1:])  # ModernGL f1 denotes normalized bytes.
        if data is not None and len(data) != np.prod(size) * components * component_size:
            raise ValueError(f"Unexpected byte count for {name}. Check asset dimensions and Git LFS.")
        create = self.ctx.texture3d if len(size) == 3 else self.ctx.texture
        tex = create(size, components, data, dtype=dtype)
        tex.filter = gl.LINEAR, gl.LINEAR
        tex.repeat_x = tex.repeat_y = repeat
        if len(size) == 3:
            tex.repeat_z = repeat
        unit = len(self.textures)
        self.textures[name] = tex
        tex.use(unit)
        self.uniforms(**{name: unit})
        return tex

    def dispatch(self, count, read=True, **uniforms):
        """Read one vec4 per invocation from binding 0, with 64-wide workgroups."""
        size = ((count + 63) // 64) * 64
        if self.output is None or self.output.size < size * 16:
            if self.output is not None:
                self.output.release()
            self.output = self.ctx.buffer(reserve=size * 16)
            self.output.bind_to_storage_buffer(0)
        self.uniforms(**uniforms)
        self.program.run(group_x=size // 64)
        self.ctx.memory_barrier()
        if not read:
            return None
        values = np.frombuffer(self.output.read(count * 16), dtype="f4").reshape(count, 4)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite shader output")
        return values

    def zero_accum(self, count):
        """Allocate and zero a vec4 accumulation SSBO bound at binding 1."""
        size = ((count + 63) // 64) * 64
        if self.accum is None or self.accum.size < size * 16:
            if self.accum is not None:
                self.accum.release()
            self.accum = self.ctx.buffer(reserve=size * 16)
            self.accum.bind_to_storage_buffer(1)
        self.accum.clear()

    def read_accum(self, count):
        values = np.frombuffer(self.accum.read(count * 16), dtype="f4").reshape(count, 4)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite shader accumulation")
        return values

    def close(self):
        for tex in self.textures.values():
            tex.release()
        if self.output is not None:
            self.output.release()
        if self.accum is not None:
            self.accum.release()
        self.program.release()
        self.ctx.release()
