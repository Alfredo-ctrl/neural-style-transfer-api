import importlib.util
import os
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if importlib.util.find_spec("PIL") is None:
    dist_packages = "/usr/lib/python3/dist-packages"
    if os.path.isdir(os.path.join(dist_packages, "PIL")):
        sys.path.append(dist_packages)


def _install_minimal_stubs() -> None:
    # Allow running tests in a minimal venv without PyTorch or python-multipart installed.
    if importlib.util.find_spec("dotenv") is None and "dotenv" not in sys.modules:
        dotenv_mod = types.ModuleType("dotenv")
        dotenv_mod.load_dotenv = lambda *args, **kwargs: False
        sys.modules["dotenv"] = dotenv_mod

    if importlib.util.find_spec("aiofiles") is None and "aiofiles" not in sys.modules:
        class _AsyncFile:
            def __init__(self, path, mode):
                self._path = path
                self._mode = mode
                self._fh = None

            async def __aenter__(self):
                self._fh = open(self._path, self._mode)
                return self

            async def __aexit__(self, exc_type, exc, tb):
                if self._fh is not None:
                    self._fh.close()

            async def write(self, data):
                return self._fh.write(data)

            async def read(self, size=-1):
                return self._fh.read(size)

        aiofiles_mod = types.ModuleType("aiofiles")
        aiofiles_mod.open = lambda path, mode="r": _AsyncFile(path, mode)
        sys.modules["aiofiles"] = aiofiles_mod

    if importlib.util.find_spec("torch") is None and "torch" not in sys.modules:
        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")
        optim_mod = types.ModuleType("torch.optim")
        cuda_mod = types.ModuleType("torch.cuda")

        class _Module:
            def __init__(self):
                pass

        class _Tensor:
            pass

        cuda_mod.is_available = lambda: False
        nn_mod.Module = _Module
        nn_mod.Sequential = _Module
        nn_mod.functional = types.SimpleNamespace(mse_loss=lambda a, b: 0.0)
        optim_mod.LBFGS = object
        torch_mod.nn = nn_mod
        torch_mod.optim = optim_mod
        torch_mod.cuda = cuda_mod
        torch_mod.Tensor = _Tensor
        torch_mod.device = lambda name="cpu": name
        torch_mod.tensor = lambda data, **kwargs: data

        sys.modules["torch"] = torch_mod
        sys.modules["torch.nn"] = nn_mod
        sys.modules["torch.optim"] = optim_mod

    if importlib.util.find_spec("torchvision") is None and "torchvision" not in sys.modules:
        tv_mod = types.ModuleType("torchvision")
        tv_transforms = types.ModuleType("torchvision.transforms")
        tv_models = types.ModuleType("torchvision.models")
        tv_models.VGG19_Weights = types.SimpleNamespace(IMAGENET1K_V1="IMAGENET1K_V1")
        tv_models.vgg19 = lambda **kwargs: types.SimpleNamespace(features=None)
        tv_transforms.Compose = lambda ops: (lambda x: x)
        tv_transforms.Resize = lambda size: (lambda x: x)
        tv_transforms.ToTensor = lambda: (lambda x: x)
        tv_transforms.ToPILImage = lambda: (lambda x: x)
        tv_mod.transforms = tv_transforms
        tv_mod.models = tv_models

        sys.modules["torchvision"] = tv_mod
        sys.modules["torchvision.transforms"] = tv_transforms
        sys.modules["torchvision.models"] = tv_models

    if importlib.util.find_spec("multipart") is None and "multipart" not in sys.modules:
        _param_re = re.compile(rb'([A-Za-z0-9_.-]+)=("([^"]*)"|([^;\s]*))')

        def parse_options_header(value):
            if value is None:
                return b"", {}
            raw = value.encode("latin-1") if isinstance(value, str) else value
            parts = raw.split(b";", 1)
            main = parts[0].strip().lower()
            params = {}
            if len(parts) > 1:
                for match in _param_re.finditer(parts[1]):
                    key = match.group(1).lower()
                    val = match.group(3) if match.group(3) is not None else match.group(4)
                    params[key] = val
            return main, params

        class MultipartParser:
            def __init__(self, boundary, callbacks):
                self._boundary = boundary.encode("latin-1") if isinstance(boundary, str) else boundary
                self._callbacks = callbacks
                self._buf = bytearray()
                self._done = False

            def write(self, data):
                self._buf.extend(data)
                delim = b"--" + self._boundary
                if delim + b"--" in self._buf:
                    self._flush()

            def _flush(self):
                if self._done:
                    return
                self._done = True
                delim = b"--" + self._boundary
                segments = bytes(self._buf).split(delim)[1:]
                for segment in segments:
                    if segment.startswith(b"--"):
                        break
                    if segment.startswith(b"\r\n"):
                        segment = segment[2:]
                    if segment.endswith(b"\r\n"):
                        segment = segment[:-2]
                    if b"\r\n\r\n" not in segment:
                        continue
                    head, body = segment.split(b"\r\n\r\n", 1)
                    self._callbacks["on_part_begin"]()
                    for line in head.split(b"\r\n"):
                        if b":" not in line:
                            continue
                        name, val = line.split(b":", 1)
                        val = val.lstrip(b" \t")
                        self._callbacks["on_header_field"](name, 0, len(name))
                        self._callbacks["on_header_value"](val, 0, len(val))
                        self._callbacks["on_header_end"]()
                    self._callbacks["on_headers_finished"]()
                    if body:
                        self._callbacks["on_part_data"](body, 0, len(body))
                    self._callbacks["on_part_end"]()
                self._buf.clear()

            def finalize(self):
                if not self._done and self._buf:
                    self._flush()
                self._callbacks["on_end"]()

        multipart_mod = types.ModuleType("multipart")
        multipart_sub = types.ModuleType("multipart.multipart")
        multipart_mod.__version__ = "0.0.9"
        multipart_mod.MultipartParser = MultipartParser
        multipart_sub.parse_options_header = parse_options_header
        multipart_mod.multipart = multipart_sub

        sys.modules["multipart"] = multipart_mod
        sys.modules["multipart.multipart"] = multipart_sub


_install_minimal_stubs()
