"""Assemble a Windows x64 workspace without editing the system or user's Codex config."""
import argparse
import hashlib
import io
from pathlib import Path
import shutil
import urllib.request
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MCP_REV = "b9ab3899e0f1fa493390b1fd6d54aa2e464ecdf1"
MCP_URL = f"https://codeload.github.com/googlecolab/colab-mcp/zip/{MCP_REV}"
UV_SHA = "bf2aa77b0798ddc74520593c4a89f37deca603761eec08a792587a934f42ecb3"
UV_URL = ("https://files.pythonhosted.org/packages/bf/58/"
          "06a44d31faa6c149eb8ff52b5f8788a1a7ab49a99600d648c49c96d0f53d/"
          "uv-0.14.0-py3-none-win_amd64.whl")
MCP_FILES = {
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "README.md": "f0b5b8917ddcbb8e95291ca25b05ca6ffa3b8a682461a469aa338b4350f52c45",
    "pyproject.toml": "b5b7fea9ec0c979bea9f2f9571a9d15796725fd44f53b03f0a49a0cd37d3a59a",
    "uv.lock": "70d40c68681cb9204c7abc2485cc1f3a8c544ade20abdafea3df9c25589bcb85",
    "src/colab_mcp/__init__.py": "2487d593bf29859772a2e51de6502ecafb8f63d2e09028a3b05ce90b139f98c0",
    "src/colab_mcp/session.py": "89c4986f90f3d12b5ca4baa0806ed13c954478e9e8b6d95dd38fb669cf457a96",
    "src/colab_mcp/websocket_server.py": "c3e208e8af183409f2b2d44030f550ab21ccfea900b63d9c4c98ddf4beb1f1ce",
}
COLAB_URL = ("https://colab.research.google.com/github/nutmiguelelias-blip/"
             "hzv-video-codec/blob/158ec600682ad8e19541136469c5d7053518e1e1/"
             "experiments/colab/HZV_Movil.ipynb")


def checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("La huella de una dependencia no coincide con su versión fijada.")
    return data


def archive(url, local, digest=None):
    if local:
        data = local.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as source:
            data = source.read()
    return zipfile.ZipFile(io.BytesIO(checked(data, digest) if digest else data))


def add(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def package(out, mcp=None, uv=None):
    out.mkdir(parents=True, exist_ok=True)
    directory = out / "HZV-Windows"
    directory.mkdir()
    tools = directory / "herramientas"
    with archive(MCP_URL, mcp) as source:
        for name, digest in MCP_FILES.items():
            contents = source.read(f"colab-mcp-{MCP_REV}/{name}")
            add(tools / "google-colab-mcp" / name, checked(contents, digest))
    with archive(UV_URL, uv, UV_SHA) as wheel:
        add(tools / "uv.exe", wheel.read("uv-0.14.0.data/scripts/uv.exe"))
        for lic in ("LICENSE-APACHE", "LICENSE-MIT"):
            add(tools / "uv" / lic, wheel.read("uv-0.14.0.dist-info/licenses/" + lic))
    add(directory / "INICIAR.cmd", (HERE / "INICIAR.cmd").read_text().replace("\n", "\r\n").encode("ascii"))
    add(directory / "COLAB-DIRECTO.url", f"[InternetShortcut]\r\nURL={COLAB_URL}\r\n".encode("ascii"))
    add(directory / "LEEME.txt", (HERE / "README.md").read_text(encoding="utf-8").encode("utf-8-sig"))
    add(tools / "iniciar.py", (HERE / "iniciar.py").read_bytes())
    workspace = directory / "HZV"
    workspace.mkdir()
    shutil.copyfile(HERE / "CONTINUAR.md", workspace / "CONTINUAR.md")
    for path in ["LICENSE", "LICENSE-Apache-2.0-previous.txt", "AUTHORS.md",
                 "experiments/colab/HZV_Movil.ipynb", "experiments/colab/HZV_GPU.ipynb",
                 "experiments/colab/hzv_colab.py", "experiments/colab/README.md",
                 "docs/research/HYPOTHESES.md", "docs/research/references.bib",
                 "docs/research/results/RESULTADOS.md", "docs/research/results/clips.csv",
                 "docs/research/results/curves.png"]:
        add(workspace / path, (ROOT / path).read_bytes())
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    manifest = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(directory).as_posix()}\n"
                       for p in files)
    add(directory / "SHA256SUMS.txt", manifest.encode("utf-8"))
    target = out / "HZV-Windows.zip"
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for file in files + [directory / "SHA256SUMS.txt"]:
            info = zipfile.ZipInfo(file.relative_to(out).as_posix(), (2026, 12, 26, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, file.read_bytes())
    print(target, target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--mcp-zip", type=Path)
    parser.add_argument("--uv-wheel", type=Path)
    args = parser.parse_args()
    package(args.output, args.mcp_zip, args.uv_wheel)
