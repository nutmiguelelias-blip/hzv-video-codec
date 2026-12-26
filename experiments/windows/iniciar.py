"""Windows launcher. No credentials and no Colab VM calls during setup."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import tomllib
from urllib.parse import urlencode, quote


PROMPT = (
    "Continúa HZV desde esta carpeta de Windows. Lee CONTINUAR.md y usa el "
    "servidor MCP hzv_colab para abrir la conexión oficial de Google Colab. "
    "Busca primero el informe ya generado en la sesión H100. No crees otra "
    "máquina ni repitas la prueba sin mi autorización. Informa en español."
)
HEADER = "# HZV-Colab Windows 1"


def desktop_uri(project):
    query = urlencode({"path": str(project), "prompt": PROMPT}, quote_via=quote)
    return "codex://threads/new?" + query


def project_configuration(server):
    return (
        HEADER + "\n"
        "[features]\nmcp_tool_list_changed = true\n\n"
        "[mcp_servers.hzv_colab]\n"
        f"command = {json.dumps(str(server), ensure_ascii=False)}\n"
        "startup_timeout_sec = 90\n"
        "tool_timeout_sec = 300\n"
    )


def write_config(project, server):
    config = project / ".codex" / "config.toml"
    rendered = project_configuration(server)
    parsed = tomllib.loads(rendered)
    if parsed["mcp_servers"]["hzv_colab"]["command"] != str(server):
        raise ValueError("La ruta local del servidor no coincide")
    config.parent.mkdir(exist_ok=True)
    if config.exists():
        if config.read_text(encoding="utf-8") == rendered:
            return
        raise RuntimeError("Existe una configuracion distinta. Se ha conservado. Extrae el ZIP en otra carpeta.")
    with config.open("x", encoding="utf-8", newline="\n") as f:
        f.write(rendered)


async def verify_server(server):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=str(server), args=[])
    async with asyncio.timeout(75):
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as client:
                info = await client.initialize()
                names = {tool.name for tool in (await client.list_tools()).tools}
                if info.serverInfo.name != "ColabMCP" or "open_colab_browser_connection" not in names:
                    raise RuntimeError("El conector no anuncio la herramienta esperada de Google Colab.")
    print("  OK - Google Colab MCP responde en este equipo.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Do not open any app or browser.")
    args = parser.parse_args()
    if sys.platform != "win32":
        raise SystemExit("Este iniciador es para Windows.")
    project = Path(__file__).resolve().parents[1] / "HZV"
    server = Path(sys.executable).with_name("colab-mcp.exe")
    if not server.is_file() or not (project / "CONTINUAR.md").is_file():
        raise SystemExit("Faltan componentes del paquete HZV.")
    asyncio.run(verify_server(server))
    write_config(project, server)
    if args.check:
        print("  Prueba local completada. Sin navegador ni GPU.")
        return
    print("  Se solicitara abrir un chat LOCAL en Codex.")
    print("  Revisa la carpeta HZV y pulsa Enviar en el mensaje preparado.")
    print("  En Google, selecciona tu cuenta de Colab y manten abierta la pestana.")
    print("  Si no se abre la app, abre la carpeta HZV en Codex y lee CONTINUAR.md.")
    try:
        os.startfile(desktop_uri(project))
    except OSError:
        print("  Windows no pudo abrir Codex. Abre COLAB-DIRECTO.url para usar tu navegador.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
