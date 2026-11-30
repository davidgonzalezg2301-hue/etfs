"""
Lanzador en segundo plano para el Terminal Cuantitativo de Indices y ETFs.
Ejecuta Streamlit de forma totalmente invisible (sin ventana de consola cmd ni terminal)
usando pythonw.exe, verifica la disponibilidad del puerto 8504 y abre el navegador por defecto.
"""

import os
import subprocess
import sys
import time
import urllib.request
import webbrowser


def is_server_running(url="http://127.0.0.1:8504"):
    """Comprueba si el servidor Streamlit ya está activo y respondiendo."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "GlobalIndexLauncher"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def kill_process_on_port(port=8504):
    """Libera el puerto 8504 si hay un proceso colgado o previo."""
    try:
        ps_cmd = (
            f"$conn = Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue; "
            "if ($conn) { Stop-Process -Id $conn.OwningProcess -Force -ErrorAction SilentlyContinue }"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
    except Exception:
        pass


def launch_background_engine():
    project_dir = os.path.abspath(os.path.dirname(__file__))
    os.chdir(project_dir)

    target_url = "http://localhost:8504"

    # Si ya está activo, simplemente abrimos el navegador y salimos
    if is_server_running(target_url):
        webbrowser.open(target_url)
        return

    # Si hay un proceso zombie en el puerto que no responde, lo liberamos
    kill_process_on_port(8504)
    time.sleep(0.5)

    # Localizar pythonw.exe en el mismo directorio de Python
    python_dir = os.path.dirname(sys.executable)
    pythonw_path = os.path.join(python_dir, "pythonw.exe")
    if not os.path.exists(pythonw_path):
        pythonw_path = sys.executable

    # Iniciar Streamlit en segundo plano absoluto sin consola
    creation_flags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
    )

    cmd = [
        pythonw_path,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.port",
        "8504",
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
        "--server.runOnSave",
        "true",
    ]

    log_file_path = os.path.join(project_dir, "server.log")
    log_file = open(log_file_path, "a", encoding="utf-8")

    subprocess.Popen(
        cmd,
        cwd=project_dir,
        creationflags=creation_flags,
        close_fds=True,
        stdout=log_file,
        stderr=log_file,
        stdin=subprocess.DEVNULL,
    )

    # Esperar hasta que el servidor responda (máximo 15 segundos)
    for _ in range(30):
        time.sleep(0.5)
        if is_server_running(target_url):
            break

    # Abrir navegador
    webbrowser.open(target_url)


if __name__ == "__main__":
    launch_background_engine()
