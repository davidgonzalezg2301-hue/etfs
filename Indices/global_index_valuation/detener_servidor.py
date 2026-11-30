"""
Detiene el Terminal Cuantitativo de Indices en segundo plano (puerto 8504).
"""

import os
import subprocess
import sys


def stop_engine():
    try:
        ps_cmd = (
            "$conns = Get-NetTCPConnection -LocalPort 8504 -ErrorAction SilentlyContinue; "
            "if ($conns) { "
            "   $pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique; "
            "   foreach ($p in $pids) { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue }; "
            "   [System.Windows.Forms.MessageBox]::Show('El Terminal Cuantitativo de Indices ha sido detenido correctamente.', 'Terminal de Indices', 'OK', 'Information') "
            "} else { "
            "   [System.Windows.Forms.MessageBox]::Show('El servidor de Indices ya no estaba en ejecucion.', 'Terminal de Indices', 'OK', 'Information') "
            "}"
        )
        full_ps = f"Add-Type -AssemblyName System.Windows.Forms; {ps_cmd}"
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", full_ps],
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
    except Exception as e:
        print(f"Error al detener el servidor: {e}", file=sys.stderr)


if __name__ == "__main__":
    stop_engine()
