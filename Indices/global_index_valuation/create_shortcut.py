# -*- coding: utf-8 -*-
"""
CREADOR DE ACCESOS DIRECTOS SILENCIOSOS PARA EL ESCRITORIO
Genera o actualiza los accesos directos en el Escritorio:
1. Terminal Indices.lnk (Lanzador 100% invisible en segundo plano)
2. Detener Terminal Indices.lnk (Detenedor instantaneo del puerto 8504)
"""

import os
import subprocess
import sys


def create_desktop_shortcuts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    launch_vbs = os.path.join(base_dir, "launch_silent.vbs")
    stop_vbs = os.path.join(base_dir, "stop_silent.vbs")
    wscript_exe = os.path.join(os.environ.get("SystemRoot", "C:\\windows"), "system32", "wscript.exe")

    desktop = os.path.join(os.environ.get("USERPROFILE", "C:\\Users\\david"), "Desktop")
    shortcut_launch = os.path.join(desktop, "Terminal Indices.lnk")
    shortcut_stop = os.path.join(desktop, "Detener Terminal Indices.lnk")

    ps_script = f"""
$wsh = New-Object -ComObject WScript.Shell
$s1 = $wsh.CreateShortcut('{shortcut_launch}')
$s1.TargetPath = '{wscript_exe}'
$s1.Arguments = '"{launch_vbs}"'
$s1.WorkingDirectory = '{base_dir}'
$s1.Description = 'Terminal Cuantitativo de Indices y ETFs Globales (localhost:8504)'
$s1.IconLocation = '$env:SystemRoot\\System32\\shell32.dll,220'
$s1.Save()

$s2 = $wsh.CreateShortcut('{shortcut_stop}')
$s2.TargetPath = '{wscript_exe}'
$s2.Arguments = '"{stop_vbs}"'
$s2.WorkingDirectory = '{base_dir}'
$s2.Description = 'Detener el Terminal Cuantitativo de Indices (localhost:8504)'
$s2.IconLocation = '$env:SystemRoot\\System32\\shell32.dll,131'
$s2.Save()
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True)

    ok_launch = os.path.exists(shortcut_launch)
    ok_stop = os.path.exists(shortcut_stop)
    print(f"[ACCESO DIRECTO LANZADOR]: {'OK' if ok_launch else 'ERROR'}")
    print(f"[ACCESO DIRECTO DETENER]: {'OK' if ok_stop else 'ERROR'}")
    return ok_launch and ok_stop


if __name__ == "__main__":
    create_desktop_shortcuts()
