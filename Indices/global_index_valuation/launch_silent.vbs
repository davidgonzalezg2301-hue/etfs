' Lanzador VBS 100% invisible para el Terminal Cuantitativo de Indices
Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
currentDir = fso.GetParentFolderName(WScript.ScriptFullName)

pythonwCmd = "pythonw.exe """ & currentDir & "\launcher_background.py"""
WshShell.CurrentDirectory = currentDir
WshShell.Run pythonwCmd, 0, False
