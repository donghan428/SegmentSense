@echo off
REM 单图测试 — 拖拽图片到此脚本即可运行
REM Usage: drag image file onto this script
python "%~dp0test_image.py" %1 --save "%~dpn1_debug"
pause
