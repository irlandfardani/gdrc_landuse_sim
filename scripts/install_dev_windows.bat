@echo off
REM ============================================================================
REM  GDRC Landuse/Landcover Prediction - instalasi mode pengembangan (Windows)
REM  Membuat junction dari folder plugin QGIS ke folder kode di repositori ini,
REM  sehingga setiap perubahan kode langsung terbaca lewat Plugin Reloader.
REM  Tidak memerlukan hak administrator.
REM ============================================================================
setlocal
set "SRC=%~dp0..\gdrc_landuse_sim"

REM QGIS 3.x memakai profil QGIS3; QGIS 4.x memakai profil QGIS4
set "PROFILE=QGIS3"
if /I "%~1"=="qgis4" set "PROFILE=QGIS4"
set "PLUGDIR=%APPDATA%\QGIS\%PROFILE%\profiles\default\python\plugins"
set "DST=%PLUGDIR%\gdrc_landuse_sim"

if not exist "%PLUGDIR%" mkdir "%PLUGDIR%"
if exist "%DST%" (
  echo Folder plugin sudah ada:
  echo   %DST%
  echo Hapus atau ganti nama folder tersebut dulu bila ingin membuat tautan baru.
  pause
  exit /b 1
)

mklink /J "%DST%" "%SRC%"
if errorlevel 1 (
  echo Gagal membuat junction.
  pause
  exit /b 1
)
echo.
echo Selesai. Buka QGIS ^> Plugins ^> Manage and Install Plugins ^> Installed,
echo lalu centang "GDRC Landuse/Landcover Prediction". Pasang juga plugin "Plugin Reloader"
echo agar perubahan kode dapat dimuat ulang tanpa menutup QGIS.
pause
