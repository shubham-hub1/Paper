@echo off
REM ==================================================================
REM  Double-click this file. It runs the WOW / S-UNIWARD comparison and
REM  puts every result you need into one folder: SEND_TO_CLAUDE
REM ==================================================================
cd /d "%~dp0"
set "OLD=E:\alhorithm abdul\vsteg\vsteg"

echo.
echo === Preparing ===
if exist "videos\akiyo_cif.y4m" goto have_videos
if not exist "%OLD%\videos\akiyo_cif.y4m" goto no_videos
echo Copying your 20 videos from the old folder. This takes a minute...
xcopy "%OLD%\videos" "videos\" /E /I /Y /Q 1>NUL
:have_videos
if exist "results_detect\feat_cover.npz" goto have_results
if not exist "%OLD%\results_detect\feat_cover.npz" goto have_results
echo Copying your saved results from the old folder...
xcopy "%OLD%\results_detect" "results_detect\" /E /I /Y /Q 1>NUL
:have_results

echo.
echo === Step 1 of 2: detection test, about 1 hour. Keep this window open. ===
python steg_detect.py --videos videos --clips-per-video 20 --settings uniform,hill,wow,suniward,adaptive_g0,adaptive_g10 --workers 4
if errorlevel 1 goto failed

echo.
echo === Step 2 of 2: quality test, about 5 minutes ===
for %%v in (akiyo coastguard foreman hall_monitor mobile news) do python eval.py --video videos\%%v_cif.y4m --frames 31 --modes wow,suniward --out baselines_fid\%%v
if errorlevel 1 goto failed

echo.
echo === Collecting the results ===
if not exist SEND_TO_CLAUDE mkdir SEND_TO_CLAUDE
copy /Y results_detect\pe.csv SEND_TO_CLAUDE\ 1>NUL
copy /Y results_detect\pe_folds.csv SEND_TO_CLAUDE\ 1>NUL
for %%v in (akiyo coastguard foreman hall_monitor mobile news) do copy /Y baselines_fid\%%v\metrics.csv SEND_TO_CLAUDE\metrics_%%v.csv 1>NUL
echo.
echo DONE. The folder SEND_TO_CLAUDE is opening now.
echo Attach all 8 files from it in the chat.
explorer SEND_TO_CLAUDE
pause
exit /b 0

:no_videos
echo.
echo I could not find your videos.
echo Copy your "videos" folder (the one with akiyo_cif.y4m and the other .y4m files)
echo into this folder, next to RUN_COMPARISON.bat, then double-click this file again.
pause
exit /b 1

:failed
echo.
echo Something went wrong. Take a screenshot of this window and send it in the chat.
echo You can double-click this file again: finished parts are saved and will be skipped.
pause
exit /b 1
