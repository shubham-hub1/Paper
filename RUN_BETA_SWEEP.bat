@echo off
REM ==================================================================
REM  Double-click this file. It tests different values of beta (the
REM  motion discount) and puts the results into: SEND_TO_CLAUDE_BETA
REM ==================================================================
cd /d "%~dp0"
set "OLD=E:\alhorithm abdul\vsteg\vsteg"

echo.
echo === Preparing ===
if exist "videos\akiyo_cif.y4m" goto have_videos
if not exist "%OLD%\videos\akiyo_cif.y4m" goto no_videos
echo Copying your videos from the old folder. This takes a minute...
xcopy "%OLD%\videos" "videos\" /E /I /Y /Q 1>NUL
:have_videos
if exist "results_detect\feat_cover.npz" goto have_results
if not exist "%OLD%\results_detect\feat_cover.npz" goto have_results
echo Copying your saved results from the old folder...
xcopy "%OLD%\results_detect" "results_detect\" /E /I /Y /Q 1>NUL
:have_results

echo.
echo === Step 1 of 2: picture quality for each beta, about 10 minutes ===
for %%b in (0 0.5 1 2 4) do for %%v in (akiyo coastguard foreman hall_monitor mobile news) do python eval.py --video videos\%%v_cif.y4m --frames 31 --modes adaptive --gamma 10 --beta %%b --alphas 0.1,0.4 --no-vmaf --out beta_fid\b%%b_%%v
if errorlevel 1 goto failed

echo.
echo === Step 2 of 2: detection test for each beta, about 1 hour. Keep this window open. ===
python steg_detect.py --videos videos --clips-per-video 20 --settings hill,adaptive_g10,beta0_g10,beta0.5_g10,beta2_g10,beta4_g10 --alphas 0.1,0.4 --workers 4
if errorlevel 1 goto failed

echo.
echo === Collecting the results ===
if not exist SEND_TO_CLAUDE_BETA mkdir SEND_TO_CLAUDE_BETA
python collect_beta.py SEND_TO_CLAUDE_BETA\beta_fidelity.csv
copy /Y results_detect\pe.csv SEND_TO_CLAUDE_BETA\pe_beta.csv 1>NUL
copy /Y results_detect\pe_folds.csv SEND_TO_CLAUDE_BETA\pe_folds_beta.csv 1>NUL
echo.
echo DONE. The folder SEND_TO_CLAUDE_BETA is opening now.
echo Attach all 3 files from it in the chat.
explorer SEND_TO_CLAUDE_BETA
pause
exit /b 0

:no_videos
echo.
echo I could not find your videos.
echo Copy your "videos" folder (the one with akiyo_cif.y4m and the other .y4m files)
echo into this folder, next to RUN_BETA_SWEEP.bat, then double-click this file again.
pause
exit /b 1

:failed
echo.
echo Something went wrong. Take a screenshot of this window and send it in the chat.
echo You can double-click this file again: finished parts are saved and will be skipped.
pause
exit /b 1
