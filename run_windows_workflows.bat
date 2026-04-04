@echo off
setlocal

set "PYTHON=.venv\Scripts\python.exe"
set "PYTHONUNBUFFERED=1"
set "TEAM_NAME=%~2"
if "%TEAM_NAME%"=="" set "TEAM_NAME=my-team"

set "EN_DATA=data\practice\english\dataset.posts&users.30.json"
set "EN_LABELS=data\practice\english\dataset.bots.30.txt"
set "FR_DATA=data\practice\french\dataset.posts&users.31.json"
set "FR_LABELS=data\practice\french\dataset.bots.31.txt"
set "EN_MODEL=models\english-best.joblib"
set "FR_MODEL=models\french-best.joblib"
set "PAN_AUX=data\self_collected\english\aux-manifest.pan19-en.json"
set "RUN_DIR=runs"
set "FOLDS=5"
set "OPTIMIZE_FOLDS=3"

rem Update EN_FINAL_MODEL and FR_FINAL_MODEL to the chosen optimize-run best-model artifacts before final scoring.
set "EN_FINAL_DATA=dataset.posts&users.7.json"
set "FR_FINAL_DATA=dataset.posts&users.8.json"
set "EN_FINAL_MODEL=%EN_MODEL%"
set "FR_FINAL_MODEL=%FR_MODEL%"

if not exist "%PYTHON%" (
  echo Python virtual environment not found at "%PYTHON%".
  echo Create it with: py -3.11 -m venv .venv
  echo Then install dependencies with: .\.venv\Scripts\python -m pip install -r requirements.lock
  exit /b 1
)

if not exist "models" mkdir models
if not exist "%RUN_DIR%" mkdir "%RUN_DIR%"

if "%~1"=="" goto :help
if /I "%~1"=="help" goto :help
if /I "%~1"=="train-en" goto :train_en
if /I "%~1"=="train-en-aux" goto :train_en_aux
if /I "%~1"=="train-fr" goto :train_fr
if /I "%~1"=="train-both" goto :train_both
if /I "%~1"=="optimize-en" goto :optimize_en
if /I "%~1"=="optimize-fr" goto :optimize_fr
if /I "%~1"=="optimize-both" goto :optimize_both
if /I "%~1"=="eval-en" goto :eval_en
if /I "%~1"=="eval-fr" goto :eval_fr
if /I "%~1"=="predict-en" goto :predict_en
if /I "%~1"=="predict-fr" goto :predict_fr
if /I "%~1"=="practice-en" goto :practice_en
if /I "%~1"=="practice-en-aux" goto :practice_en_aux
if /I "%~1"=="practice-fr" goto :practice_fr
if /I "%~1"=="practice-both" goto :practice_both
if /I "%~1"=="final-en" goto :final_en
if /I "%~1"=="final-fr" goto :final_fr
if /I "%~1"=="final-both" goto :final_both

echo Unknown action: %~1
echo.
goto :help

:train_en
call :run "%PYTHON%" -u -m bot_or_not.train --dataset-json "%EN_DATA%" --labels "%EN_LABELS%" --lang en --model-type auto --folds %FOLDS% --model-out "%EN_MODEL%"
exit /b %errorlevel%

:train_en_aux
call :run "%PYTHON%" -u -m bot_or_not.train --dataset-json "%EN_DATA%" --labels "%EN_LABELS%" --lang en --model-type auto --folds %FOLDS% --model-out "%EN_MODEL%" --aux-manifest "%PAN_AUX%"
exit /b %errorlevel%

:train_fr
call :run "%PYTHON%" -u -m bot_or_not.train --dataset-json "%FR_DATA%" --labels "%FR_LABELS%" --lang fr --model-type auto --folds %FOLDS% --model-out "%FR_MODEL%"
exit /b %errorlevel%

:train_both
call "%~f0" train-en-aux %TEAM_NAME%
if errorlevel 1 exit /b %errorlevel%
call "%~f0" train-fr %TEAM_NAME%
exit /b %errorlevel%

:optimize_en
call :run "%PYTHON%" -u -m bot_or_not.compete optimize --lang en --data-root data --run-dir "%RUN_DIR%" --folds %OPTIMIZE_FOLDS%
exit /b %errorlevel%

:optimize_fr
call :run "%PYTHON%" -u -m bot_or_not.compete optimize --lang fr --data-root data --run-dir "%RUN_DIR%" --folds %OPTIMIZE_FOLDS%
exit /b %errorlevel%

:optimize_both
call :run "%PYTHON%" -u -m bot_or_not.compete optimize --lang both --data-root data --run-dir "%RUN_DIR%" --folds %OPTIMIZE_FOLDS%
exit /b %errorlevel%

:eval_en
call :run "%PYTHON%" -u -m bot_or_not.evaluate --dataset-json "%EN_DATA%" --labels "%EN_LABELS%" --model "%EN_MODEL%"
exit /b %errorlevel%

:eval_fr
call :run "%PYTHON%" -u -m bot_or_not.evaluate --dataset-json "%FR_DATA%" --labels "%FR_LABELS%" --model "%FR_MODEL%"
exit /b %errorlevel%

:predict_en
call :run "%PYTHON%" -u -m bot_or_not.predict --dataset-json "%EN_DATA%" --model "%EN_MODEL%" --team-name "%TEAM_NAME%" --output "%TEAM_NAME%.detections.en.txt"
exit /b %errorlevel%

:predict_fr
call :run "%PYTHON%" -u -m bot_or_not.predict --dataset-json "%FR_DATA%" --model "%FR_MODEL%" --team-name "%TEAM_NAME%" --output "%TEAM_NAME%.detections.fr.txt"
exit /b %errorlevel%

:practice_en
call :run "%PYTHON%" -u -m bot_or_not.compete practice --lang en --dataset-json "%EN_DATA%" --labels "%EN_LABELS%" --run-dir "%RUN_DIR%" --team-name "%TEAM_NAME%" --folds %FOLDS%
exit /b %errorlevel%

:practice_en_aux
call :run "%PYTHON%" -u -m bot_or_not.compete practice --lang en --dataset-json "%EN_DATA%" --labels "%EN_LABELS%" --run-dir "%RUN_DIR%" --team-name "%TEAM_NAME%" --folds %FOLDS% --aux-manifest "%PAN_AUX%"
exit /b %errorlevel%

:practice_fr
call :run "%PYTHON%" -u -m bot_or_not.compete practice --lang fr --dataset-json "%FR_DATA%" --labels "%FR_LABELS%" --run-dir "%RUN_DIR%" --team-name "%TEAM_NAME%" --folds %FOLDS%
exit /b %errorlevel%

:practice_both
call :run "%PYTHON%" -u -m bot_or_not.compete practice --lang both --dataset-json-en "%EN_DATA%" --labels-en "%EN_LABELS%" --dataset-json-fr "%FR_DATA%" --labels-fr "%FR_LABELS%" --run-dir "%RUN_DIR%" --team-name "%TEAM_NAME%" --folds %FOLDS%
exit /b %errorlevel%

:final_en
if not exist "%EN_FINAL_DATA%" (
  echo Expected English final dataset at "%EN_FINAL_DATA%".
  exit /b 1
)
if not exist "%EN_FINAL_MODEL%" (
  echo Update EN_FINAL_MODEL in run_windows_workflows.bat before running final-en.
  exit /b 1
)
call :run "%PYTHON%" -u -m bot_or_not.compete final --lang en --dataset-json "%EN_FINAL_DATA%" --model "%EN_FINAL_MODEL%" --team-name "%TEAM_NAME%" --run-dir "%RUN_DIR%"
exit /b %errorlevel%

:final_fr
if not exist "%FR_FINAL_DATA%" (
  echo Expected French final dataset at "%FR_FINAL_DATA%".
  exit /b 1
)
if not exist "%FR_FINAL_MODEL%" (
  echo Update FR_FINAL_MODEL in run_windows_workflows.bat before running final-fr.
  exit /b 1
)
call :run "%PYTHON%" -u -m bot_or_not.compete final --lang fr --dataset-json "%FR_FINAL_DATA%" --model "%FR_FINAL_MODEL%" --team-name "%TEAM_NAME%" --run-dir "%RUN_DIR%"
exit /b %errorlevel%

:final_both
if not exist "%EN_FINAL_DATA%" (
  echo Expected English final dataset at "%EN_FINAL_DATA%".
  exit /b 1
)
if not exist "%FR_FINAL_DATA%" (
  echo Expected French final dataset at "%FR_FINAL_DATA%".
  exit /b 1
)
if not exist "%EN_FINAL_MODEL%" (
  echo Update EN_FINAL_MODEL in run_windows_workflows.bat before running final-both.
  exit /b 1
)
if not exist "%FR_FINAL_MODEL%" (
  echo Update FR_FINAL_MODEL in run_windows_workflows.bat before running final-both.
  exit /b 1
)
call :run "%PYTHON%" -u -m bot_or_not.compete final --lang both --dataset-json-en "%EN_FINAL_DATA%" --model-en "%EN_FINAL_MODEL%" --dataset-json-fr "%FR_FINAL_DATA%" --model-fr "%FR_FINAL_MODEL%" --team-name "%TEAM_NAME%" --run-dir "%RUN_DIR%"
exit /b %errorlevel%

:help
echo Usage: run_windows_workflows.bat ^<action^> [team-name]
echo.
echo Actions:
echo   train-en         Train English on practice data only.
echo   train-en-aux     Train English with PAN 2019 auxiliary data.
echo   train-fr         Train French on practice data only.
echo   train-both       Train English with PAN aux, then French.
echo   optimize-en      Official-first English competition training.
echo   optimize-fr      Official-first French competition training.
echo   optimize-both    Official-first bilingual competition training.
echo   eval-en          Evaluate the saved English model on labeled practice data.
echo   eval-fr          Evaluate the saved French model on labeled practice data.
echo   predict-en       Write an English detections file from the saved model.
echo   predict-fr       Write a French detections file from the saved model.
echo   practice-en      Full English practice workflow without auxiliary data.
echo   practice-en-aux  Full English practice workflow with PAN auxiliary data.
echo   practice-fr      Full French practice workflow.
echo   practice-both    Full bilingual practice workflow.
echo   final-en         Score an unlabeled English final dataset.
echo   final-fr         Score an unlabeled French final dataset.
echo   final-both       Score unlabeled English and French final datasets.
echo.
echo Examples:
echo   run_windows_workflows.bat train-en-aux
echo   run_windows_workflows.bat optimize-both
echo   run_windows_workflows.bat practice-en-aux my-team
echo   run_windows_workflows.bat train-both
exit /b 0

:run
echo.
echo [command] %*
call %*
exit /b %errorlevel%
