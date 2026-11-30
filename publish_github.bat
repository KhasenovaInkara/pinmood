@echo off
cd /d "%~dp0"
title PinMood - publish to GitHub
set REPO=pinmood

where git >nul 2>nul || (echo [ERROR] Git not found. Install: winget install --id Git.Git -e & pause & exit /b 1)
where gh  >nul 2>nul || (echo [ERROR] GitHub CLI not found. Install: winget install --id GitHub.cli -e & pause & exit /b 1)
gh auth status >nul 2>nul || (echo [ERROR] Not logged in. Run: gh auth login & pause & exit /b 1)

for /f "delims=" %%i in ('gh api user --jq .login') do set GHUSER=%%i
echo [1/4] GitHub account: %GHUSER%

git config user.name  >nul 2>nul || git config --global user.name "%GHUSER%"
git config user.email >nul 2>nul || git config --global user.email "%GHUSER%@users.noreply.github.com"

if not exist ".git" (
  echo [2/4] Creating local git repository ...
  git init -b main
) else (
  echo [2/4] Local git repository already exists
)

echo [3/4] Committing files (saved_model weights are excluded by .gitignore) ...
git add -A
git commit -q -m "PinMood: sentiment analysis of Pinduoduo reviews (BERT vs TF-IDF + LogReg, FastAPI + web UI)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01UwbGFhc2pESPbxv7Urbgid"

echo [4/4] Creating GitHub repository %GHUSER%/%REPO% and pushing ...
git remote get-url origin >nul 2>nul
if errorlevel 1 (
  gh repo create %REPO% --public --source . --remote origin --push --description "PinMood: sentiment analytics of Chinese marketplace reviews with fine-tuned BERT (FastAPI + web UI). Course project, Deep Learning."
  if errorlevel 1 ( echo [ERROR] Could not create repo. Maybe %REPO% already exists on your account. & pause & exit /b 1 )
) else (
  git push -u origin main
  if errorlevel 1 ( echo [ERROR] Push failed. & pause & exit /b 1 )
)

echo.
echo ===== DONE =====
gh repo view --json url --jq .url
echo.
pause
