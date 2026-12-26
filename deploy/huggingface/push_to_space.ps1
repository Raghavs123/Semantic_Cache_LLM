# Push this project to a Hugging Face Space (Docker type).
# NOTE: Docker Spaces need a paid (PRO) Hugging Face plan. The free route is
# deploy/static-space/push_static_space.ps1 (a static results page).
#
# Why a script? A Space needs a settings block at the top of README.md. We keep that block
# out of the GitHub README, so this script makes a temporary copy of the project, puts the
# block on top, and pushes THAT copy to the Space. Your GitHub repo is not touched.
#
# Before the first run:
#   1. Create a Space on huggingface.co (New Space -> SDK: Docker -> Blank, CPU basic, public).
#   2. Make a token: Settings -> Access Tokens -> role "write". Keep it secret.
#   3. Run from the repo root:
#        .\deploy\huggingface\push_to_space.ps1 -SpaceId "YOUR_USERNAME/semantic-faq-cache"
#      Git will ask for your username and, as the password, the token.
#
# Template: not run while it was written (no Space account was used).

param(
    [Parameter(Mandatory = $true)][string]$SpaceId,
    [string]$Message = "Update from GitHub repo"
)

$ErrorActionPreference = "Stop"
$repo = (Get-Location).Path
if (-not (Test-Path "$repo\Dockerfile")) { throw "Run this from the repo root (the folder with the Dockerfile)." }

$tmp = Join-Path $env:TEMP ("space-push-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null

# copy only tracked files, so .venv, .env, logs and caches are never uploaded
git -C $repo archive --format=tar HEAD | tar -x -C $tmp
# (note: git archive uses the last COMMIT. Commit your changes first.)

$header = Get-Content "$repo\deploy\huggingface\SPACE_README_HEADER.md" -Raw
$readme = Get-Content "$tmp\README.md" -Raw
Set-Content -Path "$tmp\README.md" -Value ($header + "`n" + $readme) -Encoding utf8 -NoNewline

Push-Location $tmp
try {
    git init -q -b main
    git add -A
    git -c user.name="deploy" -c user.email="deploy@example.com" commit -q -m $Message
    git remote add space "https://huggingface.co/spaces/$SpaceId"
    git push --force space main
} finally {
    Pop-Location
    Remove-Item -Recurse -Force $tmp
}
Write-Host "Done. Watch the build log at https://huggingface.co/spaces/$SpaceId"
