# Push the static showcase page to a Hugging Face Space (SDK: Static, free).
#
# Before the first run:
#   1. Create the Space: New Space -> SDK "Static" -> Blank -> Public.
#   2. Make a token: Settings -> Access Tokens -> role "write".
#   3. From the repo root:
#        .\deploy\static-space\push_static_space.ps1 -SpaceId "YOUR_USERNAME/semantic-faq-cache"
#      Git asks for your username and, as the password, the token.
#
# It uploads only index.html and README.md (the Space settings) from this folder.
# To refresh the numbers first:  python deploy/static-space/build.py
#
# Template: not run while it was written (no Space account was used).

param(
    [Parameter(Mandatory = $true)][string]$SpaceId,
    [string]$Message = "Update showcase page"
)

$ErrorActionPreference = "Stop"
$src = Join-Path (Get-Location).Path "deploy\static-space"
foreach ($f in "index.html", "README.md") {
    if (-not (Test-Path (Join-Path $src $f))) { throw "Missing $f. Run this from the repo root." }
}

$tmp = Join-Path $env:TEMP ("space-static-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
Copy-Item (Join-Path $src "index.html") $tmp
Copy-Item (Join-Path $src "README.md") $tmp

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
Write-Host "Done. Open https://huggingface.co/spaces/$SpaceId"
