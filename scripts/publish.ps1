param([switch]$ManualRemote)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE" }
}
Invoke-Checked python @('-m','pip','install','-e','.[dev]')
Invoke-Checked python @('-m','pytest','-q')
if (-not (Test-Path .git)) { Invoke-Checked git @('init','-b','main') }
Invoke-Checked git @('add','--','.gitignore','.github','pyproject.toml','README.md','AUDIT.md','scripts','src','tests')
Invoke-Checked git @('diff','--cached','--check')
git rev-parse --verify HEAD *> $null
if ($LASTEXITCODE -ne 0) { Invoke-Checked git @('-c','user.name=frostmoon-rui','commit','-m','Release GMN Bot Autonomy 0.1.0') }
git remote get-url origin *> $null
if ($LASTEXITCODE -ne 0) {
    if ($ManualRemote) {
        Invoke-Checked git @('remote','add','origin','https://github.com/frostmoon-rui/gmn_bot_autonomy.git')
        Invoke-Checked git @('push','-u','origin','main')
    } else {
        Invoke-Checked gh @('repo','create','frostmoon-rui/gmn_bot_autonomy','--public','--source=.','--remote=origin','--push')
    }
}
Invoke-Checked git @('push','-u','origin','main')
git rev-parse --verify refs/tags/v0.1.0 *> $null
if ($LASTEXITCODE -ne 0) { Invoke-Checked git @('tag','v0.1.0') }
Invoke-Checked git @('push','origin','refs/tags/v0.1.0')
Invoke-Checked git @('ls-remote','origin','refs/heads/main','refs/tags/v0.1.0')
