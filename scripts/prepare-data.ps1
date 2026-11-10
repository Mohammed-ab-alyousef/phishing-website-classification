$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$rawPath = Join-Path $repoRoot 'data/raw/bank-additional-full.csv'
$splitDir = Join-Path $repoRoot 'data/splits'
$processedDir = Join-Path $repoRoot 'data/processed'
New-Item -ItemType Directory -Force -Path $splitDir,$processedDir | Out-Null
$rows = @(Import-Csv -LiteralPath $rawPath -Delimiter ';')
$features = @($rows[0].PSObject.Properties.Name | Where-Object { $_ -notin @('duration','y') })
if ($rows.Count -ne 41188 -or $features.Count -ne 19) { throw 'Unexpected source schema or size.' }
$sha = [System.Security.Cryptography.SHA256]::Create()
function Get-TextHash([string]$value) {
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($value)
    return ([BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-','').ToLowerInvariant()
}
$groups = @{}
$metadata = [System.Collections.Generic.List[object]]::new()
for ($i=0; $i -lt $rows.Count; $i++) {
    $row = $rows[$i]
    if ($row.y -notin @('yes','no')) { throw 'Invalid target.' }
    $values = @($features | ForEach-Object { $row.$_ })
    $key = Get-TextHash (ConvertTo-Json -InputObject $values -Compress)
    if (-not $groups.ContainsKey($key)) {
        $groups[$key] = [pscustomobject]@{ key=$key; indices=[System.Collections.Generic.List[int]]::new(); yes=0; no=0; order=(Get-TextHash "42:$key"); split='' }
    }
    $g = $groups[$key]
    $g.indices.Add($i)
    if ($row.y -eq 'yes') { $g.yes++ } else { $g.no++ }
    $metadata.Add([pscustomobject]@{ source_row_id=$i; group_id=$key; split=''; y=$row.y })
}
foreach ($stratum in @('yes','no','mixed')) {
    $selected = @($groups.Values | Where-Object {
        $label = if ($_.yes -gt 0 -and $_.no -gt 0) {'mixed'} elseif ($_.yes -gt 0) {'yes'} else {'no'}
        $label -eq $stratum
    } | Sort-Object order,key)
    $total = 0
    foreach ($g in $selected) { $total += $g.indices.Count }
    $seen = 0
    foreach ($g in $selected) {
        $midpoint = $seen + $g.indices.Count / 2.0
        $g.split = if ($midpoint -le $total*0.6) {'train'} elseif ($midpoint -le $total*0.8) {'validation'} else {'test'}
        foreach ($idx in $g.indices) { $metadata[$idx].split = $g.split }
        $seen += $g.indices.Count
    }
}
$columns = $features + @('y')
$rows | Select-Object -Property $columns | Export-Csv -LiteralPath (Join-Path $processedDir 'bank-project.csv') -NoTypeInformation -Encoding utf8
$counts = [ordered]@{}
foreach ($partition in @('train','validation','test')) {
    $indices = @($metadata | Where-Object split -eq $partition)
    $partRows = @($indices | ForEach-Object { $rows[$_.source_row_id] })
    $partRows | Select-Object -Property $columns | Export-Csv -LiteralPath (Join-Path $splitDir "$partition.csv") -NoTypeInformation -Encoding utf8
    $counts[$partition] = [ordered]@{ rows=$partRows.Count; yes=@($partRows | Where-Object y -eq 'yes').Count; no=@($partRows | Where-Object y -eq 'no').Count; groups=@($indices.group_id | Sort-Object -Unique).Count }
}
$metadata | Export-Csv -LiteralPath (Join-Path $splitDir 'row-mapping.csv') -NoTypeInformation -Encoding utf8
if (@($metadata | Where-Object { $_.split -notin @('train','validation','test') }).Count -gt 0) { throw 'Unassigned rows.' }
if (@($metadata | Group-Object group_id | Where-Object { @($_.Group.split | Sort-Object -Unique).Count -gt 1 }).Count -gt 0) { throw 'Group leakage.' }
$fileHashes = [ordered]@{}
foreach ($partition in @('train','validation','test')) {
    $readBack = @(Import-Csv -LiteralPath (Join-Path $splitDir "$partition.csv"))
    if ($readBack.Count -ne $counts[$partition].rows -or @($readBack[0].PSObject.Properties.Name).Count -ne 20) { throw 'CSV validation failed.' }
    if ($readBack[0].PSObject.Properties.Name -contains 'duration') { throw 'Excluded predictor present.' }
    $fileHashes[$partition] = (Get-FileHash -LiteralPath (Join-Path $splitDir "$partition.csv") -Algorithm SHA256).Hash.ToLowerInvariant()
}
$manifest = [ordered]@{
    source_rows=$rows.Count; source_columns=21; candidate_predictors=$features; target='y'; excluded=@('duration'); seed=42;
    method='SHA256 ordered, predictor-group stratified approximate 60/20/20; mixed-label groups form a separate stratum';
    source_sha256=(Get-FileHash -LiteralPath $rawPath -Algorithm SHA256).Hash.ToLowerInvariant();
    split_sha256=$fileHashes; partitions=$counts; unique_predictor_groups=$groups.Count;
    checks=@('all source rows assigned exactly once','identical predictor groups never cross partitions','valid yes/no target','19 inputs plus target','duration excluded','CSV round-trip counts verified');
    trained=$false
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $splitDir 'manifest.json') -Encoding utf8
$sha.Dispose()
$counts | ConvertTo-Json -Depth 4
