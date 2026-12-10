param(
    [string]$RoughCut = (Join-Path (Split-Path $PSScriptRoot -Parent) 'data/Fusion/coursework_video_20261210/FocusBuddy_evidence_cut_local.mp4'),
    [Parameter(Mandatory = $true)][string]$RobotClip,
    [Parameter(Mandatory = $true)][string]$Output,
    [string]$NarrationBefore,
    [string]$NarrationAfter,
    [double]$SlotStartSeconds = 102,
    [double]$SlotEndSeconds = 138
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Add-Type -AssemblyName System.Runtime.WindowsRuntime

$null = [Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null = [Windows.Storage.StorageFolder,Windows.Storage,ContentType=WindowsRuntime]
$null = [Windows.Storage.CreationCollisionOption,Windows.Storage,ContentType=WindowsRuntime]
$null = [Windows.Media.Editing.MediaClip,Windows.Media.Editing,ContentType=WindowsRuntime]
$null = [Windows.Media.Editing.MediaComposition,Windows.Media.Editing,ContentType=WindowsRuntime]
$null = [Windows.Media.Editing.BackgroundAudioTrack,Windows.Media.Editing,ContentType=WindowsRuntime]
$null = [Windows.Media.Editing.MediaTrimmingPreference,Windows.Media.Editing,ContentType=WindowsRuntime]
$null = [Windows.Media.MediaProperties.MediaEncodingProfile,Windows.Media.MediaProperties,ContentType=WindowsRuntime]
$null = [Windows.Media.MediaProperties.VideoEncodingQuality,Windows.Media.MediaProperties,ContentType=WindowsRuntime]
$null = [Windows.Media.Transcoding.TranscodeFailureReason,Windows.Media.Transcoding,ContentType=WindowsRuntime]

$taskMethods = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1
}
$plainTask = $taskMethods | Where-Object {
    $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
$progressTask = $taskMethods | Where-Object {
    $_.GetGenericArguments().Count -eq 2 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperationWithProgress`2'
} | Select-Object -First 1

function Wait-WindowsResult($operation, [Type]$resultType) {
    $task = $plainTask.MakeGenericMethod($resultType).Invoke($null, @($operation))
    $task.Wait()
    return $task.Result
}

function Resolve-MediaFile([string]$path) {
    $fullPath = (Resolve-Path -LiteralPath $path).ProviderPath
    return Wait-WindowsResult ([Windows.Storage.StorageFile]::GetFileFromPathAsync($fullPath)) ([Windows.Storage.StorageFile])
}

function Add-CompositionItem([string]$property, $item) {
    # WinRT's IList projects to an untyped COM object in Windows PowerShell.
    $list = [Windows.Media.Editing.MediaComposition].GetProperty($property)
    $itemType = $list.PropertyType.GetGenericArguments()[0]
    $add = [System.Collections.Generic.ICollection``1].MakeGenericType($itemType).GetMethod('Add')
    [void]$add.Invoke($list.GetValue($composition), @($item))
}

function Add-Narration([string]$path, [TimeSpan]$delay, [TimeSpan]$available) {
    if (!$path) { return }
    $audioFile = Resolve-MediaFile $path
    $track = Wait-WindowsResult ([Windows.Media.Editing.BackgroundAudioTrack]::CreateFromFileAsync($audioFile)) ([Windows.Media.Editing.BackgroundAudioTrack])
    if ($track.OriginalDuration -gt $available) {
        throw 'A narration track exceeds its slot. Shorten it so the robot audio stays unobstructed.'
    }
    $track.Delay = $delay
    Add-CompositionItem 'BackgroundAudioTracks' $track
}

$roughFile = Resolve-MediaFile $RoughCut
$hardwareFile = Resolve-MediaFile $RobotClip
$before = Wait-WindowsResult ([Windows.Media.Editing.MediaClip]::CreateFromFileAsync($roughFile)) ([Windows.Media.Editing.MediaClip])
$after = Wait-WindowsResult ([Windows.Media.Editing.MediaClip]::CreateFromFileAsync($roughFile)) ([Windows.Media.Editing.MediaClip])
$hardware = Wait-WindowsResult ([Windows.Media.Editing.MediaClip]::CreateFromFileAsync($hardwareFile)) ([Windows.Media.Editing.MediaClip])
$embedded = [Windows.Media.Editing.MediaClip].GetProperty('EmbeddedAudioTracks')
$countInterface = $embedded.PropertyType.GetInterfaces() | Where-Object { $_.Name -eq 'IReadOnlyCollection`1' } | Select-Object -First 1
$robotAudioTracks = $countInterface.GetProperty('Count').GetValue($embedded.GetValue($hardware))

if (!(0 -lt $SlotStartSeconds -and $SlotStartSeconds -lt $SlotEndSeconds -and $SlotEndSeconds -lt $before.OriginalDuration.TotalSeconds)) {
    throw 'Replacement slot must be inside the rough cut and have positive duration.'
}
$slotStart = [TimeSpan]::FromSeconds($SlotStartSeconds)
$slotEnd = [TimeSpan]::FromSeconds($SlotEndSeconds)
$before.TrimTimeFromEnd = $before.OriginalDuration - $slotStart
$after.TrimTimeFromStart = $slotEnd

$composition = New-Object Windows.Media.Editing.MediaComposition
Add-CompositionItem 'Clips' $before
Add-CompositionItem 'Clips' $hardware
Add-CompositionItem 'Clips' $after
if ($composition.Duration.TotalSeconds -gt 300) {
    throw 'The edited video exceeds the five-minute coursework limit. Shorten the hardware clip.'
}
Add-Narration $NarrationBefore ([TimeSpan]::Zero) $before.TrimmedDuration
Add-Narration $NarrationAfter ($before.TrimmedDuration + $hardware.TrimmedDuration) $after.TrimmedDuration

$target = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if ([System.IO.Path]::GetExtension($target) -ne '.mp4') { throw 'Choose an .mp4 output.' }
$folder = Wait-WindowsResult ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync([System.IO.Path]::GetDirectoryName($target))) ([Windows.Storage.StorageFolder])
$file = Wait-WindowsResult ($folder.CreateFileAsync([System.IO.Path]::GetFileName($target), [Windows.Storage.CreationCollisionOption]::FailIfExists)) ([Windows.Storage.StorageFile])
$profile = [Windows.Media.MediaProperties.MediaEncodingProfile]::CreateMp4([Windows.Media.MediaProperties.VideoEncodingQuality]::HD720p)
$render = $composition.RenderToFileAsync($file, [Windows.Media.Editing.MediaTrimmingPreference]::Precise, $profile)
$renderTask = $progressTask.MakeGenericMethod([Windows.Media.Transcoding.TranscodeFailureReason], [double]).Invoke($null, @($render))
$renderTask.Wait()
if ($renderTask.Result -ne [Windows.Media.Transcoding.TranscodeFailureReason]::None) {
    throw "Local video render failed with $($renderTask.Result). Check the source format and output file."
}

[pscustomobject]@{
    output = $target
    duration_seconds = $composition.Duration.TotalSeconds
    robot_insert_start_seconds = $slotStart.TotalSeconds
    robot_insert_duration_seconds = $hardware.TrimmedDuration.TotalSeconds
    robot_insert_audio_tracks = $robotAudioTracks
    included_opening_narration = [bool]$NarrationBefore
    included_closing_narration = [bool]$NarrationAfter
} | ConvertTo-Json
