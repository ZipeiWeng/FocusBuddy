# Run in a separate PowerShell window; Ctrl+C stops the receiver.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$receiver = Join-Path $PSScriptRoot 'phone_event_server.py'
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.phone_access_key'))) {
    throw 'Existing phone access key is missing; no replacement key was created.'
}

# Probe the same wildcard address used by the receiver, without sending events.
$portProbe = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Any, 8765)
$portProbe.Server.ExclusiveAddressUse = $true
try {
    $portProbe.Start()
} catch {
    throw 'Port 8765 is already in use or unavailable. Stop the existing receiver before starting this monitor.'
} finally {
    $portProbe.Stop()
}

$python = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
$pythonArgs = @('-u', $receiver)
if (-not (Test-Path -LiteralPath $python)) {
    $pythonCommand = Get-Command py.exe, python.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $pythonCommand) { throw 'Python was not found. Install Python or add it to PATH.' }
    $python = $pythonCommand.Source
    if ($pythonCommand.Name -eq 'py.exe') { $pythonArgs = @('-3') + $pythonArgs }
}

$utf8 = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $utf8
$OutputEncoding = $utf8
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$Host.UI.RawUI.WindowTitle = 'FocusBuddy Phone Monitor'
Set-Location -LiteralPath $projectRoot

$logDirectory = Join-Path $projectRoot 'data\Phone\runtime_logs'
[void][IO.Directory]::CreateDirectory($logDirectory)
$logName = 'phone_monitor_{0}_{1}.log' -f [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmss'), [Guid]::NewGuid().ToString('N').Substring(0, 8)
$logPath = Join-Path $logDirectory $logName
$logWriter = [IO.StreamWriter]::new($logPath, $true, $utf8)
$logWriter.AutoFlush = $true
function Write-MonitorLine([string] $Line) {
    $logWriter.WriteLine($Line)
    Write-Host $Line
}

$powerLease = $null
try {
    if (-not ('FocusBuddyMonitorWakeLease' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Threading;

public sealed class FocusBuddyMonitorWakeLease : IDisposable {
    private const uint Continuous = 0x80000000;
    private const uint SystemRequired = 0x00000001;
    private readonly ManualResetEvent ready = new ManualResetEvent(false);
    private readonly ManualResetEvent stop = new ManualResetEvent(false);
    private readonly Thread worker;
    private Exception failure;
    private bool disposed;

    [DllImport("kernel32.dll")]
    private static extern uint SetThreadExecutionState(uint flags);
    [DllImport("kernel32.dll")]
    private static extern uint GetCurrentThreadId();

    public bool IsAlive { get { return worker.IsAlive; } }
    public uint OwnerThreadId { get; private set; }
    public uint ReleaseThreadId { get; private set; }
    public bool ReleaseSucceeded { get; private set; }

    public FocusBuddyMonitorWakeLease() {
        worker = new Thread(HoldRequest);
        worker.IsBackground = true;
        worker.Name = "FocusBuddy idle-sleep request";
        worker.Start();
        ready.WaitOne();
        if (failure != null) {
            stop.Set();
            worker.Join();
            ready.Dispose();
            stop.Dispose();
            disposed = true;
            throw new InvalidOperationException("Could not prevent automatic idle sleep.", failure);
        }
    }

    private void HoldRequest() {
        bool held = false;
        try {
            OwnerThreadId = GetCurrentThreadId();
            // Keep the request on one live thread; allow the display to turn off.
            if (SetThreadExecutionState(Continuous | SystemRequired) == 0) {
                throw new InvalidOperationException("SetThreadExecutionState failed.");
            }
            held = true;
            ready.Set();
            stop.WaitOne();
        } catch (Exception error) {
            failure = error;
        } finally {
            if (held) {
                ReleaseThreadId = GetCurrentThreadId();
                ReleaseSucceeded = SetThreadExecutionState(Continuous) != 0;
                if (!ReleaseSucceeded && failure == null) {
                    failure = new InvalidOperationException("Could not release the idle-sleep request.");
                }
            }
            ready.Set();
        }
    }

    public void Dispose() {
        if (disposed) { return; }
        stop.Set();
        worker.Join();
        ready.Dispose();
        stop.Dispose();
        disposed = true;
        if (failure != null) {
            throw new InvalidOperationException("Idle-sleep request failed.", failure);
        }
    }
}
'@
    }
    # Hold and release on the same dedicated thread for the entire receiver run.
    # This does not override manual sleep, closing the lid, or shutdown.
    $powerLease = [FocusBuddyMonitorWakeLease]::new()
    Write-MonitorLine ('Started (UTC): ' + [DateTime]::UtcNow.ToString('o'))
    Write-MonitorLine ('Runtime log: ' + $logPath)
    Write-MonitorLine 'Automatic idle sleep prevention active; the display may turn off.'
    Write-MonitorLine 'Closing the lid, manual Sleep, or shutdown still interrupts collection.'
    Write-MonitorLine 'Keep this window open. Press Ctrl+C to stop collection.'

    # Native stderr must reach the same UTF-8 log, including startup failures.
    $ErrorActionPreference = 'Continue'
    & $python @pythonArgs 2>&1 | ForEach-Object { Write-MonitorLine $_.ToString() }
    $receiverExitCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($receiverExitCode -ne 0) { throw "Phone receiver exited with code $receiverExitCode." }
} catch {
    $logWriter.WriteLine('Monitor error: ' + $_.Exception.Message)
    throw
} finally {
    try {
        if ($powerLease) { $powerLease.Dispose() }
    } catch {
        $logWriter.WriteLine('Idle-sleep request cleanup error: ' + $_.Exception.Message)
        throw
    } finally {
        $logWriter.WriteLine('Stopped (UTC): ' + [DateTime]::UtcNow.ToString('o'))
        $logWriter.Dispose()
        $ErrorActionPreference = 'Stop'
    }
}
