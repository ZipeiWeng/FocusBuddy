# Loopy v12.3 voice firmware

The private build keeps the v12.3 ESP32-S3 board profile and calibrated hardware code. The flash words come from the approved local British CosyVoice profile or Mandarin C Bright profile. The English build uses the synthesis library’s `en-US` routing key with the approved British speaker reference and exposes `en-GB` on the robot API. It does not rely on the original archive's speech arrays. The original eye animations, arm calibration and generated non-speech sounds are retained.

Every phrase has a matching identifier in the original v12.3 table. The builder resamples to the firmware’s 8 kHz µ-law format, records each asset’s duration and hash, and uses silence for any unavailable phrase. The build receipt lists incomplete phrases. A completed bank contains twenty-three replies and the short questioning cue. The signal peak rises from 11,000 to 13,000 samples, approximately 1.45 dB of digital peak gain. The original output limiter remains in the signal path. Check the speaker on the actual robot before treating digital peak gain as a measured loudness change.

The firmware publishes `voice_pack`, `voice_language`, `auto_motion_guarded` and `auto_motion_enabled` on authenticated `/api/state`. A bilingual build also lists both locales under `voice_languages`. The existing authenticated event endpoint accepts `voice_language` with `en-GB` or `zh-CN`. English is the bilingual power-on default. Keep the robot on a clear test bench. Automatic gestures require a fresh authenticated `motion` enable from the host and stop when it expires. Alert speech and eye expressions can operate while automatic arm motion is disabled.

With `--daily-moods`, the eyes hold an angry expression while the arm is lifting, waving or returning home. The normal eye expression resumes when the sequence completes or is stopped. The API's `display_face` field reports the active eye expression.

## Prepare and compile locally

Run in the FocusBuddy root using the existing Python 3.12 voice environments. The command stages the original firmware in a new private location and performs no upload.

```powershell
$loopyZip = 'C:/Users/Zipei Weng/Downloads/Loopy_ESP32_v12_3.zip'
$loopyEnglish = Join-Path ([System.IO.Path]::GetTempPath()) 'focusbuddy_loopy_english'
py -3.12 -X utf8 -B scripts/prepare_loopy_voice_firmware.py `
  --source-zip $loopyZip --output $loopyEnglish --language en-GB --daily-moods

$loopyCli = 'C:/Program Files/Arduino IDE/resources/app/lib/backend/resources/arduino-cli.exe'
& $loopyCli compile --fqbn 'esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,PartitionScheme=huge_app' `
  --jobs 2 --build-path (Join-Path $loopyEnglish 'build') (Join-Path $loopyEnglish 'Loopy_ESP32_v12_3')
```

For the bilingual build, stage a completed `zh-CN` bank in another private directory. Then stage a third directory with `--language en-GB --reuse-from $loopyEnglish --alternate-chinese <Chinese bank directory>`. The builder verifies both voice banks against their receipts before combining them. Bytes from the archive's stock `VoiceAssets.h` remain outside all generated packs. Keep device Wi-Fi configuration and credentials local. A compile result validates the target build and its fit within the program partition. Device identity and actual audio require a separate hardware verification.
