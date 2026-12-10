"""Check or play selected question audio; never opens camera/mic or calls an API."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main(argv=None):
    from data_collection.Camera.voice_profiles import configured_cached_speaker, selected_voice_profile
    from data_collection.Camera.voice_audio_capture import speak_local
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice-profile",choices=("system","c-bright","cosyvoice-english","cosyvoice-native"),default=None)
    parser.add_argument("--language",choices=("zh-CN","en-US","en-GB"),default="zh-CN")
    parser.add_argument("--text",action="append",default=[])
    parser.add_argument("--demo",action="store_true",help="Check/play a cached question and clarification")
    parser.add_argument("--play",action="store_true",help="Explicitly play through local speakers; no recording")
    args=parser.parse_args(argv)
    profile=selected_voice_profile(args.voice_profile,language=args.language)
    speaker=configured_cached_speaker(enable=True,profile=profile,language=args.language)
    defaults=(["那是扬声器吗？","我指黄色框里的那个，是扬声器吗？"] if args.language=="zh-CN" else
              ["Is that a speaker?","I mean the one in the yellow box. Is that a speaker?"])
    phrases=args.text or (defaults if args.demo else defaults[:1])
    failed=False
    for phrase in phrases:
        checked=(speaker.resolve(phrase,language=args.language) if speaker is not None else
                 {"status":"ready","profile_id":"system","use_system_voice":True})
        result={key:value for key,value in checked.items() if key not in ("wav_bytes","audio_path","metadata_path")}
        if args.play and checked.get("status")=="ready":
            if speaker is not None:
                result=speaker.speak(phrase,language=args.language,enable=True,timeout_seconds=8.)
            elif args.language=="en-GB":
                result={"status":"unavailable","reason":"system_en_gb_not_configured"}
            else:
                result=speak_local(phrase,language=args.language,enable=True,timeout_seconds=8.)
        print(json.dumps({"text":phrase,"selected_profile":profile,"play_requested":args.play,
            **result,"microphone_opened":False,"camera_opened":False,"api_calls":0},ensure_ascii=True),flush=True)
        failed=failed or result.get("status") not in ("ready","completed")
    return 2 if failed else 0


if __name__=="__main__":raise SystemExit(main())
