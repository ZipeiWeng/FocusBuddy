"""Local fictional character voice audition; no microphone, API or training."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4
import wave

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from data_collection.Camera.ai_pose_paths import local_path

os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"

import numpy as np
import torch
from qwen_tts import Qwen3TTSModel

ROOT=local_path(Path(__file__).resolve().parents[2]/"data/Camera/voice_demos/local_monster")
parser=argparse.ArgumentParser()
selection=parser.add_mutually_exclusive_group()
selection.add_argument("--only",choices=("monster_a_zh","monster_a_british","monster_b_zh","monster_round_zh","monster_mulu_zh"))
selection.add_argument("--group",choices=("creature_trio","c_round_hums"))
args=parser.parse_args()
stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8]
destination=ROOT/stamp;destination.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(min(8,os.cpu_count()or 4))
print(json.dumps({"pid":os.getpid(),"loading":"local_official_voice_design","device":"cpu","output":str(destination)}),flush=True)
began=time.monotonic()
model_path=json.loads((ROOT/"runtime_model_path.json").read_text(encoding="utf-8"))["model_path"]
model=Qwen3TTSModel.from_pretrained(model_path,device_map="cpu",dtype=torch.float32,
    attn_implementation="sdpa",local_files_only=True)
print(json.dumps({"loaded_seconds":round(time.monotonic()-began,2)}),flush=True)

description=("An original tiny round monster with a plush, hollow, softly buzzy voice in a comfortable lower-middle pitch. "
    "Rounded vowels, a little nasal wobble, and gently bouncy, slightly clumsy timing. "
    "Lovably goofy and curious. Speak complete sentences with crisp, easy-to-understand words; "
    "the unusual resonance should sound like a fuzzy creature.")
jobs=[("monster_a_zh","Chinese","唔，那是扬声器吗？",description+" Speak clear natural Mandarin Chinese.",42),
      ("monster_a_british","English","Erm, is that a speaker? The little one beside your hand.",
       "A native speaker of Standard Southern British English, with a clear non-rhotic English accent "
       "and natural British vowels, as heard in southern England. A fictional small round friendly monster: "
       "a warm plush lower-middle voice, a gentle fuzzy buzz and slightly nasal rounded resonance. "
       "Lovably clumsy, kind and curious, speaking clear relaxed conversational British English.",42),
      ("monster_b_zh","Chinese","唔，那是扬声器吗？",
       "An original little fluffy creature with a mellow midrange voice, velvety breath and a soft, rubbery croak. "
       "Warm rounded vowels, tiny thoughtful pauses and a gentle upward lilt when asking questions. "
       "Sweetly dopey and conversational, with a distinctly non-human texture. "
       "Keep every word clear and natural, without forcing a deep growl or a squeaky pitch. Speak clear Mandarin Chinese.",17),
      ("monster_round_zh","Chinese","唔，那是扬声器吗？就是你手边那个。",
       "An original cuddly little creature with a plump, soft, gently resonant voice, "
       "as if speaking through round cheeks. A compact medium-pitched tone with warm, rounded vowels "
       "and softly articulated consonants. Cheerfully curious, sweetly clumsy, and endearingly innocent. "
       "Small elastic rises and falls make the voice expressive, while relaxed pacing keeps complete "
       "Mandarin sentences easy to understand. The overall sound is soft, squishy, and distinctly creature-like. "
       "Use a smooth, clean, pillowy tone with a gentle smile and a playful questioning lilt. Speak natural Mandarin Chinese.",73)]
manifest=[]
if args.group=="creature_trio":
    phrase="唔？那是扬声器吗？我有点好奇。"
    jobs=[
        ("a_round_sleepy_zh","Chinese",phrase,
         "An original plump little cartoon creature with a soft, rounded, medium-pitched voice. "
         "Pillowy vowels and gently closed-mouth humming, a sweet sleepy smile, unhurried curious questions. "
         "Lovably dopey and cuddly, speaking through round cheeks with a compact light voice. "
         "Let the initial hum sound like a brief expressive vocal reaction, then speak the complete Mandarin sentence clearly. "
         "Keep the voice smooth and soft with gently bouncy syllables.",101),
        ("b_soft_sprite_zh","Chinese",phrase,
         "An original tiny furry companion with a soft, bright mid-high voice and tender velvety resonance. "
         "Rounded little vowels, delicately springy intonation, affectionate curiosity and a playful smile. "
         "A light expressive hum leads naturally into clear conversational Mandarin, as if a friendly little sprite "
         "has just noticed something interesting. Sweet and intimate, gently animated rather than loud.",202),
        ("c_bright_playful_zh","Chinese",phrase,
         "An original small energetic cartoon creature with a compact bright high-mid voice. "
         "Crisp, rounded syllables and quick elastic pitch changes, smiling mischievous curiosity. "
         "The brief opening hum is a lively questioning peep, followed by the complete Mandarin sentence "
         "in a clear playful rhythm. A youthful friendly creature voice with soft edges, cheerful and alert.",303),
    ]
if args.group=="c_round_hums":
    phrase="那是扬声器吗？唔～……我看看。嗯呜？真有意思。"
    jobs=[
        ("c1_round_cheek_hums_zh","Chinese",phrase,
         "An original cheerful little fantasy creature with a compact, rounded medium-pitched voice. "
         "Preserve a lively, springy rhythm, but give the vowels a full, soft centre, "
         "as if speaking through small chubby cheeks. Warm, playful and sweetly curious. "
         "Use smooth, gently articulated consonants and small expressive pitch movements. Speak clear natural Mandarin. "
         "Perform the written first interjection as a brief, softly voiced thoughtful closed-mouth hum, "
         "and the second interjection as a rounded rising two-note questioning murmur: mm-woo? "
         "These little vocal reactions should be clearly audible between the spoken sentences, in exactly the same voice.",303),
        ("c2_soft_springy_hums_zh","Chinese",phrase,
         "An original small animated companion with a pillowy, softly resonant middle-register voice. "
         "Its personality is bright and mischievously curious, with bouncy timing and a gentle smile. "
         "Keep the sound compact, cuddly and creature-like, with rounded oo vowels and a light, smooth vocal texture. "
         "Speak intelligible conversational Mandarin. Between complete sentences, make the written first interjection "
         "a short warm humming pause, and the second a tender little wondering vocalisation, "
         "first closed-mouth and then opening gently into oo. "
         "Keep both reactions expressive and clearly audible, distinct from the ordinary words.",303),
    ]
if args.only=="monster_mulu_zh":
    jobs=[("monster_mulu_zh","Chinese","姆噜？那是扬声器吗？姆噜～我知道啦。",
        "An original cheerful little fantasy companion with a compact, rounded middle-register voice. "
        "Its character is playful, cuddly and slightly clumsy, with full soft vowels and gentle elastic intonation. "
        "The recurring two-syllable mm-loo is this creature's own short signature call: "
        "first curious and lightly rising, later warm and contented with a rounded falling finish. "
        "Perform those two calls as expressive little animal-like vocal gestures, flowing naturally "
        "into the clearly spoken Mandarin sentences. Keep the whole performance light, soft "
        "and warmly resonant, with restrained pitch peaks.",303)]
if args.only:jobs=[job for job in jobs if job[0]==args.only]
for name,language,text,instruction,seed in jobs:
    torch.manual_seed(seed)
    started=time.monotonic()
    print(json.dumps({"generating":name},ensure_ascii=True),flush=True)
    with torch.inference_mode():
        waves,rate=model.generate_voice_design(text=text,language=language,instruct=instruction,
            max_new_tokens=192 if args.group=="c_round_hums" or args.only=="monster_mulu_zh" else 128,
            non_streaming_mode=True,temperature=.8,top_p=.9)
    audio=np.asarray(waves[0],dtype=np.float32).reshape(-1)
    path=destination/(name+".wav")
    with wave.open(str(path),"wb")as output:
        output.setnchannels(1);output.setsampwidth(2);output.setframerate(int(rate))
        output.writeframes(np.round(np.clip(audio,-1,1)*32767).astype("<i2").tobytes())
    record={"name":name,"file":str(path),"text":text,"language":language,"description":instruction,
        "seed":seed,"model":"Qwen3-TTS-12Hz-1.7B-VoiceDesign","source":"local_model_generation",
        "post_processing":"PCM16 encoding only; no pitch/tempo effect","duration_seconds":round(len(audio)/rate,3),
        "generation_seconds":round(time.monotonic()-started,2),"accent_requested_not_independently_verified":language=="English",
        "microphone_used":False,"paid_api_calls":0,"training_started":False}
    manifest.append(record)
    (destination/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"audio_ready":record},ensure_ascii=True),flush=True)
print(json.dumps({"completed":str(destination)}),flush=True)
