"""Pure conservative bilingual short-answer semantics, with no model or I/O.

Literal user object names can supply class evidence. Reports of an activity or
casual remarks supply context only; neither certifies boxes, scene completeness
or a training sample. This bounded grammar is not a general language model.
"""
from __future__ import annotations

import re
import unicodedata

if __package__:
    from .camera_object_taxonomy import CLASSES, canonical_class
else:
    from camera_object_taxonomy import CLASSES, canonical_class


VERSION = "local_voice_short_answer_v1"
QUESTION_INTENTS = frozenset(("identity_confirmation", "object_identity", "activity_context"))
_ALIASES = {"扬声器":"speaker", "喇叭":"speaker", "音箱":"speaker", "speakers":"speaker", "loudspeaker":"speaker",
    "电路板":"circuit board", "开发板":"circuit board", "pcb":"circuit board", "printed circuit board":"circuit board",
    "电子元件":"electronic component", "电子模块":"electronic module", "electronic components":"electronic component",
    "水杯":"cup", "water cup":"cup", "纸板":"cardboard", "纸箱":"cardboard box", "书":"book", "床":"bed",
    "笔筒":"pen holder", "耳机":"headphones", "麦克风":"microphone", "充电器":"charger", "电池":"battery",
    "计算器":"calculator", "剪刀":"scissors", "盘子":"plate", "笔":"pen",
    "果冻":"jelly", "jell-o":"jelly"}
_EXTRA_NOUNS = frozenset(("speaker", "circuit board", "electronic component", "electronic module", "microcontroller",
    "cardboard", "cardboard box", "book", "bed", "pen holder", "pen", "plate", "scissors", "calculator",
    "headphones", "microphone", "charger", "battery", "usb drive", "router", "power bank", "bread", "fork", "spoon", "jelly"))
_ACTIVITY = re.compile(r"\b(?:typing|eating|drinking|working|reading|writing|coding|studying|watching|listening|drawing|"
    r"cooking|playing|holding|using|fixing|repairing|soldering|debugging|taking\s+photos|taking\s+pictures)\b|"
    r"打字|吃饭|吃东西|喝水|工作|读书|看书|写字|写代码|学习|看视频|听音乐|画画|做饭|拍照|修理|焊接|调试", re.I)
_SOCIAL = re.compile(r"^(?:hello|hi|thanks|thank\s+you|good|nice|delicious|(?:it(?:'s|\s+is)|that(?:'s|\s+is))\s+(?:good|nice|delicious|beautiful)|"
    r"你好|谢谢|好吃|很好吃|真好吃|真不错|很好)[.!。！?？]*$", re.I)
_UNCERTAIN = re.compile(r"\b(?:maybe|perhaps|probably|possibly|unsure|uncertain|guess|seems?|appears?)\b|"
    r"\b(?:not\s+sure|don['’]?t\s+know|cannot\s+tell|can['’]?t\s+tell|i\s+think)\b|可能|也许|好像|应该|大概|不确定|不知道|看不清|猜", re.I)
_MULTIPLE = re.compile(r"\b(?:and|or|both|two|three|several|multiple)\b|和|还有|或者|还是|两个|两只|两台|三个|几种", re.I)
_NEGATIVE = re.compile(r"\b(?:no|not|wrong|incorrect|cancel|skip|stop)\b|不对|不是|并非|取消|跳过|别问|不要问", re.I)
_PLACEHOLDER = re.compile(r"\b(?:thing|stuff|something|anything|whatever|unknown|unidentified|good|nice|beautiful|delicious|happy)\b|东西|玩意|那个|这个|未知|好吃|漂亮|很好", re.I)


def _clean(text):
    value=unicodedata.normalize("NFKC",text).replace("’", "'").strip().rstrip("。.!！?？")
    filler=re.compile(r"^(?:(?:oh|well|um|uh)(?=$|[\s,，])|[哦嗯呃啊])[\s,，]*",re.I)
    for _ in range(2):
        match=filler.match(value)
        if match is None:break
        value=value[match.end():].lstrip()
    return value


def _noun(value, candidate_class=None):
    value=re.sub(r"^(?:(?:a|an|the|my|this|that)\s+)+", "", value.strip(),flags=re.I)
    value=re.sub(r"^(?:一个|一只|一台|一块|一支|个)","",value).strip()
    if (not value or len(value)>80 or not re.fullmatch(r"[\w\s\-.]+",value,re.UNICODE)
            or _ACTIVITY.search(value) or _SOCIAL.fullmatch(value) or _PLACEHOLDER.search(value)
            or _UNCERTAIN.search(value) or _MULTIPLE.search(value) or _NEGATIVE.search(value)):
        return None
    try:
        name=canonical_class(_ALIASES.get(value.casefold(),value))
        candidate=canonical_class(candidate_class)
    except ValueError:return None
    if name in (None,"uncertain","no_object","other"):return None
    # Previously unseen nouns are accepted only if they are the specific named
    # candidate, not arbitrary speech such as "garbled reply" or compliments.
    return name if name in CLASSES or name in _EXTRA_NOUNS or name==candidate else None


def parse_short_answer(text, *, candidate_class=None, question_intent="identity_confirmation", legacy_result=None):
    """Return structured literal evidence; source/ASR validation is the caller's.

    ``legacy_result`` permits the existing yes/no/correction grammar to remain
    backward compatible. It cannot turn an activity into an object label.
    Unknown free-form nouns abstain; no external semantic service is invoked.
    """
    if question_intent not in QUESTION_INTENTS:raise ValueError("Unsupported voice question intent")
    result={"schema_version":VERSION,"parser_source":"local_conservative_literal","question_intent":question_intent,
        "status":"unheard","answer_intent":"uninterpreted","object_class":None,"identity_basis":None,
        "label_eligible":False,"uncertainty":"uninterpreted","context_evidence":[],
        "bbox_verified":False,"annotation_complete":False,"training_authorization":False,
        "api_calls":0,"external_model_used":False}
    def finish(status,intent,reason,*,label=None,basis=None,context=None):
        result.update(status=status,answer_intent=intent,inference_reason=reason,object_class=label,identity_basis=basis,
            label_eligible=status in ("confirmed","corrected") and label is not None,
            uncertainty="explicit_user_statement" if label is not None else "context_only" if context else "not_resolved")
        if context:result["context_evidence"]=[{"kind":context,"reported_text":text}]
        return result
    if not isinstance(text,str) or not 1<=len(text)<=160:
        return finish("unheard","uninterpreted","invalid_or_oversized_short_answer")
    cleaned=_clean(text);compact=re.sub(r"\s+","",cleaned).casefold()
    legacy_status,legacy_label=legacy_result or (None,None)
    if legacy_status=="cancelled" or compact in ("cancel","skip","stop","取消","跳过","不想回答"):
        return finish("cancelled","opt_out","explicit_opt_out")
    if legacy_status=="needs_clarification" or compact in ("whichone","whichobject","哪个","哪一个","你指哪个"):
        return finish("needs_clarification","clarification_request","user_requests_target_clarification")
    if _UNCERTAIN.search(cleaned):
        return finish("unheard","uncertain","hedged_or_unknown_identity")
    if _MULTIPLE.search(cleaned):
        return finish("unheard","multiple_objects","multiple_objects_or_alternatives_not_one_target")
    if legacy_status=="needs_correction" or compact in ("no","incorrect","不对","不是","否","nothing","没有东西"):
        return finish("needs_correction","negative_identity","explicit_identity_denial")
    if question_intent=="activity_context":
        # An activity alone cannot imply an object. A short controlled
        # sentence that explicitly NAMES its one object can supply both
        # pieces of user evidence, still with no box/training certification.
        explicit=re.fullmatch(r"i(?:'m|\s+am)\s+(?:holding|using|fixing|repairing|soldering|debugging)\s+(.+)",cleaned,re.I)
        if explicit is None:explicit=re.fullmatch(r"i(?:'m|\s+am)\s+taking\s+(?:photos|pictures)\s+with\s+(.+)",cleaned,re.I)
        if explicit is None:explicit=re.fullmatch(r"我(?:正在|在)?(?:使用|用着|用|修理|焊接|调试|拿着)(.+)",cleaned)
        named=_noun(explicit.group(1),candidate_class) if explicit else None
        if named is not None:
            return finish("confirmed" if named==canonical_class(candidate_class) else "corrected","object_identity_with_activity",
                "explicit_single_object_named_in_user_activity_report",label=named,basis="explicit_identity_statement",context="activity_report")
        if _ACTIVITY.search(cleaned) or re.match(r"^(?:i(?:'m|\s+am)\s+(?:holding|using)|我(?:正在|在)?(?:拿|用|使用))",cleaned,re.I):
            return finish("context_recorded","activity_context","user_activity_report_not_object_annotation",context="activity_report")
        if _SOCIAL.fullmatch(cleaned):
            return finish("context_recorded","social_context","user_comment_not_object_annotation",context="comment")
        return finish("unheard","uninterpreted","no_explicit_activity_description")
    if _SOCIAL.fullmatch(cleaned):
        return finish("context_recorded","social_context","user_comment_not_object_annotation",context="comment")
    bare_confirmation=compact in ("yes","correct","yesitis","that'scorrect","thatiscorrect","是","是的","对","对的","正确","没错")
    if bare_confirmation:
        label=_noun(candidate_class,candidate_class) if isinstance(candidate_class,str) else None
        if question_intent=="identity_confirmation" and label is not None:
            return finish("confirmed","identity_confirmation","explicit_candidate_confirmation",label=label,basis="candidate_confirmation")
        return finish("unheard","uninterpreted","yes_does_not_name_an_open_question_target")
    # Explicit single-object identity forms in ordinary English and Chinese.
    match=re.fullmatch(r"(?:no[\s,;:]*?(?:it|this)\s*(?:is|'s)\s+|(?:不是|不对|否)[\s,，:：]*(?:它)?是[\s,，:：]*)(.+)",cleaned,re.I)
    if match is None:match=re.fullmatch(r"(?:i(?:'m|\s+am)\s+(?:holding|using)|i\s+have)\s+(.*?)(?:\s+in\s+my\s+hands?)?",cleaned,re.I)
    if match is None:match=re.fullmatch(r"(?:我(?:手里|手上)(?:拿着)?(?:的)?是|我(?:正在|在)?(?:拿着|拿的(?:东西)?是|使用|用着|用)|手里的是|拿着的是)(.+)",cleaned)
    if match is None:match=re.fullmatch(r"(?:(?:it|this|that)\s*(?:is|'s)\s+|(?:这是|这个是|它是|那是|是))(.+)",cleaned,re.I)
    label=_noun(match.group(1),candidate_class) if match else None
    if label is not None:
        return finish("confirmed" if label==canonical_class(candidate_class) else "corrected","object_identity",
            "explicit_single_object_identity",label=label,basis="explicit_identity_statement")
    if _ACTIVITY.search(cleaned):
        return finish("context_recorded","activity_context","activity_does_not_identify_target_object",context="activity_report")
    if legacy_status in ("confirmed","corrected"):
        label=_noun(legacy_label,candidate_class) if isinstance(legacy_label,str) else None
        if label is not None and (not bare_confirmation or question_intent=="identity_confirmation"):
            return finish(legacy_status,"identity_confirmation" if bare_confirmation else "object_identity",
                "explicit_candidate_confirmation" if bare_confirmation else "explicit_identity_correction",label=label,
                basis="candidate_confirmation" if bare_confirmation else "explicit_identity_statement")
    if _NEGATIVE.search(cleaned):
        return finish("unheard","negative_identity","unparsed_denial_never_reasked_into_confirmation")
    label=_noun(cleaned,candidate_class)
    if label is not None:
        return finish("confirmed" if label==canonical_class(candidate_class) else "corrected","object_identity",
            "explicit_known_single_object_name",label=label,basis="explicit_class_name")
    return finish("unheard","uninterpreted","no_safe_literal_object_identity")
