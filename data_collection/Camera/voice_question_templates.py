"""Pure bilingual questions; interaction facts must come from the caller.

This module does not decide whether automatic feedback is eligible. It never
loads images, reads memory, speaks, listens or invokes an API. In particular,
model confidence, a class name and proximity alone do not establish holding or
use. An unsupported context returns None instead of making up an interaction.

The first question is brief and points to the object using supported context.
Clarification adds detail only after a request such as 'which one?'. Holding,
use and location need trusted caller facts. The caller owns source/box binding.
"""
from __future__ import annotations

import re
import unicodedata

if __package__:
    from .camera_object_taxonomy import canonical_class,is_unspecific_object_name,label_zh
    from .voice_interaction_gate import IMMEDIATE_HAND_QUESTION_REASON
else:
    from camera_object_taxonomy import canonical_class,is_unspecific_object_name,label_zh
    from voice_interaction_gate import IMMEDIATE_HAND_QUESTION_REASON


QUESTION_TEMPLATE_VERSION = "live_conversation_question_v4"
SUPPORTED_LANGUAGES = ("zh-CN","en-US")
_ALIASES = {"扬声器":"speaker","喇叭":"speaker","音箱":"speaker","loudspeaker":"speaker","speakers":"speaker",
    "电路板":"circuit board","开发板":"circuit board","pcb":"circuit board",
    "电子模块":"electronic module","电子元件":"electronic component"}
_CHINESE_NAMES = {"speaker":"扬声器","circuit board":"电路板","board":"板子",
    "electronic module":"电子模块","electronic component":"电子元件"}


def _name(value):
    if not isinstance(value,str):return None
    value=unicodedata.normalize("NFKC",value).strip()
    if (not value or len(value)>80 or not re.fullmatch(r"[\w\s\-]+",value,re.UNICODE) or
            any(unicodedata.category(char).startswith("C") for char in value)):
        return None
    name=canonical_class(_ALIASES.get(value.casefold(),value))
    return None if name in (None,"uncertain","other","no_object") or is_unspecific_object_name(name) else name


def _article(name):
    lower=name.casefold()
    if lower.startswith(("usb","user","university","uniform","unicorn")):return "a"
    return "an" if lower[0]in"aeiou" or lower.startswith(("hour","honest")) else "a"


def _grounding(interaction_context):
    context=interaction_context if isinstance(interaction_context,dict) else {}
    trusted=context.get("trusted") is True
    relation=context.get("relation")
    if trusted and relation=="held" and context.get("holding_confirmed") is True:
        return "held",None
    elif (trusted and relation in ("work_context","using") and
            (context.get("use_confirmed") is True or context.get("strong_use_evidence") is True)):
        return "using",None
    relative=context.get("relative_reference")
    if (isinstance(relative,dict) and relative.get("trusted") is True and
            relative.get("relation") in ("left_of","right_of") and
            relative.get("reference") in ("computer","screen")):
        return "relative",relative
    if trusted and (relation in ("near_hand","hand_near","near_or_overlapping_region","use") or
                    context.get("near_hand_confirmed") is True):
        return "near_hand",None
    if context.get("source_card_visible") is True:
        return "source_card",None
    if context.get("explicit_manual_review") is True:return "selected_source",None
    return None,None


def _trusted_live(context):
    return (isinstance(context,dict) and context.get("trusted") is True and context.get("eligible") is True
        and context.get("current_target_reliable") is True and
        all(isinstance(context.get(key),str) and context[key] for key in ("target_id","target_generation")))


def _specific_live_reference(context):
    return _trusted_live(context) and (context.get("source_kind") == "local_detection" or
                                       context.get("highlighted_target") is True)


def _grounded_identity_question(language, mode, relative, highlighted):
    if language == "zh-CN":
        if mode == "relative":
            reference = {"computer": "电脑", "screen": "屏幕"}[relative["reference"]]
            side = {"left_of": "左边", "right_of": "右边"}[relative["relation"]]
            return f"{reference}{side}那个是什么呀？"
        if mode == "near_hand":
            return "你手边那个是什么呀？"
        if mode == "using":
            return "你正在用的那个是什么呀？"
        return "黄框里那个是什么呀？" if highlighted else "那是什么呀？"
    if mode == "relative":
        side = {"left_of": "left", "right_of": "right"}[relative["relation"]]
        return f"What's the item to the {side} of the {relative['reference']}?"
    if mode == "near_hand":
        return "What's the item by your hand?"
    if mode == "using":
        return "What's the item you're using?"
    return "What's the item in the yellow box?" if highlighted else "What is that?"


def _disambiguating_reference(language, mode, relative, context):
    if not _specific_live_reference(context) or context.get("multiple_eligible_objects") is not True:
        return None
    hand = context.get("hand_side")
    if hand in ("left", "right") and context.get("hand_referent_unique") is True and mode in ("near_hand", "held", "relative"):
        if language == "zh-CN":
            side = {"left": "左", "right": "右"}[hand]
            location = "上" if mode == "held" else "边"
            return f"你{side}手{location}那个"
        preposition = "in" if mode == "held" else "by"
        return f"the one {preposition} your {hand} hand"
    if mode == "relative" and context.get("relative_reference_unique") is True:
        if language == "zh-CN":
            reference = {"computer": "电脑", "screen": "屏幕"}[relative["reference"]]
            side = {"left_of": "左边", "right_of": "右边"}[relative["relation"]]
            return f"{reference}{side}那个"
        side = {"left_of": "left", "right_of": "right"}[relative["relation"]]
        return f"the one to the {side} of the {relative['reference']}"
    if context.get("highlighted_target") is True:
        return "黄框里那个" if language == "zh-CN" else "the item in the yellow box"
    return None


def question_intent(candidate_class,interaction_context=None):
    """Select the answer contract, without inventing an activity or a label."""
    context=interaction_context if isinstance(interaction_context,dict) else {}
    requested=context.get("question_intent")
    if _trusted_live(context):
        if requested=="activity_context" and (context.get("use_confirmed") is True or context.get("strong_use_evidence") is True):
            return "activity_context"
        if requested=="object_identity" or _name(candidate_class) is None:return "object_identity"
        uncertainty=context.get("ai_uncertainty")
        if type(uncertainty) in (int,float) and .5<=uncertainty<=1:return "object_identity"
    return "identity_confirmation"


def friendly_question(candidate_class,language="en-US",interaction_context=None):
    """Ask one short question, using a grounded reference when needed.

    The same grounded-context guard remains in force. A model class/confidence
    alone cannot authorize a question about an unrelated or unidentified item.
    """
    if language not in SUPPORTED_LANGUAGES:raise ValueError("Unsupported question language")
    name=_name(candidate_class);context=interaction_context if isinstance(interaction_context,dict) else {}
    mode,relative=_grounding(context);intent=question_intent(candidate_class,context)
    if mode is None:return None
    if intent=="activity_context":
        return "你在做什么呀？" if language=="zh-CN" else "What are you doing?"
    referent=_disambiguating_reference(language,mode,relative,context)
    if intent=="object_identity":
        if (context.get("interaction_reason") in (IMMEDIATE_HAND_QUESTION_REASON, "hand_object_co_motion") and
                _trusted_live(context) and context.get("highlighted_target") is True):
            return _grounded_identity_question(language, "source_card", None, True)
        if referent is not None:
            return f"{referent}是什么呀？" if language=="zh-CN" else f"What's {referent}?"
        if mode=="held":return "你手上那个是什么呀？" if language=="zh-CN" else "What's that in your hand?"
        if _specific_live_reference(context):
            return _grounded_identity_question(language,mode,relative,context.get("highlighted_target") is True)
        return "那是什么呀？" if language=="zh-CN" else "What is that?"
    if name is None:return None
    if referent is not None:
        display=_CHINESE_NAMES.get(name,label_zh(name))
        return f"{referent}是{display}吗？" if language=="zh-CN" else f"Is {referent} {_article(name)} {name}?"
    if _trusted_live(context) and mode=="held":
        display=_CHINESE_NAMES.get(name,label_zh(name))
        return f"你手上那个是{display}吗？" if language=="zh-CN" else f"Is that {_article(name)} {name} in your hand?"
    if _trusted_live(context) and mode=="near_hand":
        display=_CHINESE_NAMES.get(name,label_zh(name))
        return f"你手边那个是{display}吗？" if language=="zh-CN" else f"Is that {_article(name)} {name} by your hand?"
    if language=="zh-CN":return f"那是{_CHINESE_NAMES.get(name,label_zh(name))}吗？"
    return f"Is that {_article(name)} {name}?"


def clarification_question(candidate_class,language="en-US",interaction_context=None):
    """Grounded follow-up for an explicit 'which one?' request, never automatic.

    Relative references are whitelisted caller facts: trusted=True,
    relation='left_of'/'right_of', reference='computer'/'screen'. There is no
    image analysis or invented holding/use/location in this template module.
    """
    if language not in SUPPORTED_LANGUAGES:raise ValueError("Unsupported question language")
    name=_name(candidate_class)
    context=interaction_context if isinstance(interaction_context,dict) else {}
    mode,relative=_grounding(context)
    if mode is None:return None
    highlighted=_trusted_live(context) and context.get("highlighted_target") is True
    referent=_disambiguating_reference(language,mode,relative,context)
    if question_intent(candidate_class,context)=="object_identity":
        if highlighted:
            return "我指黄框里的那个，是什么呀？" if language=="zh-CN" else "I mean the item in the yellow box. What is it?"
        if referent is not None:
            return f"我指{referent}，是什么呀？" if language=="zh-CN" else f"I mean {referent}. What is it?"
        if language=="zh-CN":
            if mode=="held":return "我指你手上那个，是什么呀？"
            if mode=="near_hand":return "我指你手边那个，是什么呀？"
            if mode=="using":return "我指你正在用的那个，是什么呀？"
            if mode=="relative":
                reference={"computer":"电脑","screen":"屏幕"}[relative["reference"]]
                side={"left_of":"左边","right_of":"右边"}[relative["relation"]]
                return f"我指{reference}{side}的那个，是什么呀？"
        else:
            if mode=="held":return "I mean the one in your hand. What is it?"
            if mode=="near_hand":return "I mean the one beside your hand. What is it?"
            if mode=="using":return "I mean the one you're using. What is it?"
            if mode=="relative":
                side={"left_of":"left","right_of":"right"}[relative["relation"]]
                return f"I mean the one to the {side} of the {relative['reference']}. What is it?"
        return None
    if name is None:return None
    if language=="zh-CN":
        display=_CHINESE_NAMES.get(name,label_zh(name))
        if highlighted:
            return f"我指黄框里的那个，是{display}吗？"
        if referent is not None:
            return f"我指{referent}，是{display}吗？"
        if mode=="relative":
            reference={"computer":"电脑","screen":"屏幕"}[relative["reference"]]
            side={"left_of":"左边","right_of":"右边"}[relative["relation"]]
            return f"我指{reference}{side}的那个，是{display}吗？"
        return {"held":f"我指你拿着的那个，是{display}吗？",
            "near_hand":f"我指你手边那个，是{display}吗？",
            "using":f"我指你正在用的那个，是{display}吗？",
            "selected_source":f"我指你正在核对的那件物品，是{display}吗？",
            "source_card":f"我指黄色框里的那个，是{display}吗？"}[mode]
    noun=f"{_article(name)} {name}"
    if highlighted:
        return f"I mean the item in the yellow box. Is that {noun}?"
    if referent is not None:
        return f"I mean {referent}. Is that {noun}?"
    if mode=="relative":
        side={"left_of":"left","right_of":"right"}[relative["relation"]]
        return f"I mean the one to the {side} of the {relative['reference']}. Is that {noun}?"
    return {"held":f"I mean the one you're holding. Is that {noun}?",
        "near_hand":f"I mean the one beside your hand. Is that {noun}?",
        "using":f"I mean the one you're using. Is that {noun}?",
        "selected_source":f"I mean the object you're reviewing. Is that {noun}?",
        "source_card":f"I mean the one in the yellow box. Is that {noun}?"}[mode]
