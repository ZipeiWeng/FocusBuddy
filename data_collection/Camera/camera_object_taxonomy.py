"""Versioned application categories, independent of raw model observations.

This is an explicit user-selected grouping policy, not a correction of visual
ground truth. Historical schemas/scores do not import it automatically. Raw
labels, confidence, visibility and boxes remain available alongside projections.
"""
from __future__ import annotations

from copy import deepcopy
import re
from types import MappingProxyType
import unicodedata


TAXONOMY_VERSION = "focusbuddy_camera_objects_v1"
BOX_ALIASES = ("box", "boxes", "cardboard box", "cardboard boxes", "cardboard-box", "cardboard-boxes",
               "纸箱", "纸盒", "盒子")
_DEFINITIONS = {
    "monitor": ("显示器", "computer_or_display", ("laptop", "laptop computer", "notebook", "notebook computer",
        "desktop", "desktop computer", "desktop pc", "computer", "pc", "computer tower", "desktop tower",
        "monitor", "computer monitor", "computer display", "computer screen", "desktop monitor", "display monitor",
        "display screen", "screen", "display", "lcd screen", "computer display screen", "television set",
        "external monitor", "external display", "lcd monitor", "led monitor", "tv", "television", "tv screen",
        "television screen", "laptop screen", "notebook screen", "显示器", "电脑显示器", "电脑屏幕", "计算机显示器",
        "笔记本", "笔记本电脑", "手提电脑", "台式电脑", "台式机", "电脑", "电视", "电视机")),
    "cell phone": ("手机", "mobile_device", ("cell phone", "cellphone", "phone", "mobile phone", "smartphone",
        "smart phone", "mobile", "telephone", "handset", "phone screen", "cell phone screen", "smartphone screen",
        "mobile phone display", "手机", "智能手机", "移动电话", "手机屏幕")),
    "camera": ("相机", "imaging_device", ("camera", "action camera", "digital camera", "video camera", "camcorder",
        "compact camera", "pocket camera", "dji camera", "dji action camera", "相机", "摄像机", "运动相机", "大疆相机")),
    "tablet": ("平板", "mobile_device", ("tablet", "tablet computer", "tablet pc", "ipad", "tablet screen", "ipad screen",
        "平板", "平板电脑", "平板屏幕")),
    "keyboard": ("键盘", "input_device", ("keyboard", "computer keyboard", "键盘", "电脑键盘")),
    "mouse": ("鼠标", "input_device", ("mouse", "computer mouse", "wireless mouse", "鼠标", "电脑鼠标")),
    "bottle": ("水瓶", "container", ("bottle", "water bottle", "drink bottle", "plastic bottle", "plastic water bottle", "水瓶", "瓶子", "饮料瓶")),
    "bowl": ("碗", "container", ("bowl", "碗")),
    "cup": ("杯子", "container", ("cup", "mug", "coffee cup", "杯子", "水杯", "马克杯")),
    "box": ("盒子", "container", BOX_ALIASES),
    "person": ("人物", "person", ("person", "human", "人物", "人")),
    "hand": ("手", "body_part", ("hand", "left hand", "right hand", "手", "左手", "右手")),
    "chair": ("椅子", "furniture", ("chair", "office chair", "chair back", "椅子", "办公椅")),
    "desk": ("桌子", "furniture", ("desk", "table", "dining table", "work desk", "桌子", "书桌", "办公桌")),
    "lamp": ("台灯", "lighting", ("lamp", "desk lamp", "table lamp", "台灯")),
    "wall calendar": ("日历", "background_object", ("wall calendar", "calendar", "日历", "挂历")),
    "curtain": ("窗帘", "background_object", ("curtain", "curtains", "窗帘")),
    "paper": ("纸张", "material", ("paper", "sheet of paper", "paper sheet", "纸张", "纸")),
    "wire": ("电线", "accessory", ("wire", "cable", "electric cable", "cable bundle", "电线", "线缆")),
    "plastic bag": ("塑料袋", "container", ("plastic bag", "塑料袋")),
    "remote control": ("遥控器", "electronic_accessory", ("remote control", "remote", "遥控器")),
    "other": ("其他", "explicit_other", ("other", "其他", "其它")),
    "no_object": ("无物体", "annotation_state", ("no object", "none", "nothing", "无物体", "没有物体")),
    "uncertain": ("未知", "annotation_state", ("uncertain", "unknown", "unidentified", "unidentifiable", "null", "未知", "不确定", "看不清")),
}
CLASSES = MappingProxyType({name: MappingProxyType({"label_zh": definition[0], "parent": definition[1],
    "aliases": tuple(definition[2])}) for name, definition in _DEFINITIONS.items()})


def _version(version):
    if version != TAXONOMY_VERSION:
        raise ValueError("Unknown camera object taxonomy version")


def _normalize(value):
    if value is None:
        return None
    if (not isinstance(value, str) or not value.strip() or len(value) > 100 or
            any(unicodedata.category(character).startswith("C") for character in value)):
        raise ValueError("Object label must be a bounded, nonempty string or null")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().replace("_", " ").replace("-", " ").split())


_ALIASES = MappingProxyType({_normalize(alias): name for name, definition in CLASSES.items()
                            for alias in (name, *definition["aliases"])})

_UNSPECIFIC_CLASS_WORDS = frozenset((
    "other", "unknown", "uncertain", "unidentified", "food", "food item",
    "snack", "packaged food", "packaged snack", "物品", "小物件", "包装物", "包装",
    "容器", "小容器", "电子设备", "食物", "其他", "其它", "未知", "不明物体",
))
_UNSPECIFIC_DESCRIPTION = re.compile(
    r"(?:(?:a|an|the) )?"
    r"(?:(?:small|large|tiny|handheld|hand held|packaged|wrapped|decorative|unknown|unidentified|"
    r"generic|miscellaneous|electronic|plastic|white|black|blue|red|green|clear|dark|light|"
    r"colou?rful|cylindrical|round|rectangular|square) )*"
    r"(?:items?|objects?|things?|devices?|containers?|packages?)"
)


def is_unspecific_object_name(value):
    """Detect placeholders and appearance-only descriptions without closing the vocabulary."""
    try:
        name = _normalize(value)
    except ValueError:
        return False
    return bool(name and (name in _UNSPECIFIC_CLASS_WORDS or _UNSPECIFIC_DESCRIPTION.fullmatch(name)))


def canonical_class(value, *, version=TAXONOMY_VERSION):
    """Map known synonyms; unseen names stay named rather than becoming other."""
    _version(version)
    normalized = _normalize(value)
    if normalized is None:
        return None
    direct = _ALIASES.get(normalized)
    if direct:
        return direct
    # Recognized camera product families, not every DJI-branded accessory.
    # In particular Osmo Mobile / OM / Ronin gimbals are not guessed cameras.
    if re.fullmatch(r"(?:dji\s+osmo|dji|osmo)\s+(?:pocket|action)(?:\s+(?:[0-9]+[a-z]?|pro|ultra|combo|creator|camera))*", normalized):
        return "camera"
    if re.fullmatch(r"iphone(?:\s+(?:[0-9]+[a-z]?|pro|max|plus|mini|se))*", normalized):
        return "cell phone"
    if re.fullmatch(r"ipad(?:\s+(?:[0-9]+[a-z]?|pro|air|mini|m[0-9]+|screen))*", normalized):
        return "tablet"
    return normalized


def label_zh(value, *, version=TAXONOMY_VERSION):
    canonical = canonical_class(value, version=version)
    return CLASSES[canonical]["label_zh"] if canonical in CLASSES else canonical or "未知"


def normalize_evidence(value, *, version=TAXONOMY_VERSION):
    canonical = canonical_class(value, version=version)
    return {"raw_class": value, "canonical_class": canonical, "label_zh": label_zh(value, version=version),
            "taxonomy_version": version, "known_taxonomy_class": canonical in CLASSES,
            "parent_class": CLASSES[canonical]["parent"] if canonical in CLASSES else None}


class_evidence = normalize_evidence


def taxonomy_definition(*, version=TAXONOMY_VERSION):
    _version(version)
    return {"taxonomy_version": version, "unmapped_policy": "preserve_normalized_name",
            "keyboard_mouse_are_separate": True, "mobile_devices_are_not_monitor": True,
            "classes": [{"canonical_class": name, "label_zh": value["label_zh"], "parent_class": value["parent"],
                         "aliases": list(value["aliases"])} for name, value in CLASSES.items()]}


def taxonomy_prompt(*, version=TAXONOMY_VERSION):
    _version(version)
    return ("Application taxonomy " + version + ": the application groups laptop/notebook computers, desktop computers, "
        "computer monitors/displays and televisions under canonical monitor (显示器). This is an application grouping, "
        "not a claim that the physical devices are identical. Phones use cell phone (手机); identifiable cameras, including "
        "DJI camera product families, use camera (相机). Keyboard and mouse remain separate classes. Mobile phones and "
        "tablets, including their screens, MUST NOT be grouped into monitor. A DJI-branded phone gimbal is not automatically "
        "a camera. For these known groups use their canonical application names directly in object_class/candidate_class: "
        "monitor, cell phone, camera, tablet, keyboard and mouse. Do not output a camera's brand or product model as its class. "
        "Use box for a box, including a cardboard box. Use cardboard for flat cardboard material when it is not a box. "
        "The caller also enforces this mapping and preserves the original API response as received. When only a generic "
        "computer display is supported, monitor is sufficient; do not guess laptop versus TV. Preserve unfamiliar specific "
        "names and all uncertainty rather than forcing a familiar class. This taxonomy provides no scene-specific answers.")


def annotate_result(result, *, version=TAXONOMY_VERSION):
    """Add category projections without changing any original recognition field."""
    _version(version)
    if not isinstance(result, dict):
        raise ValueError("Taxonomy projection requires a structured result")
    output = deepcopy(result)
    output["taxonomy_version"] = version
    for source in ("object_class", "candidate_class"):
        evidence = normalize_evidence(result.get(source), version=version)
        output["canonical_" + source] = evidence["canonical_class"]
        output[source + "_zh"] = evidence["label_zh"]
    values = output.get("observed_objects")
    if isinstance(values, list):
        for item in values:
            if not isinstance(item, dict):
                raise ValueError("Each observation must be structured")
            item["taxonomy_version"] = version
            for source in ("object_class", "candidate_class"):
                evidence = normalize_evidence(item.get(source), version=version)
                item["canonical_" + source] = evidence["canonical_class"]
                item[source + "_zh"] = evidence["label_zh"]
    return output
