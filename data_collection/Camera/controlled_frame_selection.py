"""Class-blind image-quality scoring for an opt-in controlled experiment.

This module neither reads classes/prompts nor opens a camera, file or provider.
Quality scores are heuristics, never evidence that a requested action occurred.
"""
from __future__ import annotations

import math
if __package__:
    from .verification_engine import image_quality
else:
    from verification_engine import image_quality


def score_frame(frame, regions=(), *, clipped_hands=(), min_quality=.15):
    full=image_quality(frame)
    def normalized(quality):
        sharp,light=quality["sharpness"],quality["brightness"]
        exposure=max(0.,min(1.,light/.1,(1.-light)/.1))
        return sharp/(sharp+100.)*exposure
    full_score=normalized(full)
    details=[]
    for region in regions:
        x1,y1,x2,y2=region["bbox"]
        quality=image_quality(frame[y1:y2,x1:x2])
        details.append({"hand":region.get("hand"),"bbox_xyxy":[x1,y1,x2,y2],
            "quality":quality,"normalized_quality":round(normalized(quality),6),
            "crop_complete":region.get("hand") not in clipped_hands})
    hand_score=sum(item["normalized_quality"]*(.85 if not item["crop_complete"] else 1.)
        for item in details)/len(details) if details else None
    score=full_score if hand_score is None else .6*full_score+.4*hand_score
    eligible=bool(math.isfinite(score) and full["score"]>=min_quality and score>=min_quality)
    return {"version":"controlled_image_quality_v1","eligible":eligible,"score":round(score,6),
        "full_frame_quality":full,"full_frame_normalized_quality":round(full_score,6),
        "reliable_hand_roi_count":len(details),"hand_roi_quality":details,
        "basis":"full_frame_and_reliable_hand_roi_quality" if details else "full_frame_quality_fallback",
        "fallback_reason":"" if details else "no_current_reliable_wrist_roi",
        "single_wrist_is_sufficient":len(details)==1,"minimum_quality":min_quality,
        "reason":"quality_eligible" if eligible else "image_quality_insufficient",
        "uses_object_classes":False,"uses_action_prompt":False,"is_ground_truth":False}
