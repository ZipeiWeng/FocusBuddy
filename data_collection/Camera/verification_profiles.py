"""Explicit online/offline latency profiles; selecting one never calls AI.

Latency/accuracy are measured outcomes, not promises made by these settings.
Profiles never switch models, reasoning effort or budgets on failure.
"""
from copy import deepcopy


PROFILES = {
    "live": {"model": "gpt-6.1-sol", "reasoning_effort": "medium", "max_output_tokens": 8192,
             "timeout_seconds": 60., "response_style": "compact", "max_request_usd": .25, "default_total_cap_usd": 1.},
    # Wire-only experiment: same model, effort, fields, full image and thresholds.
    "live-compact": {"model": "gpt-6.1-sol", "reasoning_effort": "medium", "max_output_tokens": 8192,
                     "timeout_seconds": 60., "response_style": "compact", "max_request_usd": .25, "default_total_cap_usd": 1.},
    "live-terra": {"model": "gpt-6.1-terra", "reasoning_effort": "medium", "max_output_tokens": 8192,
                   "timeout_seconds": 60., "response_style": "compact", "max_request_usd": .13, "default_total_cap_usd": 1.},
    # Explicit speed-priority candidate; latency and accuracy remain unmeasured.
    "live-luna": {"model": "gpt-6-luna", "reasoning_effort": "none", "max_output_tokens": 8192,
                  "timeout_seconds": 60., "response_style": "compact", "max_request_usd": .02, "default_total_cap_usd": 1.},
    "sol61-max": {"model": "gpt-6.1-sol", "reasoning_effort": "max", "max_output_tokens": 32768,
                  "timeout_seconds": 180., "response_style": "concise", "max_request_usd": .5, "default_total_cap_usd": 1.},
    # Opt-in latency experiment, not an accuracy-equivalent replacement.
    "live-fast": {"model": "gpt-6.2-sol", "reasoning_effort": "low", "max_output_tokens": 4096,
                  "timeout_seconds": 60., "response_style": "compact", "max_request_usd": .25, "default_total_cap_usd": 1.},
    # Explicit optional third view; never silently increase an existing budget.
    "live-scene": {"model": "gpt-6.1-sol", "reasoning_effort": "medium", "max_output_tokens": 8192,
                   "timeout_seconds": 60., "response_style": "compact", "max_request_usd": .35, "default_total_cap_usd": 1.4,
                   "max_context_crops":2,"context_view_policy":"target_and_scene"},
    "offline-max": {"model": "gpt-6.2-sol", "reasoning_effort": "max", "max_output_tokens": 32768,
                    "timeout_seconds": 600., "response_style": "standard", "max_request_usd": .50, "default_total_cap_usd": 2.},
}

# Explicit configured estimates, selected with the model rather than copied
# from a cheaper profile. A reservation is a ceiling, not an actual API bill.
MODEL_TOKEN_RATES = {"gpt-6.1-sol": (2., 10.), "gpt-6.1-terra": (1., 5.), "gpt-6-luna": (.1, .5),
                     "gpt-6.2-astra": (8., 40.), "gpt-6.2-sol": (2., 10.)}


def get_profile(name="live"):
    if name not in PROFILES:
        raise ValueError("Choose live, live-compact, live-terra, live-luna, live-fast, live-scene, sol61-max or offline-max; no automatic escalation is performed")
    settings=deepcopy(PROFILES[name])
    input_rate,output_rate=MODEL_TOKEN_RATES[settings["model"]]
    return {"profile": name, "input_usd_per_million": input_rate,
            "output_usd_per_million": output_rate, "context_crops": True, "max_context_crops": 1,
            "context_view_policy":"targeted", "measured_latency_seconds": None, "accuracy_verified": False,
            **settings}


def profile_arguments(name="live"):
    profile = get_profile(name)
    return ["--ai-model", profile["model"], "--ai-reasoning-effort", profile["reasoning_effort"],
            "--ai-max-output-tokens", str(profile["max_output_tokens"]),
            "--ai-timeout-seconds", str(profile["timeout_seconds"]),
            "--ai-response-style", profile["response_style"],
            "--ai-input-usd-per-million", str(profile["input_usd_per_million"]),
            "--ai-output-usd-per-million", str(profile["output_usd_per_million"]),
            "--ai-context-crops", "--ai-max-context-crops", str(profile["max_context_crops"]),
            "--ai-context-view-policy",profile["context_view_policy"], "--camera-taxonomy", "fixed_v1",
            "--verification-max-request-usd", str(profile["max_request_usd"])]
