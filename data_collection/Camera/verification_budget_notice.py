"""Pure budget notices: no ledger mutation, I/O, provider, audio or payloads."""
import math


def _number(value):
    return value if type(value) in (int,float) and math.isfinite(value) and value>=0 else None


class BudgetNoticeTracker:
    """update(verification) returns a bilingual state snapshot plus notify/changed.

    Limits accept a dict or argparse namespace, using runtime, engine or short
    names. Notifications deduplicate semantic state, never changing reservations.
    """
    def __init__(self,limits):
        aliases={"hourly_usd":("verification_hourly_usd","hourly_cost_limit_usd","hourly_usd"),
            "daily_usd":("verification_daily_usd","daily_cost_limit_usd","daily_usd"),
            "hourly_calls":("verification_hourly_calls","hourly_call_limit","hourly_calls"),
            "daily_calls":("verification_daily_calls","daily_call_limit","daily_calls"),
            "max_request_usd":("verification_max_request_usd","max_request_cost_usd","max_request_usd"),
            "required_reservation_usd":("required_reservation_usd",)}
        self.limits={}
        for name,keys in aliases.items():
            raw=next((limits[k] for k in keys if k in limits),None) if isinstance(limits,dict) else next((getattr(limits,k) for k in keys if hasattr(limits,k)),None)
            if raw is not None and _number(raw) is None:raise ValueError("Finite nonnegative budget limit required: "+name)
            self.limits[name]=_number(raw)
        self._last=None

    def update(self,verification):
        verification=verification if isinstance(verification,dict) else {}
        stats=verification.get("stats");stats=stats if isinstance(stats,dict) else {}
        budget=stats.get("budget") or {}
        budget=budget if isinstance(budget,dict) else {}
        available=budget.get("status")=="available";mock=budget.get("is_mock") is True or verification.get("backend")=="mock"
        experiment=budget.get("window_policy")=="entire_experiment_no_time_reset"
        totals={k:_number(budget.get(k)) for k in ("hour_calls","day_calls","hour_cost_usd","day_cost_usd")}
        events=verification.get("events");events=events if isinstance(events,list) else []
        reasons=[e.get("reason") for e in events if isinstance(e,dict) and e.get("event_type")=="budget_blocked"]
        provider=verification.get("provider_config");provider=provider if isinstance(provider,dict) else {}
        api=verification.get("api_configuration");api=api if isinstance(api,dict) else {}
        required=_number(api.get("required_reservation_usd"))
        if required is None:required=_number(provider.get("required_reservation_usd"))
        if required is None:required=self.limits["required_reservation_usd"]
        kind,reason,zh,en="none",None,"",""
        if budget.get("status")=="unavailable" or "budget_ledger_unavailable" in reasons:
            kind,reason="ledger_error","budget_ledger_unavailable";zh="预算账本不可用，已暂停新增AI请求。";en="Budget ledger unavailable; new AI requests are paused."
        elif not mock and ((required is not None and self.limits["max_request_usd"] is not None and required>self.limits["max_request_usd"]+1e-10) or
                any(r in ("request_cost_upper_bound_unavailable","invalid_cost_reservation") for r in reasons)):
            kind,reason="configuration_error","request_reservation_configuration";zh="单次请求预留额度不可用或超过单次上限，请检查配置。";en="Request reservation is unavailable or exceeds its per-request cap; check configuration."
        elif available:
            # Check BOTH cost windows before ANY call counter; a daily call
            # cap must never hide an already-exhausted hourly cost budget.
            for window,prefix,measure in (("daily","day","usd"),("hourly","hour","usd"),("daily","day","calls"),("hourly","hour","calls")):
                zwindow="实验总" if experiment else "今日" if window=="daily" else "本小时"
                ewindow="Experiment total" if experiment else "Daily" if window=="daily" else "Hourly"
                limit=self.limits[window+"_usd"];cost=totals[prefix+"_cost_usd"]
                if measure=="usd" and not mock and limit is not None and cost is not None and cost>=limit-1e-10:
                    kind,reason="cost_limit",window+"_cost_limit";zh=zwindow+"AI费用预算（估算及预留）已达上限，已停止新增付费请求。";en=ewindow+" AI cost budget (estimates and reservations) reached; new paid requests are paused.";break
                limit=self.limits[window+"_calls"];calls=totals[prefix+"_calls"]
                if measure=="calls" and limit is not None and calls is not None and calls>=limit:
                    kind,reason="call_limit",window+"_call_limit";zh=zwindow+"AI调用次数已达上限，已暂停新增请求。";en=ewindow+" AI call limit reached; new requests are paused.";break
            if kind=="none" and not mock:
                reserve=self.limits["max_request_usd"]
                for window,prefix in (("daily","day"),("hourly","hour")):
                    limit=self.limits[window+"_usd"];cost=totals[prefix+"_cost_usd"]
                    if reserve is not None and limit is not None and cost is not None and cost+reserve>limit+1e-10:
                        kind,reason="reservation_insufficient",window+"_reservation_insufficient";zh="剩余预算不足以预留下一次请求，已暂停新增付费请求。";en="Remaining budget cannot reserve the next request; new paid requests are paused.";break
        elif reasons and not mock:
            reason=next((r for r in reasons if r in ("hourly_cost_limit","daily_cost_limit","hourly_call_limit","daily_call_limit")),None)
            if reason:
                kind="call_limit" if "call" in reason else "reservation_insufficient"
                zh="调用次数已达上限。" if kind=="call_limit" else "剩余预算不足以预留下一次请求。"
                en="AI call limit reached." if kind=="call_limit" else "Remaining budget cannot reserve the next request."
        previous=self._last
        # Fresh available totals can release a cost/count hold. Missing ledger
        # information never certifies that a previously blocked budget recovered.
        if kind=="none" and previous and previous[0]!="none" and (not available or previous[0]=="configuration_error" and required is None):
            kind,reason,zh,en=previous
        key=(kind,reason);changed=previous is not None and key!=previous[:2]
        recovered=bool(changed and kind=="none" and available)
        if recovered:zh="预算现已可用，可以恢复新增AI请求。";en="Budget is available again; new AI requests may resume."
        self._last=(kind,reason,zh,en)
        if mock and zh:zh="[模拟，无实际收费] "+zh;en="[Mock; no real charge] "+en
        snapshot={**totals,"limits":dict(self.limits),"is_mock":mock,"required_reservation_usd":required,
            "ledger_status":budget.get("status") if budget.get("status") in ("available","unavailable") else "not_started",
            "window_policy":"entire_experiment_no_time_reset" if experiment else "rolling_hour_day",
            "costs_include_unknown_usage_reservations":budget.get("costs_include_unknown_usage_reservations") is True,
            "costs_are_estimates_and_reservations_not_billing_statement":True}
        return {"state":"recovered" if recovered else "blocked" if kind!="none" else "ready" if available else "unknown",
            "status":"available" if kind=="none" and available else "blocked" if kind!="none" else "unknown",
            "kind":"recovery" if recovered else kind,"reason":"budget_available_again" if recovered else reason,
            "message_zh":zh,"message_en":en,"notify":bool((kind!="none" and (previous is None or changed)) or recovered),
            "changed":bool(changed or previous is None and kind!="none"),"snapshot":snapshot}
