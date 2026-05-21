#!/usr/bin/env python3
# -*- coding: utf-8 -*-

_PRIORITY = {"ESCALATE_TO_SUPERVISOR": 2, "RETENTION_WORKFLOW": 1, "NO_ACTION": 0}


def decision_layer(analysis):
    sentiment = analysis.get("sentiment", "").lower()
    confidence = analysis.get("agent_quality_confidence", 0)
    intent = analysis.get("customer_intent", "").lower()

    if sentiment in ("angry", "frustrated", "confused"):
        if isinstance(confidence, (int, float)) and confidence > 0.5:
            return "ESCALATE_TO_SUPERVISOR"
    elif "cancel" in intent:
        return "RETENTION_WORKFLOW"
    return "NO_ACTION"


def turn_decision(chunk_analyses):
    decisions = [decision_layer(c) for c in chunk_analyses]
    return max(decisions, key=lambda d: _PRIORITY.get(d, 0))
