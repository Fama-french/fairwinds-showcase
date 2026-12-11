"""Free text -> a structured trip plan, via an LLM (OpenRouter, the watcher's model).

The traveler writes whatever they know ("I'm at 165 Whitney Ave on Thursday, at my sister's in Princeton on
Friday, need to be in Miami one of the next two weekends"). The model only fills a fixed JSON schema: where
they could leave from on which days, where they could go, and questions when something needed is missing.
Plain code then checks every place and date (app.py), shows the plan back for confirmation, and everything
after that (scenarios, ranking, live check) is deterministic code: the model never ranks or prices anything.
Requests go only to providers that don't collect data (same setting as routefinder.watch.extract).
"""

from __future__ import annotations

import json
from datetime import date

import httpx

URL = "https://openrouter.ai/api/v1/chat/completions"

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "1-2 plain sentences restating the trip, addressed to 'you'"},
        "departures": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "where they leave from, as specific as given"},
                    "dates": {"type": "array", "items": {"type": "string", "description": "YYYY-MM-DD"}},
                    "why": {"type": "string", "description": "the traveler's own words for these days"},
                },
                "required": ["origin", "dates", "why"],
                "additionalProperties": False,
            },
        },
        "destinations": {"type": "array", "items": {"type": "string"}},
        "max_ground_hours": {"type": ["number", "null"]},
        "priority": {"type": "string", "enum": ["value", "cost", "time"]},
        "questions": {"type": "array", "items": {"type": "string"}},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "departures", "destinations", "max_ground_hours", "priority", "questions",
                 "assumptions"],
    "additionalProperties": False,
}

SYSTEM = """You turn a traveler's free-text description of a one-way US trip into a structured search plan.
Today is {today} ({weekday}). You never pick or rank trips; you only write down what the traveler said.

departures: every (place, days) the traveler could leave from.
- origin: the place they leave from on those days, as specific as they gave it: a street address with town and
  state if they gave one ("165 Whitney Ave, New Haven, CT"), else a town ("Princeton, NJ"), ZIP or airport code.
  Never invent an address. If they leave from different places on different days, make one entry per place.
- dates: every calendar day (YYYY-MM-DD) they could depart. Resolve relative dates against today; a date without
  a year is its next occurrence after today. "The weekend of the 15th" = the Friday and Saturday of that weekend.
  "Next weekend" = Friday and Saturday of next week. A week = its 7 days. Only days after today.
- why: the traveler's words for those days ("weekend of the 15th").
destinations: the places they would accept arriving at: city ("Miami, FL"), region ("South Florida"), state,
  airport code, or street address. Several if they named several ("Miami or Fort Lauderdale").
max_ground_hours: the most time they accept to reach a departure airport, if stated; else null.
priority: "cost" if they stress cheap/budget, "time" if fast/shortest/as soon as possible, else "value".
questions: ask ONLY for what is missing or truly ambiguous to search: no starting place, no destination, no days
  at all, a vague period longer than 3 weeks ("sometime in spring"), or "my place"/"home" with no address
  or town anywhere. Short, friendly, one per issue. If nothing is missing, return [].
assumptions: anything you decided that the traveler should confirm ("weekend = Friday or Saturday departure",
  "one-way: return flight not planned"). Keep each short.
summary: restate the trip in 1-2 sentences, second person ("You can leave from ... on ...")."""


class PlanError(Exception):
    pass


def parse(text: str, api_key: str, model: str, today: date | None = None, client: httpx.Client | None = None) -> dict:
    today = today or date.today()
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM.format(today=today.isoformat(), weekday=today.strftime("%A"))},
            {"role": "user", "content": text[:3000]},
        ],
        "response_format": {"type": "json_schema", "json_schema": {"name": "trip_plan", "strict": True,
                                                                   "schema": SCHEMA}},
        "provider": {"data_collection": "deny", "require_parameters": True},
        "temperature": 0,
    }
    if not api_key:
        raise PlanError("the trip reader is not configured")
    own = client is None
    client = client or httpx.Client(timeout=60)
    try:
        r = client.post(URL, json=body, headers={"Authorization": f"Bearer {api_key}"})
        if r.status_code != 200:
            raise PlanError(f"trip reader unavailable (HTTP {r.status_code}: {r.text[:160]})")
        content = r.json()["choices"][0]["message"].get("content") or ""
        content = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        return json.loads(content)
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
        raise PlanError(f"trip reader failed ({type(e).__name__})") from None
    finally:
        if own:
            client.close()
