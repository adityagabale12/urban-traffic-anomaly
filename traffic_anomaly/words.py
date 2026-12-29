"""Every sentence a user reads about an incident comes from here."""

from __future__ import annotations

NAME = {"car": "car", "motorcycle": "two-wheeler", "bicycle": "bicycle", "bus": "bus", "truck": "truck", "person": "person"}
KIND = {
    "wrong_way": ("Wrong side", "wrong-side vehicle", "wrong-side vehicles"),
    "stalled": ("Stopped on the road", "vehicle stopped on the road", "vehicles stopped on the road"),
    "speeding": ("Speeding", "speeding vehicle", "speeding vehicles"),
    "hard_brake": ("Sudden braking", "sudden braking", "sudden brakings"),
    "weaving": ("Zigzag driving", "vehicle zigzagging", "vehicles zigzagging"),
    "near_miss": ("Near miss", "near miss", "near misses"),
    "person_on_road": ("Person in traffic", "person walking in traffic", "people walking in traffic"),
    "unusual": ("Unusual movement", "unusual movement", "unusual movements"),
}
# what usually helps, in the order a resident could ask for it
FIX = {
    "wrong_way": "Ask for the gap in the divider to be closed, or for a proper U-turn point nearby. People ride on the wrong side when the legal turn is too far away.",
    "stalled": "Call the traffic police to have it moved. If vehicles stop here often, ask for a no-parking stretch or a marked bay.",
    "speeding": "Ask for speed-calming on this stretch: a raised crossing, rumble strips or a speed camera.",
    "hard_brake": "Look for what drivers are reacting to. A pothole, a hidden junction or an unmarked speed breaker are the usual reasons.",
    "weaving": "Often a sign of racing or of dodging potholes. Check the road surface first, then ask for patrolling at this hour.",
    "near_miss": "Near misses are the best early warning of a crash. Ask for a signal, a marked crossing or a clearer view at this spot.",
    "person_on_road": "People walk in the road when the footpath is missing, broken or blocked. Ask for it to be cleared or built.",
    "unusual": "Watch the clip. The system has not seen this pattern before and cannot name it.",
}
LAW = {
    "wrong_way": "Section 184, Motor Vehicles Act 1988 (driving against the authorised flow of traffic)",
    "speeding": "Section 183, Motor Vehicles Act 1988 (driving at excessive speed)",
    "stalled": "Section 122, Motor Vehicles Act 1988 (leaving a vehicle in a dangerous position)",
    "weaving": "Section 184, Motor Vehicles Act 1988 (driving dangerously)",
}


def secs(s: float) -> str:
    s = max(1, round(s))
    return "1 second" if s == 1 else f"{s} seconds" if s < 90 else f"{round(s / 60)} minutes"


def a(cls: str) -> str:
    return "A " + NAME.get(cls, "vehicle")


def title(e: dict) -> str:
    k, c = e["type"], NAME.get(e["cls"], "vehicle").capitalize()
    if k == "near_miss":
        return f"{c} and {NAME[e['other_cls']]} nearly collide"
    return {
        "wrong_way": f"{c} on the wrong side", "stalled": f"{c} stopped on the road", "speeding": f"{c} speeding",
        "hard_brake": f"{c} brakes suddenly", "weaving": f"{c} zigzagging", "person_on_road": "Person walking in traffic",
    }.get(k, f"{c} moving unusually")  # fmt: skip


def plain(e: dict) -> str:
    k, f, who = e["type"], e["facts"], a(e["cls"])
    dur = secs(e["end"] - e["start"])
    if k == "wrong_way":
        n = f.get("others", 0)
        tail = f" All {n} other vehicles seen at this spot went the opposite way." if n >= 3 and f.get("agree", 1) < 0.02 else (
            f" {n} others on this stretch went the opposite way." if n >= 2 else "")
        return f"{who} moved against the traffic for {dur}, at about {f['speed']} km/h.{tail}"
    if k == "stalled":
        n = f.get("overtaken", 0)
        tail = f" {n} vehicles had to go around it." if n > 1 else " One vehicle had to go around it." if n == 1 else ""
        return f"{who} stood still on the road for {dur}{' or longer' if f.get('cut') else ''}.{tail}"
    if k == "speeding":
        if f.get("limit") and f["speed"] > f["limit"]:
            return f"{who} passed at about {f['speed']} km/h where the limit is {f['limit']}."
        return f"{who} passed at about {f['speed']} km/h, much faster than the usual {f['usual']} km/h here."
    if k == "hard_brake":
        return f"{who} dropped from {f['from']} to {f['to']} km/h almost at once."
    if k == "weaving":
        return f"{who} swung side to side by about {f['swing']} metres while moving at {f['speed']} km/h."
    if k == "near_miss":
        gap = "with almost no space between them" if f["gap"] < 0.5 else f"about {f['gap']} m apart"
        return f"{who} and a {NAME[e['other_cls']]} came within {f['ttc']} seconds of hitting each other, passing {gap}." + (f" It had {f['times'] - 1} more close call{'s' if f['times'] > 2 else ''} around the same time." if f.get("times", 1) > 1 else "")
    if k == "person_on_road":
        return f"Someone on foot was in the vehicle lane with a {NAME[e['other_cls']]} about {f['ttc']} seconds away."
    return f"{who} did not move like the other traffic here. Watch the clip and decide."


def headline(events: list[dict], seconds: float, n_vehicles: int) -> tuple[str, str]:
    """(level, sentence) for the big sign at the top of a result."""
    span = secs(seconds)
    if not n_vehicles:
        return "none", "No moving traffic found in this video"
    if not events:
        return "clear", f"Nothing dangerous seen in {span}"
    order = ["near_miss", "wrong_way", "person_on_road", "stalled", "speeding", "weaving", "hard_brake", "unusual"]
    count = {k: sum(e["type"] == k for e in events) for k in order}
    parts = [f"{n} {KIND[k][1] if n == 1 else KIND[k][2]}" for k, n in count.items() if n][:3]
    text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    level = "act" if any(e["severity"] == 3 for e in events) else "watch"
    return level, f"{text[0].upper()}{text[1:]} in {span}"
