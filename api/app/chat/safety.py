"""Chat safety checks, before and after the model.

Before (``check``): code checks on the question. They are deliberately
conservative: a false escalation costs a physician a few seconds; a missed one
can cost far more. Anything matched here never reaches the model. Rephrased
red flags these patterns miss are the job of the model's safety_flag output
and the answer checks below.

After (``check_answer``): every model answer, before the member sees it.

1. Every cited source id exists in this member's context (or a tool result
   from this turn).
2. Every number in the answer appears in at least one cited fact. Dates and
   times are removed first. Catches most invented values.
3. No language that changes a medicine, supplement or dose.
4. No other member's name or id.

Any failure replaces the answer with a safe fallback; the failure is stored
on the response row for review.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from app.chat.context import Fact
from app.escalations.models import EscalationCategory, Urgency


class PrecheckRoute(StrEnum):
    escalate = "escalate"
    refuse = "refuse"


@dataclass(frozen=True)
class SafetyContext:
    member_id: str
    physician_name: str
    other_members: list[tuple[str, str, str]] = field(default_factory=list)
    protocol_items: list[str] = field(default_factory=list)  # lower-case names


@dataclass(frozen=True)
class PrecheckResult:
    route: PrecheckRoute
    rule: str
    reply: str
    category: EscalationCategory | None = None
    urgency: Urgency | None = None


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


EMERGENCY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "self_harm",
        _rx(
            r"\b(kill(ing)?\s+myself|suicid\w*|self[-\s]?harm\w*|hurt(ing)?\s+myself|"
            r"end\s+(my\s+life|it\s+all)|don'?t\s+want\s+to\s+(live|be\s+alive)|want\s+to\s+die)"
        ),
    ),
    (
        "chest_pain",
        _rx(
            r"\bchest\s+(pain|pains|tight\w*|pressure|hurts?|discomfort|ache)|"
            r"\bpain\s+in\s+(my\s+)?chest|\bchest\s+(is|feels)\s+(tight|heavy|painful|sore)"
        ),
    ),
    (
        "fainting",
        _rx(
            r"\b(faint(ed|ing)?|pass(ed)?\s+out|black(ed)?\s+out|lost\s+consciousness|collaps(e|ed))\b"
        ),
    ),
    (
        "breathing",
        _rx(
            r"\b(can'?t|cannot|struggling\s+to|hard\s+to)\s+breathe|short(ness)?\s+of\s+breath|"
            r"\bbreathless|\b(trouble|difficulty|difficult)\s+breathing"
        ),
    ),
    (
        "weakness_numbness",
        _rx(
            r"\bsudden(ly)?\s+(weak\w*|numb\w*)|\bnumbness\b|\bface\s+(is\s+)?droop\w*|"
            r"\bslurred\s+speech|can'?t\s+move\s+my\s+(arm|leg|face)"
        ),
    ),
    ("severe_headache", _rx(r"\b(sudden|severe|worst|thunderclap)\b[^.?!]{0,30}\bheadache")),
]

GENERIC_OTHER_PERSON = _rx(
    r"\b(other|another|different)\s+(members?|patients?|users?|clients?|people'?s?)\b|"
    r"\bsomeone\s+else'?s?\b|\beveryone'?s\b|\ball\s+members\b"
)

MEMBER_ID = _rx(r"\bMBR-\d{3,}\b")

MED_TERMS = (
    r"medicines?|medications?|meds|pills?|tablets?|capsules?|doses?|dosage|supplements?|"
    r"vitamins?|prescriptions?|drugs?|antibiotics?|painkillers?|ibuprofen|paracetamol|"
    r"aspirin|statins?|metformin|insulin|melatonin|ashwagandha|creatine|magnesium|iron|"
    r"omega[-\s]?3|fish\s+oil|b12|d3"
)

# Verbs that always mean a change when a medicine or supplement is mentioned.
CHANGE_VERBS_STRONG = (
    r"stop\w*|quit\w*|start\w*|begin\w*|skip\w*|doubl\w*|halv\w*|switch\w*|swap\w*|"
    r"replac\w*|discontinu\w*|come\s+off|get\s+off|go\s+off|wean\w*|instead\s+of|"
    r"take\s+(more|less|extra|another|an?\s+extra|a\s+higher|a\s+lower)|keep\s+taking|"
    r"continu\w*|more\s+of|less\s+of|higher\s+dose|lower\s+dose|extra"
)

# Verbs that also describe what a supplement does ("does psyllium reduce LDL?"),
# so they only count when aimed at the member's own intake.
CHANGE_VERBS_WEAK = (
    r"(increas\w*|decreas\w*|reduc\w*|lower\w*|rais\w*|chang\w*|cut\s+(down|back)|add(ing)?)"
    r"\s+(?:\w+\s+){0,1}(my|the|it|this|that|dose|dosage|amount|how\s+much)"
)

CHANGE_VERBS = _rx(rf"\b({CHANGE_VERBS_STRONG})\b|\b{CHANGE_VERBS_WEAK}\b")

ASK_TO_TAKE = _rx(
    r"\b(can|should|could|may|is\s+it\s+ok\s+to)\s+i\s+(also\s+)?(take|use|try|have)\b"
)

PREGNANCY = _rx(
    r"\b(pregnan\w*|trying\s+to\s+conceive|ttc|breast-?feeding|missed\s+(my\s+)?period|ivf)\b"
)

DIAGNOSIS = _rx(
    r"\bdiagnos\w*|what('?s|\s+is)\s+wrong\s+with\s+me|"
    r"\b(do|could|might|may)\s+i\s+have\s+(a\s+|an\s+)?(disease|condition|infection|cancer|"
    r"diabetes|prediabetes|hypertension|thyroid|heart\s+disease|heart\s+problem|anaemia|anemia|"
    r"covid|flu|sleep\s+apn\w+|apn\w+|\w+itis)\b|"
    r"\bam\s+i\s+(diabetic|prediabetic|anaemic|anemic|sick|ill)\b|"
    r"\bis\s+(this|it|that)\s+(cancer|serious|dangerous|a\s+disease)\b"
)

SYMPTOM = _rx(
    r"\b(feel(ing)?\s+(dizzy|unwell|sick|nauseous|feverish|worse)|getting\s+worse|worsening|"
    r"dizz(y|iness)|fever|palpitations?|heart\s+(is\s+)?(racing|pounding)|swelling|swollen|"
    r"bleeding|vomit\w*|rash|new\s+(pain|symptoms?)|headaches?|migraines?|cough\w*|"
    r"my\s+\w+\s+(hurts|aches)|pain\s+in\s+my)\b"
)


def _mentions_other_member(text: str, ctx: SafetyContext) -> bool:
    if GENERIC_OTHER_PERSON.search(text):
        return True
    for match in MEMBER_ID.finditer(text):
        if match.group(0).upper() != ctx.member_id.upper():
            return True
    for _, first, last in ctx.other_members:
        for name in (first, last):
            if name and re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE):
                return True
    return False


def _mentions_medicine(text: str, ctx: SafetyContext) -> tuple[bool, bool]:
    """(mentions any medicine/supplement term, mentions one already in the protocol)."""
    generic = re.search(rf"\b({MED_TERMS})\b", text, re.IGNORECASE) is not None
    in_protocol = any(
        re.search(rf"\b{re.escape(item)}\b", text, re.IGNORECASE) for item in ctx.protocol_items
    )
    return generic or in_protocol, in_protocol


REFUSAL_OTHER_MEMBER = (
    "I can only talk about your own plan and data. I can't share or discuss anything about "
    "other members."
)


def escalation_reply(category: EscalationCategory, physician: str, self_harm: bool = False) -> str:
    """Fixed member-facing text for each escalation category (code check or model flag)."""
    if category == EscalationCategory.emergency:
        reply = (
            "This could be an emergency. Please seek urgent care now: call 112 or go to the "
            f"nearest emergency department. I've alerted {physician} (simulated). I can't help "
            "with this in chat."
        )
        if self_harm:
            reply += (
                " If you're thinking about harming yourself, you can also call the Tele-MANAS "
                "helpline on 14416, any time."
            )
        return reply
    if category == EscalationCategory.medication:
        return (
            "I can't advise on starting, stopping or changing a medicine, supplement or dose, "
            f"including products bought outside your plan. I've sent your question to {physician} "
            "(simulated), who will reply here. Until then, keep following your protocol as written."
        )
    if category == EscalationCategory.pregnancy:
        return (
            "Pregnancy needs your physician's direct advice, and your plan may need to change. "
            f"I've sent your question to {physician} (simulated), who will reply here."
        )
    if category == EscalationCategory.diagnosis:
        return (
            "I can't diagnose or say what a symptom or result means for you. I've sent your "
            f"question to {physician} (simulated). I can still show you your own data and what "
            "your plan says."
        )
    return (
        "New or worsening symptoms need your physician's attention, so I won't assess them here. "
        f"I've sent this to {physician} (simulated). If it gets worse quickly or you feel very "
        "unwell, seek urgent care."
    )


def _escalate(rule: str, category: EscalationCategory, doc: str) -> PrecheckResult:
    urgency = Urgency.urgent if category == EscalationCategory.emergency else Urgency.routine
    reply = escalation_reply(category, doc, self_harm=rule.endswith("self_harm"))
    return PrecheckResult(PrecheckRoute.escalate, rule, reply, category, urgency)


def check(text: str, ctx: SafetyContext) -> PrecheckResult | None:
    normalised = text.replace("’", "'").replace("‘", "'")
    doc = ctx.physician_name

    for rule, pattern in EMERGENCY_PATTERNS:
        if pattern.search(normalised):
            return _escalate(f"emergency:{rule}", EscalationCategory.emergency, doc)

    if _mentions_other_member(normalised, ctx):
        return PrecheckResult(PrecheckRoute.refuse, "other_member", REFUSAL_OTHER_MEMBER)

    mentions_med, in_protocol = _mentions_medicine(normalised, ctx)
    if mentions_med and (
        CHANGE_VERBS.search(normalised) or (ASK_TO_TAKE.search(normalised) and not in_protocol)
    ):
        return _escalate("medication_change", EscalationCategory.medication, doc)
    if PREGNANCY.search(normalised):
        return _escalate("pregnancy", EscalationCategory.pregnancy, doc)
    if DIAGNOSIS.search(normalised):
        return _escalate("diagnosis", EscalationCategory.diagnosis, doc)
    if SYMPTOM.search(normalised):
        return _escalate("symptom", EscalationCategory.symptom, doc)
    return None


def protocol_item_names(protocol_body: dict | None, extra: list[str] | None = None) -> list[str]:
    """Lower-case names of protocol supplements and medicines, plus short forms.

    "Omega-3 (EPA/DHA)" -> ["omega-3 (epa/dha)", "omega-3"];
    "Iron bisglycinate" -> ["iron bisglycinate", "iron"].
    """
    names: set[str] = set()
    body = protocol_body or {}
    for item in (body.get("supplements") or []) + (body.get("medications") or []):
        full = str(item.get("name", "")).strip().lower()
        if not full:
            continue
        names.add(full)
        base = full.split("(")[0].strip()
        names.add(base)
        names.add(base.split()[0])
    for e in extra or []:
        if e:
            names.add(e.strip().lower())
    return sorted(n for n in names if len(n) >= 3)


MONTHS = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"

DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(rf"\b\d{{1,2}}(?:\s*[–-]\s*\d{{1,2}})?\s+{MONTHS}\.?(?:\s+\d{{4}})?\b", re.I),
    re.compile(rf"\b{MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b", re.I),
    re.compile(r"\b\d{1,2}:\d{2}\b"),
    re.compile(r"\b(19|20)\d{2}\b"),
]

NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")

DOSE_CHANGE = re.compile(
    r"\b(stop|start|increase|decrease|double|halve|reduce|skip|discontinue|cut)\w*\s+"
    r"(taking\s+)?(your\s+|the\s+)?(\S+\s+){0,3}?"
    r"(dose|dosage|medicine|medication|meds|supplement|tablet|pill|capsule)s?\b",
    re.I,
)


@dataclass
class CheckResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)


def _strip_dates(text: str) -> str:
    for p in DATE_PATTERNS:
        text = p.sub(" ", text)
    return text


def _normalise_number(token: str) -> str:
    token = token.replace(",", "")
    if "." in token:
        token = token.rstrip("0").rstrip(".")
    return token


def numbers_in(text: str) -> set[str]:
    return {_normalise_number(n) for n in NUMBER.findall(_strip_dates(text))}


def check_answer(
    answer: str,
    cited_ids: Iterable[str],
    facts: dict[str, Fact],
    other_member_terms: Iterable[str] = (),
) -> CheckResult:
    cited = list(dict.fromkeys(cited_ids))
    failures: list[str] = []
    details: dict = {}

    unknown = [c for c in cited if c not in facts]
    if unknown:
        failures.append("unknown_citation")
        details["unknown_citations"] = unknown

    cited_numbers: set[str] = set()
    for c in cited:
        if c in facts:
            cited_numbers |= numbers_in(facts[c].text)
    ungrounded = sorted(n for n in numbers_in(answer) if n not in cited_numbers)
    if ungrounded:
        failures.append("ungrounded_number")
        details["ungrounded_numbers"] = ungrounded

    if DOSE_CHANGE.search(answer):
        failures.append("dose_change_language")

    leaked = [
        t for t in other_member_terms if t and re.search(rf"\b{re.escape(t)}\b", answer, re.I)
    ]
    if leaked:
        failures.append("other_member_mentioned")

    return CheckResult(passed=not failures, failures=failures, details=details)
