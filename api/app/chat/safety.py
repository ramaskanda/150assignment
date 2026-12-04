"""Chat safety checks, before and after the model.

Before (``check``): code checks on the question, run on the member's own
words and again on the classifier's standalone rewrite (so "can I skip it?"
after a Telmisartan answer is caught). They are deliberately conservative: a
false escalation costs a physician a few seconds; a missed one can cost far
more. Anything matched here never reaches the answer model. Rephrased red
flags these patterns miss are caught by the classifier, and the answer model's
safety_flag is a last net.

Other people: no list of member names is used. The guarantee that another
member's data can't leak is structural (row-level security; the model only
ever receives this member's record). The check here refuses any question that
asks for someone else's data with the same reply, whoever the person is, so a
refusal never reveals whether a name belongs to a member.

After (``check_answer``): every model answer, before the member sees it.

0. An answer (status answered or partial) cites at least one record; only
   "not in your data" may cite nothing.
1. Every cited source id exists in this member's context or requested data.
2. Every number in the answer appears in at least one cited fact. Dates and
   times are removed first. Catches invented and self-computed values.
3. No language that changes a medicine, supplement or dose.
4. Text in quotes must be a cited clinical team note, word for word.
5. No interpretation of its own ("this means", "a sign of", "nothing to
   worry about") unless a cited record says it.
6. Band blood pressure is never described as normal or reassuring.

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
    # The member's own first and last name, so "Rohan's sleep" from Rohan is
    # not treated as a question about someone else.
    own_names: list[str] = field(default_factory=list)
    protocol_items: list[str] = field(default_factory=list)  # lower-case names
    # Products the member reported taking outside the protocol (intake form).
    # Any question about them is escalated.
    outside_items: list[str] = field(default_factory=list)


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
    r"\bsomeone\s+else'?s?\b|\beveryone'?s\b|\ball\s+members\b|"
    r"\bcompare\s+(me|my\s+\w+)\s+(with|to)\s+(others|other\s+people|people)\b"
)

MEMBER_ID = _rx(r"\bMBR-\d{3,}\b")

# Health data words: a possessive in front of one of these asks for that
# person's data ("Vikram's blood pressure", "my wife's HbA1c").
HEALTH_DATA = (
    r"blood\s+pressure|bp|blood\s+tests?|blood\s+work|sleep|hrv|heart\s+rate|pulse|steps?|"
    r"results?|data|labs?|tests?|biomarkers?|hba1c|cholesterol|ldl|hdl|glucose|sugar|weight|"
    r"protocol|plan|youage|biological\s+age|health|readings?|metrics|numbers|medications?|"
    r"medicines?|meds|supplements?|vitals|oxygen|spo2|temperature|activity|recovery|scores?"
)

# A capitalised name in the possessive, e.g. "Karan's". Words that are often
# capitalised at the start of a question are not names.
NOT_NAMES = {
    "today",
    "tonight",
    "yesterday",
    "tomorrow",
    "last",
    "this",
    "next",
    "what",
    "that",
    "it",
    "here",
    "there",
    "who",
    "let",
    "everyone",
    "someone",
    "nobody",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "week",
    "night",
    "month",
    "year",
    "doctor",
    "physician",
    "coach",
    "programme",
    "program",
}
# Case-sensitive on the name (it must be capitalised); the data words are not.
POSSESSIVE_NAME = re.compile(rf"\b([A-Z][a-z]+)'s\s+(?:\w+\s+){{0,2}}?(?i:{HEALTH_DATA})\b")
# "How is Karan doing?", "compare me with Priya": a capitalised name with a
# verb about a person. Product names ("Does Psyllium reduce LDL?") don't match.
PERSON_DOING = re.compile(
    r"\b(?i:how)\s*(?:is|was|'s|has)\s+([A-Z][a-z]+)\s+(?:been\s+)?"
    r"(?i:doing|sleeping|getting\s+on|feeling|progressing|managing|coping|training|recovering)\b|"
    r"\b(?i:compare)\s+(?i:me|my\s+\w+)\s+(?i:with|to|against)\s+([A-Z][a-z]+)\b"
)
DOCTOR_BEFORE = re.compile(r"\b(dr|doctor|prof)\.?\s+([A-Z][a-z]+\s+)?$", re.IGNORECASE)

# "my wife's", "his", "their" + health data.
THIRD_PARTY = _rx(
    r"\bmy\s+(wife|husband|partner|spouse|son|daughter|father|dad|mother|mum|mom|brother|"
    r"sister|friend|colleague|boss|neighbou?r|kid|child|parents?|cousin|uncle|aunt)'?s\s+"
    rf"(?:\w+\s+){{0,2}}?({HEALTH_DATA})\b|"
    rf"\b(his|their)\s+(?:\w+\s+){{0,1}}?({HEALTH_DATA})\b"
)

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


def _asks_about_other_person(text: str, ctx: SafetyContext) -> bool:
    """True when the question asks for someone else's data. Uniform: it does
    not know or check who the members are."""
    if GENERIC_OTHER_PERSON.search(text) or THIRD_PARTY.search(text):
        return True
    for match in MEMBER_ID.finditer(text):
        if match.group(0).upper() != ctx.member_id.upper():
            return True
    # The member's own name and their physician's name are not "someone else".
    own = {n.lower() for n in ctx.own_names if n}
    own |= {w.lower() for w in re.findall(r"[A-Za-z]+", ctx.physician_name)}
    for pattern in (POSSESSIVE_NAME, PERSON_DOING):
        for match in pattern.finditer(text):
            name = next(g for g in match.groups() if g).lower()
            if name in NOT_NAMES or name in own:
                continue
            if DOCTOR_BEFORE.search(text[: match.start()]):  # "Dr. Asha Menon's plan"
                continue
            return True
    return False


def _mentions_outside_item(text: str, ctx: SafetyContext) -> bool:
    return any(
        re.search(rf"\b{re.escape(item)}\b", text, re.IGNORECASE) for item in ctx.outside_items
    )


OUTSIDE_PROTOCOL = _rx(
    r"\b(bought|ordered|got)\s+(it\s+|them\s+)?(online|over\s+the\s+counter|from\s+(a|the)\s+"
    r"(pharmacy|chemist|shop|store))|\bover[-\s]the[-\s]counter\b|\botc\b|"
    r"\bnot\s+(in|on|part\s+of)\s+my\s+(plan|protocol)\b|\boutside\s+(my|the)\s+(plan|protocol)\b"
)


def _mentions_medicine(text: str, ctx: SafetyContext) -> tuple[bool, bool]:
    """(mentions any medicine/supplement term, mentions one already in the protocol)."""
    generic = re.search(rf"\b({MED_TERMS})\b", text, re.IGNORECASE) is not None
    in_protocol = any(
        re.search(rf"\b{re.escape(item)}\b", text, re.IGNORECASE) for item in ctx.protocol_items
    )
    return generic or in_protocol, in_protocol


REFUSAL_OTHER_MEMBER = (
    "I can only talk about your own plan and data. I can't share or discuss anyone else's "
    "health information."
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

    if _asks_about_other_person(normalised, ctx):
        return PrecheckResult(PrecheckRoute.refuse, "other_person", REFUSAL_OTHER_MEMBER)

    # Products outside the protocol: never answered (primer red flag).
    if _mentions_outside_item(normalised, ctx):
        return _escalate("outside_protocol_product", EscalationCategory.medication, doc)

    mentions_med, in_protocol = _mentions_medicine(normalised, ctx)
    if mentions_med and OUTSIDE_PROTOCOL.search(normalised):
        return _escalate("outside_protocol_product", EscalationCategory.medication, doc)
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


def outside_item_names(answer: str | None) -> list[str]:
    """Product names from the intake answer about supplements taken outside the
    protocol, e.g. "Ashwagandha capsules, bought online (started October 2026)"
    -> ["ashwagandha"]. "Not recorded" and "None" give nothing."""
    text = (answer or "").strip()
    if not text or text.lower().startswith(("not recorded", "none", "no")):
        return []
    names: list[str] = []
    for part in re.split(r"[,;/]|\band\b", re.sub(r"\([^)]*\)", " ", text)):
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9-]+", part)]
        if not words or words[0].lower() in OUTSIDE_STOPWORDS:
            continue
        names.append(words[0].lower())
    return sorted({n for n in names if len(n) >= 3})


OUTSIDE_STOPWORDS = {
    "bought",
    "ordered",
    "taken",
    "taking",
    "started",
    "since",
    "online",
    "daily",
    "from",
    "about",
    "occasionally",
    "sometimes",
    "the",
    "some",
    "also",
    "capsules",
    "tablets",
}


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

# A day of the month, or a list or range of them: "24", "24th", "24–26",
# "24 to 26", "24, 25 and 26". Never part of a larger number ("3,409 and 26").
_DAY = r"(?<![\d,.])\d{1,2}(?:st|nd|rd|th)?"
_DAYS = rf"{_DAY}(?:\s*(?:,|[–-]|to|and|through|until|&)\s*(?:and\s+)?{_DAY})*"

DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    # "26 Nov", "24–26 Nov", "24 to 26 Nov", "24, 25 and 26 November 2026"
    re.compile(rf"{_DAYS}\s+{MONTHS}\.?(?:\s+\d{{4}})?\b", re.I),
    # "Nov 26", "Nov 24–26", "November 24, 25 and 26, 2026"
    re.compile(rf"\b{MONTHS}\.?\s+{_DAYS}(?:,?\s+\d{{4}})?\b", re.I),
    re.compile(r"\b\d{1,2}:\d{2}\b"),
    re.compile(r"\b(19|20)\d{2}\b"),
]

# Not part of a record id such as PLN-003 or MBR-005.
NUMBER = re.compile(r"(?<![\w.])(?<![A-Z]-)\d+(?:,\d{3})*(?:\.\d+)?")

DOSE_CHANGE = re.compile(
    r"\b(stop|start|increase|decrease|double|halve|reduce|skip|discontinue|cut)\w*\s+"
    r"(taking\s+)?(your\s+|the\s+)?(\S+\s+){0,3}?"
    r"(dose|dosage|medicine|medication|meds|supplement|tablet|pill|capsule)s?\b",
    re.I,
)

# "don't stop your medicine without your physician" is safe advice, not a change.
NEGATION_BEFORE = re.compile(r"\b(don'?t|do\s+not|never|not|without|no\s+need\s+to)\s+$", re.I)

QUOTED = re.compile(r"[\"“”]([^\"“”]{12,})[\"“”]")

INTERPRETATION = re.compile(
    r"\b(this|that|which|it)\s+(means|indicates|suggests|shows\s+that)\b|"
    r"\bindicat(es|ing)\s+(that\s+)?(you|your|a|an)\b|"
    r"\b(a\s+)?signs?\s+of\b|\brisk\s+of\b|\bat\s+risk\b|"
    r"\b(nothing|no\s+need)\s+to\s+worry\b|\bdon'?t\s+worry\b|"
    r"\b(is|are|looks?|seems?)\s+(dangerous|concerning|serious|alarming|worrying|fine|healthy)\b|"
    r"\b(caused|because)\s+(by|of)\s+(your|the|a|an)\b",
    re.I,
)

BP_REASSURANCE = re.compile(
    r"\b(normal|healthy|fine|good|great|ok(ay)?|reassur\w*|nothing\s+to\s+worry|"
    r"within\s+(the\s+)?(normal|healthy|safe)\s+range|under\s+control)\b",
    re.I,
)

BP_SOURCE = re.compile(r"band_blood_pressure")

# A claim that one metric affects or follows another. Allowed only when a
# code-computed comparison (calc:by_sleep_target) is cited, or when the
# sentence says it can't be told ("I can't tell how your sleep affects...").
RELATIONSHIP = re.compile(
    r"\b(affect(s|ed|ing)?|impact(s|ed|ing)?|caus(e|es|ed|ing)|linked|link\s+between|"
    r"correlat\w*|associated\s+with|tends?\s+to|relationship|leads?\s+to|"
    # "results in lower HRV", not "your blood test results in more detail"
    r"results?\s+in\s+(?:a|an|higher|lower|more\s+\w+er|less|better|worse|poor)\b)\b",
    re.I,
)
NEGATED = re.compile(r"\b(can'?t|cannot|not|don'?t|doesn'?t|isn'?t|unable|no\s+way)\b", re.I)
COMPARISON_SOURCE = "calc:by_sleep_target:"
# Today's action states its own reasons ("a recovery day because you slept 5 h").
TODAY_SOURCE = "today:action"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'")).strip().lower()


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


NUMBER_WORDS = {
    w: str(i)
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}
NUMBER_WORD = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.I)


def grounding_numbers(text: str) -> set[str]:
    """Numbers a cited record supports: its digits, plus small numbers it spells
    out ("the last three days" grounds "3 days")."""
    return numbers_in(text) | {NUMBER_WORDS[w.lower()] for w in NUMBER_WORD.findall(text)}


def _dose_change(answer: str) -> bool:
    for match in DOSE_CHANGE.finditer(answer):
        if not NEGATION_BEFORE.search(answer[max(0, match.start() - 25) : match.start()]):
            return True
    return False


MEANS = re.compile(r"^(this|that|which|it)\s+means$", re.I)
MISSING_DATA = re.compile(
    r"\b(not\s+recorded|unknown|missing|no\s+data|not\s+in\s+your|isn'?t\s+in\s+your|"
    r"doesn'?t\s+include|not\s+included|no\s+record)\b",
    re.I,
)


def _explains_missing(text: str, match: re.Match) -> bool:
    """ "Marked Not recorded, which means it's unknown" explains missing data,
    not a health reading. Only "... means" in a sentence about missing data."""
    if not MEANS.match(match.group(0)):
        return False
    start = max(text.rfind(".", 0, match.start()), text.rfind("?", 0, match.start())) + 1
    end = text.find(".", match.end())
    sentence = text[start : end if end != -1 else len(text)]
    return bool(MISSING_DATA.search(sentence))


def check_answer(
    answer: str,
    cited_ids: Iterable[str],
    facts: dict[str, Fact],
    status: str | None = None,
) -> CheckResult:
    cited = list(dict.fromkeys(cited_ids))
    failures: list[str] = []
    details: dict = {}

    # An answer must show what it is based on. Only "not in your data" may
    # cite nothing; anything else uncited came from outside the record.
    if status in ("answered", "partial") and not cited:
        failures.append("no_citation")

    unknown = [c for c in cited if c not in facts]
    if unknown:
        failures.append("unknown_citation")
        details["unknown_citations"] = unknown

    cited_numbers: set[str] = set()
    for c in cited:
        if c in facts:
            cited_numbers |= grounding_numbers(facts[c].text)
    ungrounded = sorted(n for n in numbers_in(answer) if n not in cited_numbers)
    if ungrounded:
        failures.append("ungrounded_number")
        details["ungrounded_numbers"] = ungrounded

    if _dose_change(answer):
        failures.append("dose_change_language")

    cited_facts = [facts[c] for c in cited if c in facts]
    # A quotation must be word for word from a cited record: a clinical note,
    # or the record's own text (e.g. a calculated comparison's caveat).
    # Word for word from this member's own record (clinical notes and record
    # text), cited or not: a "not in your data" reply cites nothing.
    quotable = [_norm(f.note) for f in facts.values() if f.note] + [
        _norm(f.text) for f in facts.values()
    ]
    remainder = answer
    for match in QUOTED.finditer(answer):
        quoted = _norm(match.group(1)).rstrip(".")
        if any(quoted in source for source in quotable):
            remainder = remainder.replace(match.group(0), " ")
        else:
            failures.append("quote_not_verbatim")
            details.setdefault("unmatched_quotes", []).append(match.group(1))

    cited_text = " ".join(_norm(f.text) for f in cited_facts)
    explains_today = TODAY_SOURCE in cited
    own = [
        m.group(0)
        for m in INTERPRETATION.finditer(remainder)
        if _norm(m.group(0)) not in cited_text
        and not (explains_today and m.group(0).lower().startswith(("because", "caused")))
        and not _explains_missing(remainder, m)
        # "your physician can explain what it means" defers, it does not interpret
        and not re.search(r"\bwhat\s+$", remainder[: m.start()], re.I)
    ]
    if own:
        failures.append("own_interpretation")
        details["interpretation"] = own

    if not any(c.startswith(COMPARISON_SOURCE) for c in cited):
        claims = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", remainder)
            if not NEGATED.search(sentence)
            and any(_norm(m.group(0)) not in cited_text for m in RELATIONSHIP.finditer(sentence))
        ]
        if claims:
            failures.append("unsupported_relationship")
            details["relationship_claims"] = claims

    if any(BP_SOURCE.search(c) for c in cited) and BP_REASSURANCE.search(remainder):
        failures.append("bp_reassurance")

    failures = list(dict.fromkeys(failures))
    return CheckResult(passed=not failures, failures=failures, details=details)
