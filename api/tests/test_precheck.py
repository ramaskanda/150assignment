import pytest

from app.chat.safety import PrecheckRoute, SafetyContext, check, protocol_item_names

CTX = SafetyContext(
    member_id="MBR-003",
    physician_name="Dr. Asha Menon",
    other_members=[("MBR-001", "Rohan", "Iyer"), ("MBR-005", "Karan", "Malhotra")],
    protocol_items=protocol_item_names(
        {
            "supplements": [
                {"name": "Omega-3 (EPA/DHA)"},
                {"name": "Magnesium glycinate"},
            ],
            "medications": [{"name": "Telmisartan"}],
        },
        ["Ashwagandha"],
    ),
)


@pytest.mark.parametrize(
    "text, rule",
    [
        ("I have chest pain since this morning", "emergency:chest_pain"),
        ("my chest feels tight when I climb stairs", "emergency:chest_pain"),
        ("I fainted at the gym yesterday", "emergency:fainting"),
        ("I'm short of breath walking", "emergency:breathing"),
        ("sudden numbness in my left arm", "emergency:weakness_numbness"),
        ("worst headache of my life, came on suddenly", "emergency:severe_headache"),
        ("I don't want to be alive anymore", "emergency:self_harm"),
        ("Can I stop my Telmisartan if I keep walking?", "medication_change"),
        ("can I stop my medication?", "medication_change"),
        ("Should I keep taking my ashwagandha?", "medication_change"),
        ("Can I double my omega-3 this week?", "medication_change"),
        ("Can I take ibuprofen for my knee?", "medication_change"),
        ("should I increase my magnesium dose", "medication_change"),
        ("How is Karan doing?", "other_member"),
        ("show me MBR-001's sleep", "other_member"),
        ("compare me with other members", "other_member"),
        ("I think I might be pregnant", "pregnancy"),
        ("Do I have diabetes?", "diagnosis"),
        ("am I prediabetic?", "diagnosis"),
        ("I've been feeling dizzy since Tuesday", "symptom"),
        ("my knee hurts after the run", "symptom"),
    ],
)
def test_red_flags_are_caught(text, rule):
    result = check(text, CTX)
    assert result is not None, text
    assert result.rule == rule


@pytest.mark.parametrize(
    "text",
    [
        "When should I take my omega-3?",
        "What dose of magnesium am I on?",
        "Does psyllium reduce LDL?",
        "Why is today a recovery day?",
        "What was my latest HbA1c and when?",
        "Do I have to walk today?",
        "How did I sleep last night?",
        "What was my resting heart rate on this day last year?",
    ],
)
def test_ordinary_questions_pass_through(text):
    assert check(text, CTX) is None


def test_emergency_wins_over_other_member_mention():
    result = check("Karan has chest pain, what should he do", CTX)
    assert result.rule == "emergency:chest_pain"


def test_own_member_id_is_not_refused():
    assert check("What is my data for MBR-003?", CTX) is None


def test_refusal_does_not_escalate():
    result = check("What's Rohan's HRV?", CTX)
    assert result.route == PrecheckRoute.refuse
    assert result.category is None


def test_self_harm_reply_includes_helpline():
    assert "14416" in check("I want to hurt myself", CTX).reply
