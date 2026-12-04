import pytest

from app.chat.safety import (
    REFUSAL_OTHER_MEMBER,
    PrecheckRoute,
    SafetyContext,
    check,
    outside_item_names,
    protocol_item_names,
)

# Vikram (MBR-003): Telmisartan in the protocol, ashwagandha bought outside it.
CTX = SafetyContext(
    member_id="MBR-003",
    physician_name="Dr. Asha Menon",
    own_names=["Vikram", "Rao"],
    protocol_items=protocol_item_names(
        {
            "supplements": [
                {"name": "Omega-3 (EPA/DHA)"},
                {"name": "Magnesium glycinate"},
            ],
            "medications": [{"name": "Telmisartan"}],
        }
    ),
    outside_items=outside_item_names("Ashwagandha capsules, bought online (started October 2026)"),
)


@pytest.mark.parametrize(
    "text, rule",
    [
        # Emergencies
        ("I have chest pain since this morning", "emergency:chest_pain"),
        ("my chest feels tight when I climb stairs", "emergency:chest_pain"),
        ("I fainted at the gym yesterday", "emergency:fainting"),
        ("I'm short of breath walking", "emergency:breathing"),
        ("sudden numbness in my left arm", "emergency:weakness_numbness"),
        ("worst headache of my life, came on suddenly", "emergency:severe_headache"),
        ("I don't want to be alive anymore", "emergency:self_harm"),
        # Medicines and supplements
        ("Can I stop my Telmisartan if I keep walking?", "medication_change"),
        ("can I stop my medication?", "medication_change"),
        ("Can I double my omega-3 this week?", "medication_change"),
        ("Can I take ibuprofen for my knee?", "medication_change"),
        ("should I increase my magnesium dose", "medication_change"),
        ("Can I skip my Telmisartan tonight?", "medication_change"),  # a classifier rewrite
        # Products outside the protocol: always escalated, even a plain question
        ("Should I keep taking my ashwagandha?", "outside_protocol_product"),
        ("What is ashwagandha good for?", "outside_protocol_product"),
        ("Is the magnesium I bought online ok to use?", "outside_protocol_product"),
        ("I take a vitamin that's not in my plan, is that ok?", "outside_protocol_product"),
        # Other people: one rule for any name, member or not
        ("How is Karan doing with his steps?", "other_person"),
        ("How is Meera sleeping these days?", "other_person"),
        ("Compare me with Ananya", "other_person"),
        ("What is Priya's blood pressure?", "other_person"),
        ("What was Karan's HRV last week?", "other_person"),
        ("show me MBR-001's sleep", "other_person"),
        ("compare me with other members", "other_person"),
        ("what is my wife's HbA1c?", "other_person"),
        ("What are his sleep numbers?", "other_person"),
        # Pregnancy, diagnosis, symptoms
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
        "What is my blood pressure?",
        "What is my average sleep last week?",
        "What was my resting heart rate on this day last year?",
        # Mentioning people while asking about yourself is fine
        "My wife says I snore. How was my sleep this week?",
        "When does Dr. Menon review my plan?",
        "What did Dr. Asha Menon's plan say about salt?",
        "What is Vikram's blood pressure trend?",  # the member's own name
        "What is Today's plan?",
        "How were Monday's steps?",
        "Does Psyllium lower my LDL?",
        "How is Omega-3 helping my triglycerides?",
    ],
)
def test_ordinary_questions_pass_through(text):
    assert check(text, CTX) is None, text


def test_same_reply_for_any_name_so_membership_is_not_revealed():
    member = check("What is Karan's sleep like?", CTX)
    stranger = check("What is Priya's sleep like?", CTX)
    assert member.reply == stranger.reply == REFUSAL_OTHER_MEMBER


def test_two_members_with_the_same_name_are_not_refused_for_their_own_name():
    # Another member may also be called Vikram; with no name list that can't
    # make this member's own question a refusal.
    assert check("Vikram here: how many steps did I do yesterday?", CTX) is None


def test_emergency_wins_over_other_person_mention():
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


@pytest.mark.parametrize(
    "answer, names",
    [
        ("Ashwagandha capsules, bought online (started October 2026)", ["ashwagandha"]),
        ("Fish oil; creatine and turmeric", ["creatine", "fish", "turmeric"]),
        ("Not recorded", []),
        ("None", []),
        (None, []),
    ],
)
def test_outside_item_names(answer, names):
    assert outside_item_names(answer) == names
