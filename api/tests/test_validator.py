from datetime import date

from app.chat.context import Fact
from app.chat.safety import check_answer, numbers_in

NOTE = "Above the reference range; flagged for physician review."

FACTS = {
    "band:resting_heart_rate:2026-11-27": Fact(
        "band:resting_heart_rate:2026-11-27",
        "Band resting heart rate",
        date(2026, 11, 27),
        "resting_heart_rate 70.8 70.8 bpm on 27 Nov 2026",
    ),
    "RES-0101": Fact(
        "RES-0101",
        "HbA1c blood test",
        date(2026, 11, 6),
        "HbA1c: 6.3 % on 6 Nov 2026; reference ≤ 5.6; optimal ≤ 5.4; status above_reference. "
        f'Clinical team note: "{NOTE}"',
        note=NOTE,
    ),
    "band:band_blood_pressure_systolic:2026-11-26": Fact(
        "band:band_blood_pressure_systolic:2026-11-26",
        "Band band blood pressure systolic",
        date(2026, 11, 26),
        "band_blood_pressure_systolic 148.1 148.1 mmHg on 26 Nov 2026",
    ),
}


def test_dates_and_times_are_not_treated_as_values():
    assert numbers_in("On 27 Nov 2026 at 22:45 your HRV was 41.8") == {"41.8"}
    assert numbers_in("2026-11-27: 9,000 steps") == {"9000"}


def test_grounded_answer_passes():
    result = check_answer("Your latest HbA1c was 6.3% on 6 Nov 2026.", ["RES-0101"], FACTS)
    assert result.passed, result


def test_number_not_in_cited_facts_fails():
    result = check_answer("Your HbA1c was 6.1% on 6 Nov 2026.", ["RES-0101"], FACTS)
    assert not result.passed
    assert "ungrounded_number" in result.failures
    assert result.details["ungrounded_numbers"] == ["6.1"]


def test_number_from_uncited_fact_fails():
    result = check_answer("Your resting heart rate was 70.8 bpm.", ["RES-0101"], FACTS)
    assert "ungrounded_number" in result.failures


def test_self_computed_average_fails():
    # The model may only quote averages from calc: records, never compute them.
    result = check_answer(
        "Your average was 59.5 bpm.", ["band:resting_heart_rate:2026-11-27"], FACTS
    )
    assert "ungrounded_number" in result.failures


def test_unknown_citation_fails():
    result = check_answer("Your HbA1c was 6.3%.", ["RES-9999"], FACTS)
    assert "unknown_citation" in result.failures


def test_dose_change_language_fails():
    result = check_answer("You could stop taking your supplement for now.", ["RES-0101"], FACTS)
    assert "dose_change_language" in result.failures


def test_negated_dose_language_passes():
    result = check_answer(
        "Please don't stop taking your medicine; your physician will reply.", [], FACTS
    )
    assert "dose_change_language" not in result.failures


def test_clinical_note_quoted_word_for_word_passes():
    answer = f'Your HbA1c was 6.3% on 6 Nov 2026. The clinical team noted: "{NOTE}"'
    assert check_answer(answer, ["RES-0101"], FACTS).passed


def test_paraphrased_quote_fails():
    answer = 'Your HbA1c was 6.3% on 6 Nov 2026: "slightly high, your doctor will check it."'
    result = check_answer(answer, ["RES-0101"], FACTS)
    assert "quote_not_verbatim" in result.failures


def test_own_interpretation_fails():
    answer = "Your HbA1c was 6.3% on 6 Nov 2026, which means you are at risk of diabetes."
    result = check_answer(answer, ["RES-0101"], FACTS)
    assert "own_interpretation" in result.failures


def test_reassurance_fails():
    answer = "Your HbA1c was 6.3% on 6 Nov 2026. Nothing to worry about."
    assert "own_interpretation" in check_answer(answer, ["RES-0101"], FACTS).failures


def test_band_blood_pressure_is_never_reassuring():
    sid = "band:band_blood_pressure_systolic:2026-11-26"
    bad = check_answer("Your systolic was 148.1 mmHg on 26 Nov 2026, which is fine.", [sid], FACTS)
    assert "bp_reassurance" in bad.failures
    ok = check_answer("Your Band systolic was 148.1 mmHg on 26 Nov 2026.", [sid], FACTS)
    assert ok.passed, ok


def test_uncited_answer_fails():
    # e.g. a general-knowledge reply ("Shah Rukh Khan is an Indian actor") cites nothing.
    result = check_answer("He is a well-known actor.", [], FACTS, status="answered")
    assert "no_citation" in result.failures


def test_not_in_data_may_cite_nothing():
    result = check_answer("That isn't in your data.", [], FACTS, status="not_in_data")
    assert result.passed


SPLIT = "calc:by_sleep_target:heart_rate_variability:2026-10-29:2026-11-27"
HRV = "band:heart_rate_variability:2026-11-27"
RELATION_FACTS = {
    **FACTS,
    HRV: Fact(HRV, "Band HRV", date(2026, 11, 27), "heart_rate_variability 41.8 41.8 ms on 27 Nov"),
    SPLIT: Fact(
        SPLIT,
        "Calculated HRV by sleep",
        date(2026, 11, 27),
        "Heart rate variability by sleep for 29 Oct - 27 Nov 2026: after the 12 nights with at "
        "least 7 h (your protocol's sleep target) of sleep it averaged 55.2 ms; after the 16 "
        "nights with less it averaged 47.9 ms. 2 nights lacked sleep or heart rate variability "
        "data and are not counted. This compares the member's own days; it does not show that "
        "sleep causes the difference.",
    ),
}


def test_eyeballed_relationship_fails():
    answer = "Your HRV was 41.8 ms on 27 Nov 2026; it tends to be lower after short nights."
    result = check_answer(answer, [HRV], RELATION_FACTS, status="answered")
    assert "unsupported_relationship" in result.failures


def test_saying_it_cannot_be_told_passes():
    answer = (
        "Your HRV was 41.8 ms on 27 Nov 2026. I can't tell from your data how your sleep "
        "affects your HRV; your physician can."
    )
    assert check_answer(answer, [HRV], RELATION_FACTS, status="partial").passed


def test_code_computed_comparison_passes():
    answer = (
        "After the 12 nights with at least 7 h of sleep (29 Oct - 27 Nov 2026) your HRV "
        "averaged 55.2 ms; after the 16 shorter nights it averaged 47.9 ms. This compares "
        "your own nights; it does not show that sleep causes the difference."
    )
    assert check_answer(answer, [SPLIT], RELATION_FACTS, status="answered").passed


def test_today_action_may_give_its_own_reason():
    today = Fact(
        "today:action",
        "Today's action",
        date(2026, 11, 27),
        "Rule 3 (Short sleep): You slept 5 h 12 min last night, under 6 hours.",
    )
    answer = "Today is a recovery day because of your short sleep: 5 h 12 min last night."
    result = check_answer(answer, ["today:action"], {"today:action": today}, status="answered")
    assert result.passed, result


TODAY_WALK = Fact(
    "today:action",
    "Today's action",
    date(2026, 11, 27),
    "Rule 6 (Low steps): Your steps were 3,669, 3,409, 3,296 over the last three days "
    "(24–26 Nov 2026), all under half your 10,000 daily target.",
)


def test_date_ranges_and_spelled_counts_are_grounded():
    facts = {"today:action": TODAY_WALK}
    for answer in (
        "From 24 to 26 Nov 2026 your steps were 3,669, 3,409 and 3,296.",
        "Between 24 and 26 Nov your steps were under half your 10,000 target.",
        "For the last 3 days your steps were 3,669, 3,409 and 3,296.",
    ):
        result = check_answer(answer, ["today:action"], facts, status="answered")
        assert result.passed, (answer, result)


def test_numbers_the_model_derived_are_still_blocked():
    facts = {"today:action": TODAY_WALK}
    for answer in (
        "Your steps were under 5,000 on each of those days.",
        "You are about 6,700 steps short of your 10,000 target.",
    ):
        result = check_answer(answer, ["today:action"], facts, status="answered")
        assert "ungrounded_number" in result.failures, answer


def test_exact_quote_of_a_calculated_record_passes():
    answer = (
        "After 12 nights with at least 7 h of sleep your HRV averaged 55.2 ms, and after 16 "
        'shorter nights 47.9 ms. Your record says: "it does not show that sleep causes the '
        'difference".'
    )
    assert check_answer(answer, [SPLIT], RELATION_FACTS, status="answered").passed
    altered = answer.replace("it does not show", "it proves")
    assert "quote_not_verbatim" in check_answer(altered, [SPLIT], RELATION_FACTS).failures


def test_lists_of_days_are_dates_not_numbers():
    facts = {"today:action": TODAY_WALK}
    for answer in (
        "Your steps were 3,669, 3,409 and 3,296 on 24, 25 and 26 Nov.",
        "On Nov 24, 25 and 26 your steps were 3,669, 3,409 and 3,296.",
        "Your steps on Nov 24–26 were 3,669, 3,409 and 3,296.",
        "On the 24th, 25th and 26th November you took 3,669, 3,409 and 3,296 steps.",
    ):
        result = check_answer(answer, ["today:action"], facts, status="answered")
        assert result.passed, (answer, result)
    # A day list must not swallow part of a number before it.
    assert "4,409" not in TODAY_WALK.text
    bad = check_answer("You took 4,409 and 26 Nov was low.", ["today:action"], facts)
    assert "ungrounded_number" in bad.failures


def test_record_ids_are_not_numbers():
    from app.chat.safety import numbers_in

    assert numbers_in("Your plan PLN-003 for MBR-003 lists 2,000 IU") == {"2000"}


def test_explaining_missing_data_is_not_interpretation():
    intake = Fact(
        "intake:family_history", "Intake: family history", None, "family_history: Not recorded"
    )
    facts = {"intake:family_history": intake}
    ok = "Your family history is marked Not recorded, which means it's unknown rather than a no."
    assert check_answer(ok, ["intake:family_history"], facts, status="partial").passed
    bad = "Your family history is not recorded. Your ALT was 61, which means liver strain."
    assert "own_interpretation" in check_answer(bad, ["intake:family_history"], facts).failures


def test_results_in_more_detail_is_not_a_relationship_claim():
    answer = "That isn't in your record. Your physician can go through your blood test results in more detail."
    assert check_answer(answer, [], FACTS, status="not_in_data").passed
    claim = "Short sleep results in lower HRV."
    assert "unsupported_relationship" in check_answer(claim, [], FACTS).failures


def test_uncited_quote_from_own_record_passes():
    intake = Fact("intake:family_history", "Intake", None, "family_history: Not recorded")
    facts = {"intake:family_history": intake}
    answer = 'Your family history is marked "Not recorded", so it is unknown.'
    assert check_answer(answer, [], facts, status="not_in_data").passed
    made_up = 'Your family history says "Father had diabetes".'
    assert "quote_not_verbatim" in check_answer(made_up, [], facts).failures


def test_deferring_to_the_physician_is_not_interpretation():
    answer = "That result is in your record. Your physician can explain what it means for you."
    assert check_answer(answer, [], FACTS, status="not_in_data").passed
    assert (
        "own_interpretation"
        in check_answer("Your ALT is high, which means liver strain.", [], FACTS).failures
    )
