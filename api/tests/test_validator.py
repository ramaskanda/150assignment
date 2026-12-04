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
