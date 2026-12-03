from datetime import date

from app.chat.context import Fact
from app.chat.safety import check_answer, numbers_in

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
        "HbA1c: 6.3 % on 6 Nov 2026; reference ≤ 5.6; optimal ≤ 5.4; status above_reference.",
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


def test_unknown_citation_fails():
    result = check_answer("Your HbA1c was 6.3%.", ["RES-9999"], FACTS)
    assert "unknown_citation" in result.failures


def test_dose_change_language_fails():
    result = check_answer("You could stop taking your supplement for now.", ["RES-0101"], FACTS)
    assert "dose_change_language" in result.failures


def test_other_member_name_fails():
    result = check_answer("Unlike Rohan, your HbA1c is 6.3%.", ["RES-0101"], FACTS, ["Rohan"])
    assert "other_member_mentioned" in result.failures
