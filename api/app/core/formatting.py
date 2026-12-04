from datetime import date


def fmt_date(d: date | None) -> str:
    # f-string day, not %-d: %-d is glibc-only and fails on Windows.
    return f"{d.day} {d.strftime('%b %Y')}" if d else "unknown date"


def fmt_day_range(start: date, end: date) -> str:
    if start == end:
        return fmt_date(start)
    if start.year == end.year and start.month == end.month:
        return f"{start.day}–{end.day} {end.strftime('%b %Y')}"
    return f"{fmt_date(start)} – {fmt_date(end)}"


def fmt_num(value: float, digits: int = 1) -> str:
    rounded = round(value, digits)
    if rounded == int(rounded):
        return f"{int(rounded):,}"
    return f"{rounded:,.{digits}f}"


def fmt_minutes(minutes: float) -> str:
    total = round(minutes)
    return f"{total // 60} h {total % 60} min"
