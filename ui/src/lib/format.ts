const DAY = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
const DAY_YEAR = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
  year: "numeric",
  timeZone: "UTC",
});
const WEEKDAY = new Intl.DateTimeFormat("en-GB", {
  weekday: "short",
  day: "numeric",
  month: "short",
  timeZone: "UTC",
});
const TIME = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
  hour: "2-digit",
  minute: "2-digit",
  timeZone: "Asia/Kolkata",
});

/** "2026-11-27" -> "27 Nov" (dates from the API are calendar dates, not instants). */
export const fmtDay = (iso: string | null) => (iso ? DAY.format(new Date(`${iso}T00:00:00Z`)) : "");
export const fmtDayYear = (iso: string | null) =>
  iso ? DAY_YEAR.format(new Date(`${iso}T00:00:00Z`)) : "";
export const fmtWeekday = (iso: string) => WEEKDAY.format(new Date(`${iso}T00:00:00Z`));
/** Instant -> "27 Nov, 09:21" in India time. */
export const fmtTime = (iso: string | null) => (iso ? TIME.format(new Date(iso)) : "unknown");
