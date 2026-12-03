import { useEffect, useState } from "react";

import { api } from "@/lib/api";
import { fmtDay, fmtTime, fmtWeekday } from "@/lib/format";
import type { Today } from "@/lib/types";

const TAG_CLASS: Record<Today["kind"], string> = {
  red_flag: "tag tag-red",
  missing_data: "tag tag-grey",
  recovery_day: "tag tag-amber",
  light_activity: "tag tag-amber",
  rest_day: "tag tag-amber",
  walk: "tag tag-teal",
  follow_plan: "tag tag-teal",
};

export function TodayCard({ memberId, asOf }: { memberId: string; asOf: string }) {
  const [today, setToday] = useState<Today | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .today(memberId, asOf)
      .then((t) => !cancelled && setToday(t))
      .catch(() => !cancelled && setError("Couldn't load today's action. Try again shortly."));
    return () => {
      cancelled = true;
    };
  }, [memberId, asOf]);

  return (
    <section className="today" aria-label="Today">
      <div className="section-head">
        <h1>Today · {fmtWeekday(asOf)}</h1>
        {today && <span className="muted">Physician: {today.physician_name}</span>}
      </div>

      {error && <div className="card">{error}</div>}
      {!today && !error && <div className="card skeleton" aria-busy="true" />}

      {today?.kind === "red_flag" && (
        <div className="card card-red">
          <span className="tag tag-red">Rule 1 · Red flag</span>
          <p className="headline-lg">{today.headline}</p>
          <p className="detail">{today.detail}</p>
          {today.escalations.map((e) => (
            <div key={e.id} className="sent">
              <SendIcon />
              <span>
                Sent to {e.physician_name} at {fmtTime(e.created_at)} (simulated) · status {e.status}
              </span>
            </div>
          ))}
          <Evidence today={today} title="Readings behind this" />
        </div>
      )}

      {today && today.kind !== "red_flag" && (
        <>
          <div className="card">
            <span className={TAG_CLASS[today.kind]}>
              Rule {today.rule} · {today.rule_name}
            </span>
            <p className="headline">{today.headline}</p>
            <p className="detail">{today.detail}</p>
          </div>
          <div className="card">
            <Evidence today={today} title="Why this action" />
          </div>
        </>
      )}

      {today && (
        <p className="footnote">
          Today&apos;s action comes from fixed rules applied to your physician&apos;s protocol, not
          from AI. Last Band sync: {fmtTime(today.last_sync_at)}.
        </p>
      )}
    </section>
  );
}

function Evidence({ today, title }: { today: Today; title: string }) {
  return (
    <div className="evidence">
      <h2>{title}</h2>
      <dl>
        {today.evidence.map((e, i) => (
          <div key={`${e.label}-${i}`} className="evidence-row">
            <dt>{e.label}</dt>
            <dd>
              <strong>{e.value}</strong>
              {e.date && <span className="muted"> · {fmtDay(e.date)}</span>}
            </dd>
          </div>
        ))}
      </dl>
      {today.notes.length > 0 && (
        <ul className="notes" aria-label="Data quality notes">
          {today.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

function SendIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="2" aria-hidden="true">
      <path d="M22 2 11 13" />
      <path d="M22 2 15 22l-4-9-9-4 20-7z" />
    </svg>
  );
}
