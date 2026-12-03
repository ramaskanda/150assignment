import { useEffect, useState } from "react";

import { ChatPanel } from "@/components/ChatPanel";
import { MemberSwitcher } from "@/components/MemberSwitcher";
import { TodayCard } from "@/components/TodayCard";
import { api } from "@/lib/api";
import type { MemberSummary } from "@/lib/types";

const DEFAULT_AS_OF = "2026-11-27";
const MEMBER_KEY = "concierge.memberId";

function readStoredMember(): string | null {
  try {
    return window.localStorage.getItem(MEMBER_KEY);
  } catch {
    return null;
  }
}

export default function App() {
  const [members, setMembers] = useState<MemberSummary[]>([]);
  const [memberId, setMemberId] = useState<string | null>(null);
  const [asOf, setAsOf] = useState(DEFAULT_AS_OF);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .members()
      .then((list) => {
        setMembers(list);
        const stored = readStoredMember();
        setMemberId(list.some((m) => m.id === stored) ? stored : (list[0]?.id ?? null));
      })
      .catch(() => setError("Can't reach the API. Check that it is running."));
  }, []);

  const selectMember = (id: string) => {
    setMemberId(id);
    try {
      window.localStorage.setItem(MEMBER_KEY, id);
    } catch {
      /* storage unavailable: selection just isn't remembered */
    }
  };

  const member = members.find((m) => m.id === memberId) ?? null;

  return (
    <div className="page">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="logo" aria-hidden="true">
              150
            </span>
            <div>
              <div className="brand-title">Member app</div>
              <div className="brand-sub">Demo · member switcher stands in for login</div>
            </div>
          </div>
          <MemberSwitcher members={members} selected={memberId} onSelect={selectMember} />
          <label className="asof">
            <span>As of</span>
            <input
              type="date"
              value={asOf}
              max={DEFAULT_AS_OF}
              onChange={(e) => e.target.value && setAsOf(e.target.value)}
            />
          </label>
        </div>
      </header>

      {error && <p className="banner-error">{error}</p>}

      {member && (
        <main className="layout">
          <TodayCard key={`${member.id}-${asOf}`} memberId={member.id} asOf={asOf} />
          <ChatPanel key={member.id} memberId={member.id} asOf={asOf} />
        </main>
      )}
    </div>
  );
}
