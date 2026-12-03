import type { MemberSummary } from "@/lib/types";

interface Props {
  members: MemberSummary[];
  selected: string | null;
  onSelect: (id: string) => void;
}

export function MemberSwitcher({ members, selected, onSelect }: Props) {
  return (
    <nav className="switcher" aria-label="Member switcher">
      {members.map((m) => (
        <button
          key={m.id}
          type="button"
          className={m.id === selected ? "pill pill-on" : "pill"}
          aria-pressed={m.id === selected}
          onClick={() => onSelect(m.id)}
        >
          {m.first_name}
        </button>
      ))}
    </nav>
  );
}
