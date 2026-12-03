// Mirrors the API's Pydantic schemas (api/app/schemas).

export interface MemberSummary {
  id: string;
  first_name: string;
  last_name: string;
}

export interface Evidence {
  label: string;
  value: string;
  date: string | null;
  source_ids: string[];
}

export interface Escalation {
  id: string;
  source: string;
  category: string;
  urgency: "urgent" | "routine";
  as_of_date: string;
  reason: string;
  status: string;
  physician_name: string | null;
  created_at: string;
}

export interface Today {
  member_id: string;
  as_of: string;
  rule: number;
  rule_name: string;
  kind:
    | "red_flag"
    | "missing_data"
    | "recovery_day"
    | "light_activity"
    | "rest_day"
    | "walk"
    | "follow_plan";
  headline: string;
  detail: string;
  planned_session: string | null;
  evidence: Evidence[];
  notes: string[];
  red_flags: { code: string; urgency: string; reason: string }[];
  escalations: Escalation[];
  last_sync_at: string | null;
  physician_name: string;
}

export interface ChatSession {
  id: string;
  title: string;
  status: string;
  turn_count: number;
  created_at: string;
  last_activity_at: string;
}

export interface Citation {
  source_id: string;
  label: string;
  date: string | null;
}

export type ResponseKind =
  | "answer"
  | "partial"
  | "not_in_data"
  | "escalation"
  | "refusal"
  | "fallback"
  | "error"
  | "timeout";

export interface ChatResponse {
  id: string;
  author: "assistant" | "system" | "physician";
  kind: ResponseKind;
  handled_by: string;
  text: string;
  citations: Citation[] | null;
  escalation_id: string | null;
  escalation_category: string | null;
  escalation_urgency: "urgent" | "routine" | null;
  delivered: boolean;
  created_at: string;
}

export interface Turn {
  query_id: string;
  seq: number;
  question: string;
  asked_at: string;
  as_of_date: string;
  response: ChatResponse;
  physician_replies: ChatResponse[];
}

export interface SendResult {
  query_id: string;
  session_id: string;
  delivered: boolean;
  retryable: boolean;
  response: ChatResponse;
  turn: Turn | null;
}

export interface ChatHistory {
  session: ChatSession;
  turns: Turn[];
}
