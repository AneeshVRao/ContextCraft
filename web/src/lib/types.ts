export interface Repo {
  id: number;
  name: string;
  local_path: string;
  chunk_count: number;
  last_indexed: string;
}

export interface SourceChunk {
  id: string;
  file_path: string;
  start_line: number;
  end_line: number;
  content: string;
  chunk_type: string;
  name: string;
  git_blame?: { last_commit?: string; last_author?: string; last_date?: string };
  similarity_score?: number;
}

export interface AskResponseEvent {
  type: "token" | "warning" | "sources" | "error" | "done";
  content?: string;
  sources?: SourceChunk[];
  error?: string;
}
