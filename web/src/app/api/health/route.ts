import { NextResponse } from "next/server";

export async function GET() {
  const apiUrl = process.env.API_URL || "http://127.0.0.1:8000";
  try {
    const res = await fetch(`${apiUrl}/health`);
    if (!res.ok) throw new Error("Health check failed");
    return NextResponse.json(await res.json());
  } catch {
    return NextResponse.json({ error: "API unreachable" }, { status: 502 });
  }
}
