// Illustrative code: source analysis must never start this service.
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "https://openrouter.ai/api/v1" });
const MODEL = "anthropic/claude-sonnet-4";

async function askResearch(question: string, documents: string) {
  return await client.chat.completions.create({
    model: MODEL,
    messages: [
      { role: "system", content: "Answer from the supplied sources. Cite the document title." },
      { role: "user", content: `Entire document collection:\n${documents}\nQuestion: ${question}` },
    ],
    max_tokens: 2000,
  });
}

export async function researchReport(question: string, documents: string) {
  return await askResearch(question, documents);
}
